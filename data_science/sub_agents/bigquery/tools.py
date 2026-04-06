# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""This file contains the tools used by the database agent."""

import datetime
import logging
import os
from datetime import date
from typing import List, Optional

import numpy as np
import pandas as pd
from data_science.utils.utils import get_env_var, USER_AGENT
from google.adk.tools import ToolContext
from google.adk.tools.bigquery.client import get_bigquery_client
from google.cloud import bigquery
from google.genai import Client
from google.genai.types import HttpOptions

from .chase_sql import chase_constants
from ...utils.utils import USER_AGENT

logger = logging.getLogger(__name__)

# Assume that `BQ_COMPUTE_PROJECT_ID` and `BQ_DATA_PROJECT_ID` are set in the
# environment. See the `data_agent` README for more details.
dataset_id = get_env_var("BQ_DATASET_ID")
data_project = get_env_var("BQ_DATA_PROJECT_ID")
compute_project = get_env_var("BQ_COMPUTE_PROJECT_ID")
vertex_project = get_env_var("GOOGLE_CLOUD_PROJECT")
# Use GEMINI_MODEL_LOCATION if set, otherwise fall back to GOOGLE_CLOUD_LOCATION
# This allows using "global" for models while keeping us-central1 for other resources
model_location = os.getenv("GEMINI_MODEL_LOCATION") or get_env_var("GOOGLE_CLOUD_LOCATION")
location = get_env_var("GOOGLE_CLOUD_LOCATION")
http_options = HttpOptions(headers={"user-agent": USER_AGENT})
llm_client = Client(
    vertexai=True,
    project=vertex_project,
    location=model_location,  # Use model_location for Gemini models
    http_options=http_options,
)

MAX_NUM_ROWS = 10000

# Tabla de mapeo de clientes
CLIENT_PLATFORM_MAPPING_TABLE = "incrementa.client_platform_mapping"


def _serialize_value_for_sql(value):
    """Serializes a Python value from a pandas DataFrame into a BigQuery SQL literal."""
    if isinstance(value, (list, np.ndarray)):
        # Format arrays.
        return f"[{', '.join(_serialize_value_for_sql(v) for v in value)}]"
    if pd.isna(value):
        return "NULL"
    if isinstance(value, str):
        # Escape single quotes and backslashes for SQL strings.
        # NOTE: This will throw an exception in Python <= 3.11 because
        # Python 3.12 introduces better f-string handling.
        new_value = value.replace("\\", "\\\\").replace("'", "''")
        return f"'{new_value}'"
    if isinstance(value, bytes):
        decoded = value.decode("utf-8", "replace")
        new_value = decoded.replace("\\", "\\\\").replace("'", "''")
        return f"b'{new_value}'"
    if isinstance(value, (datetime.datetime, datetime.date, pd.Timestamp)):
        # Timestamps and datetimes need to be quoted.
        return f"'{value}'"
    if isinstance(value, dict):
        # For STRUCT, BQ expects ('val1', 'val2', ...).
        # The values() order from the dataframe should match the column order.
        string_values = [_serialize_value_for_sql(v) for v in value.values()]
        return f"({", ".join(string_values)})"
    return str(value)


database_settings = None


def _fetch_available_client_ids() -> List[str]:
    """Función helper para obtener la lista de client_ids sin necesidad de ToolContext.
    
    Returns:
        Lista de client_ids disponibles
    """
    try:
        # Obtener cliente de BigQuery con credenciales por defecto
        client = get_bigquery_client(
            project=compute_project,
            credentials=None,
            user_agent=USER_AGENT,
        )
        
        # Query simple para obtener todos los client_ids
        query = f"""
        SELECT DISTINCT client_id
        FROM `{CLIENT_PLATFORM_MAPPING_TABLE}`
        ORDER BY client_id
        """
        
        logger.debug(f"Querying client_platform_mapping to get all available client_ids")
        query_job = client.query(query)
        results = query_job.result()
        
        client_ids = []
        for row in results:
            client_ids.append(row.client_id)
        
        logger.info(f"Fetched {len(client_ids)} available client_ids")
        return client_ids
        
    except Exception as e:
        logger.error(f"Error fetching available client_ids: {e}")
        return []


def get_available_client_ids(tool_context: ToolContext) -> str:
    """Obtiene la lista de todos los client_ids disponibles desde client_platform_mapping.
    
    Esta herramienta debe ser usada ANTES de ejecutar cualquier query de BigQuery
    para obtener la lista de clientes disponibles.
    
    Args:
        tool_context: Contexto de herramientas para compartir estado
        
    Returns:
        String con la lista de client_ids disponibles, uno por línea
    """
    try:
        # Obtener client_ids (pueden estar ya en el contexto o necesitamos obtenerlos)
        client_ids = tool_context.state.get("available_client_ids")
        
        if not client_ids:
            # Si no están en el contexto, obtenerlos
            client_ids = _fetch_available_client_ids()
            # Guardar en el contexto para uso posterior
            tool_context.state["available_client_ids"] = client_ids
        else:
            logger.debug("Using cached available_client_ids from context")
        
        if client_ids:
            result = "Client IDs disponibles:\n" + "\n".join(f"- {cid}" for cid in client_ids)
            logger.info(f"Found {len(client_ids)} available client_ids")
            return result
        else:
            logger.warning("No client_ids found in client_platform_mapping table")
            return "No se encontraron client_ids disponibles en la tabla client_platform_mapping."
        
    except Exception as e:
        logger.error(f"Error getting available client_ids: {e}")
        return f"Error al obtener client_ids disponibles: {str(e)}"


def identify_client_id(user_prompt: str, tool_context: ToolContext) -> str:
    """Identifica el client_id desde el prompt del usuario usando el LLM.
    
    Esta herramienta usa el LLM para analizar el prompt del usuario y determinar
    qué client_id menciona o a cuál se refiere. Si no se puede identificar
    claramente, debe pedir confirmación al usuario.
    
    IMPORTANTE: Esta herramienta debe ser llamada DESPUÉS de get_available_client_ids
    y ANTES de ejecutar cualquier query de BigQuery.
    
    Args:
        user_prompt: El prompt del usuario que puede mencionar un cliente o marca
        tool_context: Contexto de herramientas para compartir estado
        
    Returns:
        String con el client_id identificado, o mensaje pidiendo confirmación
    """
    try:
        # Obtener lista de client_ids disponibles del contexto
        available_client_ids = tool_context.state.get("available_client_ids")
        
        if not available_client_ids:
            # Si no hay lista en el contexto, obtenerla primero
            logger.info("No available_client_ids in context, fetching them first...")
            get_available_client_ids(tool_context)
            available_client_ids = tool_context.state.get("available_client_ids")
        
        if not available_client_ids:
            return "Error: No se pudieron obtener los client_ids disponibles. Por favor, verifica la configuración."
        
        # Crear prompt para el LLM que identifique el client_id
        client_ids_list = "\n".join(f"- {cid}" for cid in available_client_ids)
        
        prompt = f"""Analiza el siguiente prompt del usuario e identifica qué client_id (nombre de cliente/marca) menciona o a cuál se refiere.

Lista de client_ids disponibles:
{client_ids_list}

Prompt del usuario:
"{user_prompt}"

Instrucciones:
1. Busca en el prompt cualquier mención directa o indirecta de un nombre de cliente/marca que coincida con alguno de los client_ids disponibles.
2. Si encuentras una coincidencia clara, responde SOLO con el client_id exacto (sin explicaciones adicionales).
3. Si NO encuentras una coincidencia clara o hay ambigüedad, responde con: "CONFIRMACION_NEcesaria: [lista de posibles client_ids separados por comas]"

Ejemplos:
- Si el usuario dice "dame las ventas de google ads para tempodeco" y "tempodeco" está en la lista, responde: "tempodeco"
- Si el usuario dice "ventas de marca_x" y "marca_x" está en la lista, responde: "marca_x"
- Si el usuario dice "ventas" sin mencionar cliente, responde: "CONFIRMACION_NEcesaria: [todos los client_ids]"

Responde SOLO con el client_id identificado o el mensaje de confirmación:"""
        
        # Usar el LLM para identificar el client_id
        response = llm_client.models.generate_content(
            model=os.getenv("BASELINE_NL2SQL_MODEL", ""),
            contents=prompt,
            config={"temperature": 0.1},
        )
        
        identified = response.text.strip()
        
        # Verificar si es un mensaje de confirmación
        if identified.startswith("CONFIRMACION_NEcesaria:"):
            # Extraer los posibles client_ids
            possible_ids = identified.replace("CONFIRMACION_NEcesaria:", "").strip()
            logger.info(f"LLM requested confirmation for client_ids: {possible_ids}")
            return f"Por favor, confirma qué cliente deseas consultar. Posibles opciones: {possible_ids}"
        
        # Verificar que el client_id identificado esté en la lista
        if identified in available_client_ids:
            # Guardar en el contexto
            tool_context.state["client_id"] = identified
            tool_context.state["dataset_id"] = identified
            logger.info(f"Identified client_id '{identified}' from user prompt using LLM")
            return f"Client ID identificado: {identified}"
        else:
            # El LLM identificó algo que no está en la lista
            logger.warning(f"LLM identified '{identified}' but it's not in available_client_ids")
            return f"El client_id '{identified}' mencionado no está disponible. Por favor, confirma cuál de estos clientes deseas consultar:\n{client_ids_list}"
        
    except Exception as e:
        logger.error(f"Error identifying client_id from prompt: {e}")
        return f"Error al identificar client_id: {str(e)}"


def get_database_settings(client_id: Optional[str] = None):
    """Get database settings, opcionalmente filtrado por client_id.
    
    Args:
        client_id: Si se proporciona, usa este client_id como dataset_id.
                   Si es None, usa el dataset_id por defecto de la variable de entorno.
    
    Returns:
        Dictionary con configuración de la base de datos
    """
    global database_settings
    
    # Si hay client_id, usar ese como dataset_id
    if client_id:
        dataset_id_for_client = client_id
        logger.info(f"Using dataset '{dataset_id_for_client}' for client_id '{client_id}'")
        
        # Obtener schema del dataset específico del cliente
        schema = get_bigquery_schema_and_samples(dataset_id_override=dataset_id_for_client)
        
        # El formato debe ser compatible con el código existente que espera "bigquery" como clave
        return {
            "bigquery": {
                "data_project_id": get_env_var("BQ_DATA_PROJECT_ID"),
                "dataset_id": dataset_id_for_client,
                "schema": schema,
            },
            # Include ChaseSQL-specific constants.
            **chase_constants.chase_sql_constants_dict,
        }
    
    # Comportamiento original si no hay client_id
    if database_settings is None:
        database_settings = update_database_settings()
    return database_settings


def update_database_settings(dataset_id_override: Optional[str] = None):
    """Update database settings.
    
    Args:
        dataset_id_override: Dataset ID opcional para usar en lugar del de la variable de entorno
    """
    global database_settings
    dataset_to_use = dataset_id_override or dataset_id
    schema = get_bigquery_schema_and_samples(dataset_id_override=dataset_to_use)
    database_settings = {
        "bigquery": {
            "data_project_id": get_env_var("BQ_DATA_PROJECT_ID"),
            "dataset_id": dataset_to_use,
            "schema": schema,
        },
        # Include ChaseSQL-specific constants.
        **chase_constants.chase_sql_constants_dict,
    }
    return database_settings


def get_bigquery_schema_and_samples(dataset_id_override: Optional[str] = None):
    """Retrieves schema and sample values for the BigQuery dataset tables.
    
    Args:
        dataset_id_override: Optional dataset ID to use. If None, uses default from environment.
    """
    client = get_bigquery_client(
        project=compute_project,
        credentials=None,
        user_agent=USER_AGENT,
    )
    dataset_to_use = dataset_id_override or dataset_id
    dataset_ref = bigquery.DatasetReference(data_project, dataset_to_use)
    tables_context = {}
    for table in client.list_tables(dataset_ref):
        table_info = client.get_table(
            bigquery.TableReference(dataset_ref, table.table_id)
        )
        table_schema = [
            (schema_field.name, schema_field.field_type)
            for schema_field in table_info.schema
        ]
        table_ref = dataset_ref.table(table.table_id)
        sample_values = []
        if False:
            sample_query = f"SELECT * FROM `{table_ref}` LIMIT 5"
            sample_values = (
                client.query(sample_query).to_dataframe().to_dict(orient="list")
            )
            for key in sample_values:
                sample_values[key] = [
                    _serialize_value_for_sql(v) for v in sample_values[key]
                ]
        tables_context[str(table_ref)] = {
            "table_schema": table_schema,
            "example_values": sample_values,
        }

    return tables_context


def bigquery_nl2sql(
    question: str,
    tool_context: ToolContext,
) -> str:
    """Generates a SQL query from a natural language question.

    Args:
        question (str): Natural language question.
        tool_context (ToolContext): The tool context to use for generating the
            SQL query.

    Returns:
        str: An SQL statement to answer this question.
    """
    logger.debug("bigquery_nl2sql - question: %s", question)
    
    # Obtener dataset_id del contexto (debe estar establecido previamente)
    dataset_id_to_use = tool_context.state.get("dataset_id")
    if not dataset_id_to_use:
        # Si no está en el contexto, intentar obtenerlo de database_settings
        if "database_settings" in tool_context.state:
            dataset_id_to_use = tool_context.state["database_settings"].get("dataset_id")
    
    if dataset_id_to_use:
        logger.debug(f"Using dataset '{dataset_id_to_use}' for SQL generation")

    prompt_template = """
You are a BigQuery SQL expert tasked with generating SQL in the Google SQL
dialect based on the user's natural language question.
Your task is to write a Bigquery SQL query that answers the following question
while using the provided context.

**Guidelines:**

- **Table Referencing:** Always use the full table name with the database prefix
  in the SQL statement.  Tables should be referred to using a fully qualified
  name with enclosed in backticks (`) e.g.
  `project_name.dataset_name.table_name`.  Table names are case sensitive.
  **IMPORTANT:** You MUST use the dataset `{DATASET_ID}` for all table references.
  Do NOT use any other dataset name.
  
- **CRITICAL - CLIENT/MARK FILTERING:**
  The dataset `{DATASET_ID}` already contains ONLY the data for a specific client/mark.
  The dataset name itself IS the client identifier (e.g., if dataset is "tempodeco", 
  all data in that dataset is already for "tempodeco").
  **DO NOT add filters for client name, mark name, account_name, brand, or similar 
  client/mark identifiers in your WHERE clause.**
  **DO NOT filter by columns like account_name, client_name, brand_name, etc. 
  that might contain the client/mark name mentioned in the question.**
  The dataset isolation is handled at the dataset level, not at the query level.
  Example: If the question mentions "tempodeco" and the dataset is "tempodeco", 
  DO NOT add `WHERE account_name = 'tempodeco'` or similar filters.
  
- **Joins:** Join as few tables as possible. When joining tables, ensure all
  join columns are the same data type. Analyze the database and the table schema
  provided to understand the relationships between columns and tables.
- **Aggregations:**  Use all non-aggregated columns from the `SELECT` statement
  in the `GROUP BY` clause.
- **SQL Syntax:** Return syntactically and semantically correct SQL for BigQuery
  with proper relation mapping (i.e., project_id, owner, table, and column
  relation). Use SQL `AS` statement to assign a new name temporarily to a table
  column or even a table wherever needed. Always enclose subqueries and union
  queries in parentheses.
- **Column Usage:** Use *ONLY* the column names (column_name) mentioned in the
  Table Schema. Do *NOT* use any other column names. Associate `column_name`
  mentioned in the Table Schema only to the `table_name` specified under Table
  Schema.
- **FILTERS:** You should write query effectively  to reduce and minimize the
  total rows to be returned. For example, you can use filters (like `WHERE`,
  `HAVING`, etc.) for dates, metrics, campaign names, etc. BUT NOT for client/mark names.
  Apply filters for business logic (dates, status, metrics) but NOT for client identification.
- **LIMIT ROWS:**  The maximum number of rows returned should be less than
  {MAX_NUM_ROWS}.

**Schema:**

The database structure is defined by the following table schemas (possibly with
sample rows):

```
{SCHEMA}
```

**Current Date Context:**
Today's date is: {CURRENT_DATE}
- When the question mentions a date without a year (e.g., "22 de diciembre", "December 22"), 
  use the current year ({CURRENT_YEAR}) unless the context clearly indicates a different year.
- If the question says "el día 22 de diciembre", interpret it as "{CURRENT_YEAR}-12-22".
- Always use the current year ({CURRENT_YEAR}) for dates mentioned without a year specification.
- Only use a different year if explicitly mentioned in the question (e.g., "22 de diciembre de 2023").

**Natural language question:**

```
{QUESTION}
```

**Think Step-by-Step:** Carefully consider the schema, question, guidelines, current date context, and
best practices outlined above to generate the correct BigQuery SQL.

   """

    # Obtener database_settings del contexto
    db_settings = tool_context.state.get("database_settings", {})
    if isinstance(db_settings, dict) and "bigquery" in db_settings:
        schema = db_settings["bigquery"]["schema"]
        dataset_id_from_settings = db_settings["bigquery"].get("dataset_id")
    else:
        # Fallback si no está en el formato esperado
        schema = {}
        dataset_id_from_settings = None
    
    # Obtener dataset_id para el prompt (prioridad: contexto > settings > default)
    dataset_id_for_prompt = (
        dataset_id_to_use or 
        dataset_id_from_settings or 
        tool_context.state.get("dataset_id") or
        dataset_id
    )
    
    if not dataset_id_for_prompt:
        logger.warning("No dataset_id found, using default from environment")
        dataset_id_for_prompt = dataset_id

    # Obtener fecha actual para el prompt
    current_date = date.today()
    current_year = current_date.year
    
    prompt = prompt_template.format(
        MAX_NUM_ROWS=MAX_NUM_ROWS, 
        SCHEMA=schema, 
        QUESTION=question,
        DATASET_ID=dataset_id_for_prompt,
        CURRENT_DATE=current_date.isoformat(),
        CURRENT_YEAR=current_year
    )

    response = llm_client.models.generate_content(
        model=os.getenv("BASELINE_NL2SQL_MODEL", ""),
        contents=prompt,
        config={"temperature": 0.1},
    )

    sql = response.text
    if sql:
        sql = sql.replace("```sql", "").replace("```", "").strip()
    
    # Validar y corregir que la query use el dataset correcto
    if dataset_id_for_prompt and dataset_id_for_prompt != dataset_id:
        # Reemplazar referencias al dataset por defecto con el dataset del cliente
        data_project_id = tool_context.state.get("database_settings", {}).get("data_project_id") or data_project
        old_dataset_ref = f"`{data_project_id}.{dataset_id}"
        new_dataset_ref = f"`{data_project_id}.{dataset_id_for_prompt}"
        
        if old_dataset_ref in sql:
            sql = sql.replace(old_dataset_ref, new_dataset_ref)
            logger.info(f"Corrected dataset reference in SQL to use '{dataset_id_for_prompt}'")
        
        # También verificar referencias sin project
        if f".{dataset_id}." in sql or f".{dataset_id}`" in sql:
            sql = sql.replace(f".{dataset_id}.", f".{dataset_id_for_prompt}.")
            sql = sql.replace(f".{dataset_id}`", f".{dataset_id_for_prompt}`")
            logger.info(f"Corrected dataset reference in SQL to use '{dataset_id_for_prompt}'")

    logger.debug("bigquery_nl2sql - sql:\n%s", sql)

    tool_context.state["sql_query"] = sql
    tool_context.state["dataset_id"] = dataset_id_for_prompt

    return sql
