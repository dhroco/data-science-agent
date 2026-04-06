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

"""Database Agent: get data from database (BigQuery) using NL2SQL."""

import logging
import os
from datetime import date
from typing import Any, Dict, Optional

from ...utils.utils import get_env_var, USER_AGENT, Gemini3
from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.tools import BaseTool, ToolContext
from google.adk.tools.bigquery import BigQueryToolset
from google.adk.tools.bigquery.config import BigQueryToolConfig, WriteMode
from google.genai import types
from . import tools
from .chase_sql import chase_db_tools
from .prompts import return_instructions_bigquery

logger = logging.getLogger(__name__)

NL2SQL_METHOD = os.getenv("NL2SQL_METHOD", "BASELINE")

# BigQuery built-in tools in ADK
# https://google.github.io/adk-docs/tools/built-in-tools/#bigquery
ADK_BUILTIN_BQ_EXECUTE_SQL_TOOL = "execute_sql"


def setup_before_agent_call(callback_context: CallbackContext) -> None:
    """Setup the agent. El client_id debe haber sido identificado por el root agent."""
    
    # Obtener client_id del contexto (debe haber sido establecido por el root agent)
    client_id = callback_context.state.get("client_id")
    
    # Si tenemos client_id, usarlo como dataset_id
    if client_id:
        callback_context.state["dataset_id"] = client_id
        logger.info(f"Setting dataset_id to '{client_id}' based on client_id from root agent")
        
        # Obtener database_settings con el client_id identificado
        if "database_settings" not in callback_context.state:
            callback_context.state["database_settings"] = (
                tools.get_database_settings(client_id=client_id)
            )
        else:
            # Si ya existe pero tenemos un client_id nuevo, actualizar
            current_dataset = None
            if isinstance(callback_context.state["database_settings"], dict):
                if "bigquery" in callback_context.state["database_settings"]:
                    current_dataset = callback_context.state["database_settings"]["bigquery"].get("dataset_id")
                else:
                    current_dataset = callback_context.state["database_settings"].get("dataset_id")
            
            if current_dataset != client_id:
                callback_context.state["database_settings"] = (
                    tools.get_database_settings(client_id=client_id)
                )
    else:
        # Si no hay client_id, el root agent debería haberlo identificado
        logger.warning("No client_id in context. Root agent should have identified it before calling BigQuery agent.")


def validate_before_tool_execution(
    tool: BaseTool,
    args: Dict[str, Any],
    tool_context: ToolContext,
) -> Optional[Dict]:
    """Valida que el client_id esté establecido antes de ejecutar herramientas de SQL.
    
    Esta función intercepta las llamadas a herramientas de SQL (nl2sql, execute_sql)
    y verifica que el client_id haya sido identificado por el root agent.
    """
    # Herramientas que requieren client_id identificado
    sql_tools = [
        "initial_bq_nl2sql",
        "bigquery_nl2sql",
        ADK_BUILTIN_BQ_EXECUTE_SQL_TOOL,
    ]
    
    # Si la herramienta es una de las que requiere client_id
    if tool.name in sql_tools:
        client_id = tool_context.state.get("client_id")
        
        if not client_id:
            error_message = (
                "ERROR: No se ha identificado el client_id. "
                "El root agent debe identificar el client_id antes de llamar al BigQuery agent. "
                "Por favor, asegúrate de mencionar el nombre del cliente/marca en tu pregunta."
            )
            logger.error(error_message)
            return {
                "status": "ERROR",
                "error": error_message,
                "message": error_message,
            }
    
    return None


def store_results_in_context(
    tool: BaseTool,
    args: Dict[str, Any],
    tool_context: ToolContext,
    tool_response: Dict,
) -> Optional[Dict]:

    # We are setting a state for the data science agent to be able to use the
    # sql query results as context
    if tool.name == ADK_BUILTIN_BQ_EXECUTE_SQL_TOOL:
        if tool_response["status"] == "SUCCESS":
            tool_context.state["bigquery_query_result"] = tool_response["rows"]

    return None


bigquery_tool_filter = [ADK_BUILTIN_BQ_EXECUTE_SQL_TOOL]
bigquery_tool_config = BigQueryToolConfig(
    write_mode=WriteMode.BLOCKED, application_name=USER_AGENT
)
bigquery_toolset = BigQueryToolset(
    tool_filter=bigquery_tool_filter, bigquery_tool_config=bigquery_tool_config
)

bigquery_agent = LlmAgent(
    #model=os.getenv("BIGQUERY_AGENT_MODEL", ""),
    model=Gemini3(model=os.getenv("BIGQUERY_AGENT_MODEL", "")),
    name="bigquery_agent",
    instruction=return_instructions_bigquery(),
    tools=[
        (
            chase_db_tools.initial_bq_nl2sql
            if NL2SQL_METHOD == "CHASE"
            else tools.bigquery_nl2sql
        ),
        bigquery_toolset,
    ],
    global_instruction=(
        f"""
        Today's date: {date.today()}
        When dates are mentioned without a year (e.g., "22 de diciembre"), use the current year ({date.today().year}).
        """
    ),
    before_agent_callback=setup_before_agent_call,
    before_tool_callback=validate_before_tool_execution,  # Valida client_id antes de ejecutar SQL
    after_tool_callback=store_results_in_context,
    generate_content_config=types.GenerateContentConfig(temperature=0.01),
)
