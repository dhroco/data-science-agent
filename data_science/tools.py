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

"""Tools for the ADK Sampmles Data Science Agent."""

import logging

from google.adk.tools import ToolContext
from google.adk.tools.agent_tool import AgentTool

from .sub_agents import analytics_agent, bigquery_agent, bqml_agent
from .sub_agents.bigquery import tools as bq_tools

logger = logging.getLogger(__name__)


def get_available_client_ids(tool_context: ToolContext) -> str:
    """Obtiene la lista de todos los client_ids disponibles desde client_platform_mapping.
    
    Esta herramienta debe ser usada ANTES de ejecutar cualquier query de BigQuery
    para obtener la lista de clientes disponibles.
    
    Args:
        tool_context: Contexto de herramientas para compartir estado
        
    Returns:
        String con la lista de client_ids disponibles, uno por línea
    """
    return bq_tools.get_available_client_ids(tool_context)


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
    return bq_tools.identify_client_id(user_prompt, tool_context)


async def call_bigquery_agent(
    question: str,
    tool_context: ToolContext,
):
    """Tool to call bigquery database (nl2sql) agent.
    
    El root agent ya identificó el client_id antes de llamar a esta función.
    El client_id debe estar en tool_context.state["client_id"] y se usará como dataset_id.
    """
    logger.debug("call_bigquery_agent: %s", question)
    
    # El client_id debe haber sido identificado por el root agent
    client_id = tool_context.state.get("client_id")
    if client_id:
        tool_context.state["dataset_id"] = client_id
        logger.debug(f"Using client_id '{client_id}' as dataset_id (identified by root agent)")
    else:
        logger.warning(
            "No client_id found in context. "
            "The root agent should have identified it before calling this function. "
            "Proceeding without client_id filtering."
        )

    agent_tool = AgentTool(agent=bigquery_agent)

    bigquery_agent_output = await agent_tool.run_async(
        args={"request": question}, tool_context=tool_context
    )
    tool_context.state["bigquery_agent_output"] = bigquery_agent_output
    return bigquery_agent_output


async def call_analytics_agent(
    question: str,
    tool_context: ToolContext,
):
    """
    This tool can generate Python code to process and analyze a dataset.

    Some of the tasks it can do in Python include:
    * Creating graphics for data visualization;
    * Processing or filtering existing datasets;
    * Combining datasets to create a joined dataset for further analysis.

    The Python modules available to it are:
    * io
    * math
    * re
    * matplotlib.pyplot
    * numpy
    * pandas

    The tool DOES NOT have the ability to retrieve additional data from
    a database. Only the data already retrieved will be analyzed.

    Args:
        question (str): Natural language question or analytics request.
        tool_context (ToolContext): The tool context to use for generating the
            SQL query.

    Returns:
        Response from the analytics agent.

    """
    logger.debug("call_analytics_agent: %s", question)

    # if question == "N/A":
    #    return tool_context.state["db_agent_output"]

    bigquery_data = ""

    if "bigquery_query_result" in tool_context.state:
        bigquery_data = tool_context.state["bigquery_query_result"]

    question_with_data = f"""
  Question to answer: {question}

  Actual data to analyze this question is available in the following data
  tables:

  <BIGQUERY>
  {bigquery_data}
  </BIGQUERY>

  """

    agent_tool = AgentTool(agent=analytics_agent)

    analytics_agent_output = await agent_tool.run_async(
        args={"request": question_with_data}, tool_context=tool_context
    )
    tool_context.state["analytics_agent_output"] = analytics_agent_output
    return analytics_agent_output


async def call_bqml_agent(
    question: str,
    tool_context: ToolContext,
):
    """
    This tool can generate and execute BigQuery ML (BQML) code for machine learning tasks.

    The BQML agent can:
    * Create and train ML models in BigQuery
    * Query existing BQML models
    * Get information from the BQML Reference Guide using RAG
    * Execute SQL queries for data exploration

    Args:
        question (str): Natural language question about BQML tasks.
        tool_context (ToolContext): The tool context to use.

    Returns:
        Response from the BQML agent.
    """
    logger.debug("call_bqml_agent: %s", question)

    agent_tool = AgentTool(agent=bqml_agent)

    bqml_agent_output = await agent_tool.run_async(
        args={"request": question}, tool_context=tool_context
    )
    tool_context.state["bqml_agent_output"] = bqml_agent_output
    return bqml_agent_output
