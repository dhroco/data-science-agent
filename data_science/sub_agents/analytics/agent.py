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

"""Analytics Agent: generate nl2py and use code interpreter to run the code."""
import os

from google.adk.agents import Agent
from google.adk.code_executors import VertexAiCodeExecutor

from .prompts import return_instructions_analytics
from ...utils.utils import Gemini3

# Get code interpreter extension name from environment if provided
# This prevents the executor from trying to create a new extension
# which is especially important when running with multiple workers
code_interpreter_extension_name = os.getenv("CODE_INTERPRETER_EXTENSION_NAME")

# Configure code executor
code_executor_kwargs = {
    "optimize_data_file": True,
    "stateful": True,
}

# Use existing extension if provided to avoid creating duplicates
if code_interpreter_extension_name:
    code_executor_kwargs["resource_name"] = code_interpreter_extension_name

analytics_agent = Agent(
    model=Gemini3(model=os.getenv("ANALYTICS_AGENT_MODEL", "")),
    name="analytics_agent",
    instruction=return_instructions_analytics(),
    code_executor=VertexAiCodeExecutor(**code_executor_kwargs),
)
