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

import json
import os
import sys
from vertexai.preview.extensions import Extension
from google.adk.models import Gemini
from functools import cached_property
from google.genai import Client, types
from google.adk import version
USER_AGENT = "adk-samples-data-science-agent"

# Constants from google.adk.models.google_llm
_AGENT_ENGINE_TELEMETRY_TAG = 'remote_reasoning_engine'
_AGENT_ENGINE_TELEMETRY_ENV_VARIABLE_NAME = 'GOOGLE_CLOUD_AGENT_ENGINE_ID'

# Export list for cloudpickle compatibility
__all__ = ['Gemini3', 'USER_AGENT', 'get_env_var', 'get_image_bytes', 'extract_json_from_model_output', 'list_all_extensions']

class Gemini3(Gemini):

    @cached_property
    def api_client(self) -> Client:
        """Provides the api client with explicit configuration.

        Returns:
        The api client initialized with specific location and http_options.
        """
        # Ensure project ID is retrieved, falling back to a placeholder or raising an error if needed.
        project = os.getenv("GOOGLE_CLOUD_PROJECT", "incrementa")
        
        # Explicitly setting location to 'global' to avoid regional endpoint resolution issues
        location = "global"
        
        # Build tracking headers manually to avoid property evaluation issues with Pydantic
        framework_label = f'google-adk/{version.__version__}'
        if os.environ.get(_AGENT_ENGINE_TELEMETRY_ENV_VARIABLE_NAME):
            framework_label = f'{framework_label}+{_AGENT_ENGINE_TELEMETRY_TAG}'
        language_label = 'gl-python/' + sys.version.split()[0]
        version_header_value = f'{framework_label} {language_label}'
        tracking_headers = {
            'x-goog-api-client': version_header_value,
            'user-agent': version_header_value,
        }

        return Client(
            project=project,
            location=location,
            http_options=types.HttpOptions(
                headers=tracking_headers,
                retry_options=self.retry_options,
            )
        )


def list_all_extensions():
    extensions = Extension.list(location="us-central1")
    for extension in extensions:
        print("Name:", extension.gca_resource.name)
        print("Display Name:", extension.gca_resource.display_name)
        print("Description:", extension.gca_resource.description)


def get_env_var(var_name: str):
    """Retrieves the value of an environment variable.

    Args:
      var_name: The name of the environment variable.

    Returns:
      The value of the environment variable, or None if it is not set.

    Raises:
      ValueError: If the environment variable is not set.
    """

    try:
        value = os.environ[var_name]
        return value
    except KeyError as exc:
        raise ValueError(f"Missing environment variable: {var_name}") from exc


def get_image_bytes(filepath):
    """Reads an image file and returns its bytes.

    Args:
      filepath: The path to the image file.

    Returns:
      The bytes of the image file, or None if the file does not exist or cannot
      be read.
    """
    try:
        with open(filepath, "rb") as f:  # "rb" mode for reading in binary
            image_bytes = f.read()
        return image_bytes
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None


def extract_json_from_model_output(model_output):
    """Extracts JSON object from a string that potentially contains markdown
    code fences.

    Args:
      model_output: A string potentially containing a JSON object wrapped in
        markdown code fences (```json ... ```).

    Returns:
      A Python dictionary representing the extracted JSON object,
      or None if JSON extraction fails.
    """
    try:
        cleaned_output = (
            model_output.replace("```json", "").replace("```", "").strip()
        )
        json_object = json.loads(cleaned_output)
        return json_object
    except json.JSONDecodeError as e:
        msg = f"Error decoding JSON: {e}"
        print(msg)
        return {"error": msg}


if __name__ == "__main__":
    list_all_extensions()
