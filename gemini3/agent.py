from google.adk.agents.llm_agent import Agent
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


root_agent = Agent(
    model=Gemini3(model='gemini-3-flash-preview'),
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction='Answer user questions to the best of your knowledge',
)
