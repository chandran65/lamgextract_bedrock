# Copyright 2025 Google LLC.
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

"""Bedrock provider for LangExtract."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
from typing import Any, Iterator, Sequence

from langextract.core import base_model
from langextract.core import data
from langextract.core import exceptions
from langextract.core import schema
from langextract.core import types as core_types
from langextract.providers import patterns
from langextract.providers import router


@router.register(
    *patterns.BEDROCK_PATTERNS,
    priority=patterns.BEDROCK_PRIORITY,
)
@dataclasses.dataclass(init=False)
class BedrockLanguageModel(base_model.BaseLanguageModel):
  """Language model inference using AWS Bedrock."""

  model_id: str
  region_name: str | None = None
  aws_profile: str | None = None
  aws_access_key_id: str | None = None
  aws_secret_access_key: str | None = None
  aws_session_token: str | None = None
  format_type: data.FormatType = data.FormatType.JSON
  temperature: float | None = None
  max_workers: int = 5
  api_method: str = 'converse'
  _client: Any = dataclasses.field(default=None, repr=False, compare=False)
  _extra_kwargs: dict[str, Any] = dataclasses.field(
      default_factory=dict, repr=False, compare=False
  )

  def __init__(
      self,
      model_id: str,
      region_name: str | None = None,
      aws_profile: str | None = None,
      aws_access_key_id: str | None = None,
      aws_secret_access_key: str | None = None,
      aws_session_token: str | None = None,
      format_type: data.FormatType = data.FormatType.JSON,
      temperature: float | None = None,
      max_workers: int = 5,
      api_method: str = 'converse',
      **kwargs,
  ) -> None:
    """Initialize the Bedrock language model.

    Args:
      model_id: The Bedrock model ID to use.
      region_name: AWS region name.
      aws_profile: AWS profile name.
      aws_access_key_id: AWS access key ID.
      aws_secret_access_key: AWS secret access key.
      aws_session_token: AWS session token.
      format_type: Output format (JSON or YAML).
      temperature: Sampling temperature.
      max_workers: Maximum number of parallel API calls.
      api_method: API method to use ('converse' or 'invoke').
      **kwargs: Ignored extra parameters.
    """
    try:
      # pylint: disable=import-outside-toplevel
      import boto3
    except ImportError as e:
      raise exceptions.InferenceConfigError(
          'Bedrock provider requires boto3 package. '
          'Install with: pip install boto3'
      ) from e

    # Clean model ID if it has 'bedrock/' prefix
    self.model_id = model_id.removeprefix('bedrock/')
    self.region_name = region_name or os.environ.get('AWS_DEFAULT_REGION', 'us-east-1')
    self.aws_profile = aws_profile
    self.aws_access_key_id = aws_access_key_id
    self.aws_secret_access_key = aws_secret_access_key
    self.aws_session_token = aws_session_token
    self.format_type = format_type
    self.temperature = temperature
    self.max_workers = max_workers
    self.api_method = api_method

    # Initialize the Bedrock client
    session = boto3.Session(
        profile_name=self.aws_profile,
        aws_access_key_id=self.aws_access_key_id,
        aws_secret_access_key=self.aws_secret_access_key,
        aws_session_token=self.aws_session_token,
        region_name=self.region_name,
    )
    self._client = session.client('bedrock-runtime')

    super().__init__(
        constraint=schema.Constraint(constraint_type=schema.ConstraintType.NONE)
    )
    self._extra_kwargs = kwargs or {}

  def _process_prompt_invoke(self, prompt, config) -> str:
    """Process prompt using legacy invoke_model API."""
    # Note: Body format varies by provider. This is a generic implementation.
    body = {'prompt': prompt}
    body.update(config)
    
    # Handle common parameter name differences
    if 'maxTokens' in config and 'max_tokens_to_sample' not in body:
      body['max_tokens_to_sample'] = config['maxTokens']

    response = self._client.invoke_model(
        modelId=self.model_id,
        body=json.dumps(body),
        contentType='application/json',
        accept='application/json',
    )
    response_body = json.loads(response['body'].read())
    
    # Try to find completion text in common response fields
    for field in ['completion', 'outputText', 'generation', 'text']:
      if field in response_body:
        return response_body[field]
    
    return json.dumps(response_body)

  def _process_single_prompt(
      self, prompt: str, config: dict
  ) -> core_types.ScoredOutput:
    """Process a single prompt and return a ScoredOutput."""
    try:
      if self.api_method == 'invoke':
        output_text = self._process_prompt_invoke(prompt, config)
        return core_types.ScoredOutput(score=1.0, output=output_text)

      # Base parameters for the Converse API
      messages = [{'role': 'user', 'content': [{'text': prompt}]}]
      
      system_message = ''
      if self.format_type == data.FormatType.JSON:
        system_message = 'You are a helpful assistant that responds in JSON format.'
      elif self.format_type == data.FormatType.YAML:
        system_message = 'You are a helpful assistant that responds in YAML format.'

      # Check for tools and tool executor
      tools = config.get('tools')
      tool_executor = config.get('tool_executor')
      tool_choice = config.get('tool_choice', {'auto': {}})

      while True:
        converse_params = {
            'modelId': self.model_id,
            'messages': messages,
        }

        if system_message:
          converse_params['system'] = [{'text': system_message}]

        # Tool configuration
        if tools:
          converse_params['toolConfig'] = {'tools': tools, 'toolChoice': tool_choice}

        # Inference configuration
        inf_config = {}
        temp = config.get('temperature', self.temperature)
        if temp is not None:
          inf_config['temperature'] = temp
        
        if (v := config.get('max_output_tokens')) is not None:
          inf_config['maxTokens'] = v
        if (v := config.get('top_p')) is not None:
          inf_config['topP'] = v
        if (v := config.get('stop')) is not None:
          inf_config['stopSequences'] = v if isinstance(v, list) else [v]

        if inf_config:
          converse_params['inferenceConfig'] = inf_config

        # Call Bedrock Converse API
        response = self._client.converse(**converse_params)

        # Extract response content
        content = response['output']['message']['content']
        
        # Check for tool use
        tool_use_part = next(
            (p['toolUse'] for p in content if 'toolUse' in p), None
        )

        if tool_use_part and tool_executor:
          tool_name = tool_use_part.get('toolName') or tool_use_part.get('name')
          tool_input = tool_use_part.get('input') or {}
          tool_use_id = tool_use_part.get('toolUseId') or tool_use_part.get('id', 'tool-1')

          # Execute tool
          if tool_name in tool_executor:
            try:
              tool_result = tool_executor[tool_name](tool_input)
            except Exception as exc:
              tool_result = {'error': str(exc)}
          else:
            tool_result = {'error': f"No executor for tool '{tool_name}'"}

          # Append assistant's tool-call and user's tool-result to history
          messages.append({'role': 'assistant', 'content': content})
          messages.append({
              'role': 'user',
              'content': [
                  {
                      'toolResult': {
                          'toolUseId': tool_use_id,
                          'content': [{'json': tool_result}],
                      }
                  }
              ],
          })
          continue  # Re-run inference with tool result

        # Return text result
        output_text = ''
        for part in content:
          if 'text' in part:
            output_text += part['text']
          elif 'json' in part:
            output_text += json.dumps(part['json'])
        
        return core_types.ScoredOutput(score=1.0, output=output_text)

    except Exception as e:
      raise exceptions.InferenceRuntimeError(
          f'Bedrock API error: {str(e)}', original=e
      ) from e

  def infer(
      self, batch_prompts: Sequence[str], **kwargs
  ) -> Iterator[Sequence[core_types.ScoredOutput]]:
    """Runs inference on a list of prompts via Bedrock's Converse API.

    Args:
      batch_prompts: A list of string prompts.
      **kwargs: Additional generation params.

    Yields:
      Lists of ScoredOutputs.
    """
    merged_kwargs = self.merge_kwargs(kwargs)
    config = {}

    for key in [
        'temperature', 'max_output_tokens', 'top_p', 'stop', 
        'tools', 'tool_executor', 'tool_choice'
    ]:
      if key in merged_kwargs:
        config[key] = merged_kwargs[key]

    # Use parallel processing for batches
    if len(batch_prompts) > 1 and self.max_workers > 1:
      with concurrent.futures.ThreadPoolExecutor(
          max_workers=min(self.max_workers, len(batch_prompts))
      ) as executor:
        future_to_index = {
            executor.submit(
                self._process_single_prompt, prompt, config.copy()
            ): i
            for i, prompt in enumerate(batch_prompts)
        }

        results: list[core_types.ScoredOutput | None] = [None] * len(
            batch_prompts
        )
        for future in concurrent.futures.as_completed(future_to_index):
          index = future_to_index[future]
          try:
            results[index] = future.result()
          except Exception as e:
            raise exceptions.InferenceRuntimeError(
                f'Parallel inference error: {str(e)}', original=e
            ) from e

        for result in results:
          if result is None:
            raise exceptions.InferenceRuntimeError(
                'Failed to process one or more prompts'
            )
          yield [result]
    else:
      for prompt in batch_prompts:
        yield [self._process_single_prompt(prompt, config.copy())]
