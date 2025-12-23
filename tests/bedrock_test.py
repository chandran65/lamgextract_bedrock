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

"""Tests for Bedrock provider."""

from unittest import mock
from absl.testing import absltest
from langextract.providers import bedrock
from langextract.core import data

class BedrockProviderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mock_boto3 = mock.patch('boto3.Session').start()
    self.mock_client = self.mock_boto3.return_value.client.return_value
    self.addCleanup(mock.patch.stopall)

  def test_initialization(self):
    model = bedrock.BedrockLanguageModel(
        model_id='anthropic.claude-3-sonnet-20240229-v1:0',
        region_name='us-east-1',
        aws_access_key_id='test-key',
        aws_secret_access_key='test-secret'
    )
    self.assertEqual(model.model_id, 'anthropic.claude-3-sonnet-20240229-v1:0')
    self.mock_boto3.assert_called_once_with(
        profile_name=None,
        aws_access_key_id='test-key',
        aws_secret_access_key='test-secret',
        aws_session_token=None,
        region_name='us-east-1'
    )

  def test_infer_single_prompt(self):
    model = bedrock.BedrockLanguageModel(model_id='test-model')
    
    self.mock_client.converse.return_value = {
        'output': {
            'message': {
                'content': [{'text': '{"result": "ok"}'}]
            }
        }
    }

    results = list(model.infer(['hello']))
    
    self.assertEqual(len(results), 1)
    self.assertEqual(results[0][0].output, '{"result": "ok"}')
    
    self.mock_client.converse.assert_called_once()
    args, kwargs = self.mock_client.converse.call_args
    self.assertEqual(kwargs['modelId'], 'test-model')
    self.assertEqual(kwargs['messages'][0]['content'][0]['text'], 'hello')

  def test_infer_with_config(self):
    model = bedrock.BedrockLanguageModel(model_id='test-model', temperature=0.7)
    
    self.mock_client.converse.return_value = {
        'output': {
            'message': {
                'content': [{'text': 'response'}]
            }
        }
    }

    list(model.infer(['hello'], max_output_tokens=100))
    
    _, kwargs = self.mock_client.converse.call_args
    self.assertEqual(kwargs['inferenceConfig']['temperature'], 0.7)
    self.assertEqual(kwargs['inferenceConfig']['maxTokens'], 100)

  def test_system_message_json(self):
    model = bedrock.BedrockLanguageModel(
        model_id='test-model', 
        format_type=data.FormatType.JSON
    )
    
    self.mock_client.converse.return_value = {
        'output': {
            'message': {
                'content': [{'text': '{}'}]
            }
        }
    }

    list(model.infer(['hello']))
    
    _, kwargs = self.mock_client.converse.call_args
    self.assertIn('JSON format', kwargs['system'][0]['text'])

if __name__ == '__main__':
  absltest.main()
