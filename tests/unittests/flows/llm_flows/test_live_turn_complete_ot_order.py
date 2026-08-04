# Copyright 2026 Google LLC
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

"""Regression tests for Live turnComplete before finished outputTranscription."""

from __future__ import annotations

from google.adk.agents.llm_agent import Agent
from google.adk.events.event import Event
from google.adk.flows.llm_flows import base_llm_flow
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
import pytest
from unittest import mock

from ... import testing_utils
from .test_base_llm_flow import BaseLlmFlowForTesting


def test_live_turn_complete_may_surface_requires_finished_ot():
  boundary = base_llm_flow._LiveOutputTranscriptionBoundary(
      saw_output_transcription=True,
      output_transcription_finished=False,
      saw_output_transcription_this_pass=True,
      output_transcription_finished_this_pass=False,
  )
  response = LlmResponse(
      turn_complete=True,
      output_transcription=types.Transcription(
          text='partial', finished=False
      ),
  )
  assert not base_llm_flow._live_turn_complete_may_surface(boundary, response)


def test_live_turn_complete_may_surface_rejects_tc_before_any_ot():
  boundary = base_llm_flow._LiveOutputTranscriptionBoundary()
  response = LlmResponse(turn_complete=True)
  assert not base_llm_flow._live_turn_complete_may_surface(boundary, response)


def test_live_turn_complete_may_surface_rejects_bare_tc_with_stale_prior_pass():
  boundary = base_llm_flow._LiveOutputTranscriptionBoundary(
      saw_output_transcription=True,
      output_transcription_finished=True,
      saw_output_transcription_this_pass=False,
      output_transcription_finished_this_pass=True,
  )
  response = LlmResponse(turn_complete=True)
  assert not base_llm_flow._live_turn_complete_may_surface(boundary, response)


def test_live_turn_complete_may_surface_blocks_when_tools_in_flight():
  boundary = base_llm_flow._LiveOutputTranscriptionBoundary(
      saw_output_transcription_this_pass=True,
      output_transcription_finished_this_pass=True,
      pending_function_responses=1,
  )
  response = LlmResponse(turn_complete=True)
  assert not base_llm_flow._live_turn_complete_may_surface(boundary, response)


def test_live_turn_complete_may_surface_allows_bare_tc_after_tools_when_prose_done():
  boundary = base_llm_flow._LiveOutputTranscriptionBoundary(
      sailor_prose_finished=True,
  )
  assert base_llm_flow._deferred_turn_complete_may_surface(boundary)
  assert not base_llm_flow._live_turn_complete_may_surface(
      boundary, LlmResponse(turn_complete=True)
  )


def test_live_turn_complete_may_surface_allows_finished_ot():
  boundary = base_llm_flow._LiveOutputTranscriptionBoundary(
      saw_output_transcription=True,
      output_transcription_finished=True,
      saw_output_transcription_this_pass=True,
      output_transcription_finished_this_pass=True,
  )
  response = LlmResponse(turn_complete=True)
  assert base_llm_flow._live_turn_complete_may_surface(boundary, response)


@pytest.mark.asyncio
async def test_postprocess_live_defers_turn_complete_until_ot_finishes():
  flow = BaseLlmFlowForTesting()
  agent = Agent(name='root_agent', model='gemini-2.5-flash')
  ctx = await testing_utils.create_invocation_context(agent=agent)
  llm_request = LlmRequest()
  base_event = Event(
      invocation_id=ctx.invocation_id,
      author=agent.name,
  )

  events = []
  async for event in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(
          output_transcription=types.Transcription(
              text='Hello', finished=False
          ),
      ),
      Event.model_validate(base_event.model_dump()),
  ):
    events.append(event)

  async for event in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(turn_complete=True),
      Event.model_validate(base_event.model_dump()),
  ):
    events.append(event)

  assert events[0].output_transcription is not None
  assert not events[0].turn_complete
  assert events[1].turn_complete is None

  finished = []
  async for event in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(
          output_transcription=types.Transcription(
              text=' world', finished=True
          ),
      ),
      Event.model_validate(base_event.model_dump()),
  ):
    finished.append(event)

  assert finished[0].turn_complete is True


@pytest.mark.asyncio
async def test_postprocess_live_holds_bare_tc_after_prior_pass_finished_ot():
  flow = BaseLlmFlowForTesting()
  agent = Agent(name='root_agent', model='gemini-2.5-flash')
  ctx = await testing_utils.create_invocation_context(agent=agent)
  llm_request = LlmRequest()
  base_event = Event(
      invocation_id=ctx.invocation_id,
      author=agent.name,
  )

  pass_one = []
  async for event in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(
          output_transcription=types.Transcription(
              text='Pass one prose', finished=True
          ),
          turn_complete=True,
      ),
      Event.model_validate(base_event.model_dump()),
  ):
    pass_one.append(event)

  assert pass_one[0].output_transcription is not None
  assert not pass_one[0].turn_complete

  pass_one_tc = []
  async for event in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(turn_complete=True),
      Event.model_validate(base_event.model_dump()),
  ):
    pass_one_tc.append(event)

  assert pass_one_tc[0].turn_complete is True

  pass_two = []
  async for event in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(turn_complete=True),
      Event.model_validate(base_event.model_dump()),
  ):
    pass_two.append(event)

  assert pass_two[0].turn_complete is None

  pass_two_ot = []
  async for event in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(
          output_transcription=types.Transcription(
              text='Pass two prose', finished=True
          ),
      ),
      Event.model_validate(base_event.model_dump()),
  ):
    pass_two_ot.append(event)

  assert pass_two_ot[0].turn_complete is True


@pytest.mark.asyncio
async def test_postprocess_live_defers_turn_complete_until_tools_finish():
  flow = BaseLlmFlowForTesting()
  agent = Agent(name='root_agent', model='gemini-2.5-flash')
  ctx = await testing_utils.create_invocation_context(agent=agent)
  llm_request = LlmRequest()
  base_event = Event(
      invocation_id=ctx.invocation_id,
      author=agent.name,
  )

  async def fake_handle_function_calls_live(
      invocation_context, model_response_event, tools_dict
  ):
    return Event(
        invocation_id=invocation_context.invocation_id,
        author='user',
        content=types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name='search', response={'ok': True}
                    )
                )
            ],
        ),
    )

  with mock.patch.object(
      base_llm_flow.functions,
      'handle_function_calls_live',
      side_effect=fake_handle_function_calls_live,
  ):
    events = []
    async for event in flow._postprocess_live(
        ctx,
        llm_request,
        LlmResponse(
            output_transcription=types.Transcription(
                text='Searching', finished=True
            ),
            turn_complete=True,
        ),
        Event.model_validate(base_event.model_dump()),
    ):
      events.append(event)

    async for event in flow._postprocess_live(
        ctx,
        llm_request,
        LlmResponse(
            content=types.Content(
                role='model',
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name='search', args={'q': 'miami'}
                        )
                    )
                ],
            ),
        ),
        Event.model_validate(base_event.model_dump()),
    ):
      events.append(event)

    async for event in flow._postprocess_live(
        ctx,
        llm_request,
        LlmResponse(turn_complete=True),
        Event.model_validate(base_event.model_dump()),
    ):
      events.append(event)

  assert events[0].output_transcription is not None
  assert not events[0].turn_complete
  assert events[1].get_function_calls()
  assert not events[1].turn_complete
  assert events[2].get_function_responses()
  assert events[3].turn_complete is True
