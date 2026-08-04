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

  assert pass_one[0].turn_complete is True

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
async def test_postprocess_live_resets_boundary_on_user_input_start():
  flow = BaseLlmFlowForTesting()
  agent = Agent(name='root_agent', model='gemini-2.5-flash')
  ctx = await testing_utils.create_invocation_context(agent=agent)
  llm_request = LlmRequest()
  base_event = Event(
      invocation_id=ctx.invocation_id,
      author=agent.name,
  )

  async for _ in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(
          output_transcription=types.Transcription(
              text='Prior answer', finished=False
          ),
      ),
      Event.model_validate(base_event.model_dump()),
  ):
    pass

  async for _ in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(turn_complete=True),
      Event.model_validate(base_event.model_dump()),
  ):
    pass

  boundary = flow._live_output_transcription_boundary(ctx)
  assert boundary.pending_turn_complete

  async for _ in flow._postprocess_live(
      ctx,
      llm_request,
      LlmResponse(
          input_transcription=types.Transcription(
              text='Next user turn', finished=False
          ),
      ),
      Event.model_validate(base_event.model_dump()),
  ):
    pass

  boundary = flow._live_output_transcription_boundary(ctx)
  assert not boundary.pending_turn_complete
  assert not boundary.saw_output_transcription_this_pass
