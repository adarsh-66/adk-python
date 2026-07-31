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

"""Regression tests for Live transfer when transfer_to_agent is not parts[0]."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import Optional

from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.llm_agent import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.flows.llm_flows.functions import merge_parallel_function_response_events
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
import pytest

from ... import testing_utils

SPECIALIST_SENTINEL = 'SPECIALIST_STARTED'
LIVE_TIMEOUT_SECONDS = 8


def set_state(key: str, value: str) -> str:
  """Ordinary tool that may be batched with transfer_to_agent."""
  return f'saved {key}={value}'


def _live_transfer_should_handoff(event: Event) -> bool:
  """Mirror BaseLlmFlow.run_live() transfer detection."""
  has_transfer_response = any(
      response.name == 'transfer_to_agent'
      for response in event.get_function_responses()
  )
  return has_transfer_response and bool(event.actions.transfer_to_agent)


def _response_event(
    name: str,
    *,
    transfer_target: Optional[str] = None,
) -> Event:
  actions = EventActions()
  if transfer_target:
    actions.transfer_to_agent = transfer_target
  return Event(
      author='coordinator_agent',
      content=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id=f'{name}-id',
                      name=name,
                      response={'result': 'ok'},
                  )
              )
          ],
      ),
      actions=actions,
  )


def _merge(*events: Event) -> Event:
  return merge_parallel_function_response_events(list(events))


def _make_coordinator_responses(
    parallel_order: str = 'set_state_first',
) -> list[LlmResponse]:
  set_state_part = types.Part.from_function_call(
      name='set_state', args={'key': 'flag', 'value': 'true'}
  )
  transfer_part = types.Part.from_function_call(
      name='transfer_to_agent', args={'agent_name': 'specialist_agent'}
  )
  if parallel_order == 'transfer_first':
    parts = [transfer_part, set_state_part]
  else:
    parts = [set_state_part, transfer_part]
  return [
      LlmResponse(
          content=types.Content(role='model', parts=parts),
          turn_complete=False,
      ),
      LlmResponse(turn_complete=True),
  ]


def _make_lone_transfer_responses() -> list[LlmResponse]:
  return [
      LlmResponse(
          content=types.Content(
              role='model',
              parts=[
                  types.Part.from_function_call(
                      name='transfer_to_agent',
                      args={'agent_name': 'specialist_agent'},
                  )
              ],
          ),
          turn_complete=False,
      ),
      LlmResponse(turn_complete=True),
  ]


def _make_parallel_non_transfer_responses() -> list[LlmResponse]:
  return [
      LlmResponse(
          content=types.Content(
              role='model',
              parts=[
                  types.Part.from_function_call(
                      name='set_state', args={'key': 'a', 'value': '1'}
                  ),
                  types.Part.from_function_call(
                      name='set_state', args={'key': 'b', 'value': '2'}
                  ),
              ],
          ),
          turn_complete=False,
      ),
      LlmResponse(turn_complete=True),
  ]


def _build_agent_pair(
    coordinator_responses: Optional[list[LlmResponse]] = None,
) -> tuple[Agent, Agent]:
  if coordinator_responses is None:
    coordinator_responses = _make_coordinator_responses('set_state_first')

  specialist_model = testing_utils.MockModel.create(
      [
          LlmResponse(
              content=types.Content(
                  role='model',
                  parts=[types.Part(text=SPECIALIST_SENTINEL)],
              ),
              turn_complete=True,
          )
      ]
  )
  specialist_agent = Agent(
      name='specialist_agent',
      model=specialist_model,
      tools=[],
  )
  coordinator_agent = Agent(
      name='coordinator_agent',
      model=testing_utils.MockModel.create(coordinator_responses),
      sub_agents=[specialist_agent],
      tools=[set_state],
  )
  return coordinator_agent, specialist_agent


def _build_runner(coordinator_responses: list[LlmResponse]) -> tuple[Runner, InMemorySessionService]:
  coordinator_agent, _ = _build_agent_pair(coordinator_responses)
  session_service = InMemorySessionService()
  runner = Runner(
      app_name='live_transfer_test',
      agent=coordinator_agent,
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      memory_service=InMemoryMemoryService(),
  )
  return runner, session_service


async def _collect_live_events(
    runner: Runner,
    session_service: InMemorySessionService,
) -> list[Event]:
  session = await session_service.create_session(
      app_name='live_transfer_test', user_id='test_user'
  )
  live_queue = LiveRequestQueue()
  live_queue.send_realtime(
      blob=types.Blob(data=b'plan my trip', mime_type='audio/pcm')
  )

  events: list[Event] = []

  async def consume() -> None:
    run_gen = runner.run_live(
        session=session,
        live_request_queue=live_queue,
        run_config=RunConfig(),
    )
    async with aclosing(run_gen) as agen:
      async for event in agen:
        events.append(event)
        specialist_text = [
            p.text
            for e in events
            if e.author == 'specialist_agent' and e.content
            for p in (e.content.parts or [])
            if p.text
        ]
        if SPECIALIST_SENTINEL in specialist_text:
          break
        coordinator_events = [
            e for e in events if e.author == 'coordinator_agent'
        ]
        if len(coordinator_events) >= 6:
          break

  try:
    await asyncio.wait_for(consume(), timeout=LIVE_TIMEOUT_SECONDS)
  except asyncio.TimeoutError:
    pass
  return events


def _run_live_sync(coordinator_responses: list[LlmResponse]) -> list[Event]:
  runner, session_service = _build_runner(coordinator_responses)
  return asyncio.run(_collect_live_events(runner, session_service))


def _specialist_text_events(events: list[Event]) -> list[str]:
  return [
      p.text
      for e in events
      if e.author == 'specialist_agent' and e.content
      for p in (e.content.parts or [])
      if p.text
  ]


def _transfer_responses_in_events(events: list[Event]) -> list[object]:
  return [
      r
      for e in events
      for r in e.get_function_responses()
      if r.name == 'transfer_to_agent'
  ]


# ---------------------------------------------------------------------------
# Event-level predicate tests (no run_live)
# ---------------------------------------------------------------------------


def test_merged_set_state_first_detects_transfer() -> None:
  merged = _merge(
      _response_event('set_state'),
      _response_event(
          'transfer_to_agent', transfer_target='specialist_agent'
      ),
  )
  assert merged.content.parts[0].function_response.name == 'set_state'
  assert merged.content.parts[1].function_response.name == 'transfer_to_agent'
  assert merged.actions.transfer_to_agent == 'specialist_agent'
  assert _live_transfer_should_handoff(merged) is True


@pytest.mark.parametrize(
    'parts_order, transfer_target, expected',
    [
      (
          ['set_state', 'transfer_to_agent'],
          'specialist_agent',
          True,
      ),
      (
          ['transfer_to_agent', 'set_state'],
          'specialist_agent',
          True,
      ),
      (
          ['transfer_to_agent'],
          'specialist_agent',
          True,
      ),
      (
          ['set_state', 'set_state'],
          None,
          False,
      ),
      (
          ['transfer_to_agent'],
          None,
          False,
      ),
      (
          ['set_state'],
          'specialist_agent',
          False,
      ),
    ],
)
def test_live_transfer_predicate_matrix(
    parts_order: list[str],
    transfer_target: Optional[str],
    expected: bool,
) -> None:
  events = [
      _response_event(
          name,
          transfer_target=transfer_target
          if name == 'transfer_to_agent'
          else None,
      )
      for name in parts_order
  ]
  merged = _merge(*events)
  if transfer_target and 'transfer_to_agent' not in parts_order:
    merged.actions.transfer_to_agent = transfer_target
  assert _live_transfer_should_handoff(merged) is expected


# ---------------------------------------------------------------------------
# run_live() integration tests
# ---------------------------------------------------------------------------


def test_set_state_first_child_starts_once() -> None:
  events = _run_live_sync(_make_coordinator_responses('set_state_first'))
  specialist_texts = _specialist_text_events(events)
  assert SPECIALIST_SENTINEL in specialist_texts
  assert specialist_texts.count(SPECIALIST_SENTINEL) == 1


def test_transfer_first_child_starts_once() -> None:
  events = _run_live_sync(_make_coordinator_responses('transfer_first'))
  specialist_texts = _specialist_text_events(events)
  assert SPECIALIST_SENTINEL in specialist_texts
  assert specialist_texts.count(SPECIALIST_SENTINEL) == 1


def test_lone_transfer_child_starts_once() -> None:
  events = _run_live_sync(_make_lone_transfer_responses())
  specialist_texts = _specialist_text_events(events)
  assert SPECIALIST_SENTINEL in specialist_texts
  assert specialist_texts.count(SPECIALIST_SENTINEL) == 1


def test_parallel_non_transfer_no_child_starts() -> None:
  events = _run_live_sync(_make_parallel_non_transfer_responses())
  specialist_texts = _specialist_text_events(events)
  assert SPECIALIST_SENTINEL not in specialist_texts
  assert not [e for e in events if e.author == 'specialist_agent']


def test_no_duplicate_transfer_responses() -> None:
  events = _run_live_sync(_make_coordinator_responses('set_state_first'))
  transfer_responses = _transfer_responses_in_events(events)
  assert len(transfer_responses) == 1
