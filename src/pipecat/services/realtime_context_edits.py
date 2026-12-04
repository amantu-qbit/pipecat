#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Context edits for realtime (speech-to-speech) LLM services."""

from __future__ import annotations

from typing import cast

from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    LLMMessagesAppendFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.base_object import BaseObject


class RealtimeContextEdits(BaseObject):
    """Carries changes to the conversation to a realtime provider as they are made.

    A realtime provider keeps its own copy of the conversation and can answer
    from it at any moment, while our context is a record written afterwards,
    in the order things were said; so a change to the conversation has to
    reach the provider when it is made, and can't wait until it is recorded.
    (A cascade LLM reads the context only when it runs, so the context frame
    that runs it is also the moment it learns of every change.)

    Where that matters:

    - A backend result that lands while the bot is speaking. It is recorded
      after the speech in progress, but the user may speak before that speech
      ends, and the model must already have the result.
    - A function call result. The assistant aggregator sits after the output
      transport, so it records the result only once the bot's queued speech
      has played. The provider needs it as soon as the function returns.
    - An appended message that doesn't ask the model to answer. No context
      frame is pushed for it, so a service that only read context frames
      would never receive it.

    Taking a change from its own frame has a second benefit. In a context
    frame, a turn the provider already heard looks the same as a message the
    app added. Taken from its own frame, a change needs no telling apart.

    A realtime service owns one of these and hands it the frames that change
    the conversation, as each passes: an ``LLMMessagesAppendFrame`` and an
    ``LLMContextFrame`` from its ``process_frame``, and the downstream copy of
    its own ``FunctionCallResultFrame`` and ``FunctionCallCancelFrame`` from
    its ``push_frame``. The frames travel on to the assistant aggregator,
    which records the change in the context and decides when the model
    answers.

    On a realtime service every response is requested by the assistant
    aggregator, so that results and appends arriving together get one answer
    and none is requested while the user is speaking. The assistant
    aggregator sits after the output transport, so a frame reaches it once
    the speech queued ahead of it has played. Its request is the context
    frame it pushes upstream. To have the model answer now, interrupt the bot
    first.

    What reaches the provider, and how, is the service's part: it handles the
    events below, each of which runs before the frame travels on. The service
    checks that its session can take a change before handing the frame over,
    so a change handed over counts as delivered.

    Events triggered:

      - `on_seed_session`: The first context arrived. The session starts
        from it.
      - `on_add_messages`: Messages were appended. The provider takes them
        in without answering.
      - `on_send_function_call_result`: One of the service's function calls
        produced a result, intermediate or final.
      - `on_settle_function_call`: A function call is to be settled with a
        result the service did not send as it was produced: one the context
        holds, or a cancellation.
      - `on_request_response`: The assistant aggregator asked for a response
        to what was delivered since the last one.

    Example::

        edits = RealtimeContextEdits()

        @edits.event_handler("on_add_messages")
        async def on_add_messages(edits, messages, run_llm):
            ...
    """

    def __init__(self, **kwargs):
        """Initialize the context edits.

        Args:
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(**kwargs)
        self._context: LLMContext | None = None
        self._settled_function_calls: set[str] = set()
        self._awaiting_response = False
        self._register_event_handler("on_seed_session", sync=True)
        self._register_event_handler("on_add_messages", sync=True)
        self._register_event_handler("on_send_function_call_result", sync=True)
        self._register_event_handler("on_settle_function_call", sync=True)
        self._register_event_handler("on_request_response", sync=True)

    @property
    def context(self) -> LLMContext | None:
        """The context the session runs on, known once the first context frame arrives."""
        return self._context

    @context.setter
    def context(self, context: LLMContext | None):
        self._context = context

    @property
    def settled_function_calls(self) -> set[str]:
        """The ids of the function calls the provider needs no result for."""
        return self._settled_function_calls

    @property
    def awaiting_response(self) -> bool:
        """Whether something was delivered that no response has taken in yet."""
        return self._awaiting_response

    def response_started(self):
        """Note a response, which takes in everything delivered before it."""
        self._awaiting_response = False

    def session_ended(self):
        """Forget the settled function calls: a new session knows none of their ids."""
        self._settled_function_calls = set()

    async def handle_context(self, context: LLMContext, direction: FrameDirection):
        """Seed the session from its first context, or request a response.

        A context frame travelling upstream comes from the assistant
        aggregator, which is asking the model to respond to what was delivered
        since its last response.

        Args:
            context: The context the frame carries.
            direction: The direction the frame is travelling.
        """
        seeding = self._context is None
        self._context = context
        if seeding:
            await self.settle_context_function_calls(send_new_results=False)
            await self._call_event_handler("on_seed_session")
            return
        await self.settle_context_function_calls(send_new_results=True)
        if direction == FrameDirection.UPSTREAM and self._awaiting_response:
            await self._call_event_handler("on_request_response")

    async def handle_messages_append(self, frame: LLMMessagesAppendFrame):
        """Have the provider take appended messages in, without answering them.

        An append that asks to run comes back to the service as the context
        frame the assistant aggregator pushes upstream (see
        :meth:`handle_context`).

        Args:
            frame: The append passing through the service.
        """
        await self._call_event_handler("on_add_messages", frame.messages, frame.run_llm)
        self._awaiting_response = True

    async def handle_function_call_result(self, frame: FunctionCallResultFrame):
        """Send a result of one of the service's function calls as it is produced.

        Args:
            frame: The result the service is pushing downstream.
        """
        await self._call_event_handler("on_send_function_call_result", frame)
        self._settled_function_calls.add(frame.tool_call_id)
        self._awaiting_response = True

    async def handle_function_call_cancel(self, frame: FunctionCallCancelFrame):
        """Settle a cancelled function call, so the provider isn't left waiting on it.

        Args:
            frame: The cancellation the service is pushing downstream.
        """
        await self._call_event_handler("on_settle_function_call", frame.tool_call_id, "CANCELLED")
        self._settled_function_calls.add(frame.tool_call_id)

    async def settle_context_function_calls(self, *, send_new_results: bool):
        """Settle the function calls whose results the context holds.

        Results the service produced are sent as they are produced (see
        :meth:`handle_function_call_result`), so what this finds is a result
        written into the context some other way, plus the results a context
        brings with it at the start of a session.

        Args:
            send_new_results: Whether to send the results found. False at the
                start of a session, which is seeded with them.
        """
        assert self._context is not None

        for message in self._context.get_messages():
            # LLMSpecificMessages are opaque provider-specific payloads, not
            # standard tool-result messages.
            if isinstance(message, LLMSpecificMessage):
                continue

            # Async-tool messages live alongside regular tool messages in the
            # context. Only the one carrying a final result settles a call:
            # the provider issued the call itself, and an intermediate result
            # was sent as it was produced.
            async_payload = async_tool_messages.parse_message(message)
            if async_payload is not None:
                if async_payload.kind == "final":
                    await self._settle_function_call(
                        async_payload.tool_call_id, async_payload.result, send=send_new_results
                    )
                continue

            if message.get("role") and message.get("content") != "IN_PROGRESS":
                tool_call_id = message.get("tool_call_id")
                if tool_call_id:
                    await self._settle_function_call(
                        tool_call_id,
                        cast(str | None, message.get("content")),
                        send=send_new_results,
                    )

    async def _settle_function_call(self, tool_call_id: str, result: str | None, *, send: bool):
        if tool_call_id in self._settled_function_calls:
            return
        if send:
            self._awaiting_response = True
            await self._call_event_handler("on_settle_function_call", tool_call_id, result)
        self._settled_function_calls.add(tool_call_id)
