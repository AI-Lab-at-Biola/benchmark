import asyncio
import json
import time
import unittest
from unittest.mock import Mock, patch

import anthropic
import httpx2
import openai

from benchmark import model_calls


def response_event(event_type, sequence):
    return {
        "type": event_type,
        "sequence_number": sequence,
        "response": {
            "id": "resp_test",
            "object": "response",
            "created_at": 0,
            "model": "test-model",
            "status": (
                "completed" if event_type == "response.completed" else "in_progress"
            ),
            "output": [],
            "error": None,
            "incomplete_details": None,
            "usage": None,
        },
    }


class EventStream(httpx2.AsyncByteStream):
    def __init__(self, events):
        self.events = events

    async def __aiter__(self):
        for event in self.events:
            yield f"data: {json.dumps(event)}\n\n".encode()


class OpenAIDeadlineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 0.0
        self.requests = []
        self.streams = []
        self.actions = []
        self.client = openai.AsyncOpenAI(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )
        self.addAsyncCleanup(self.client.close)
        for target, options in (
            ("benchmark.model_calls.time", {"wraps": time}),
            ("benchmark.model_calls.asyncio.sleep", {"side_effect": self.advance}),
            ("benchmark.model_calls.status", {}),
        ):
            patcher = patch(target, **options)
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            if target == "benchmark.model_calls.time":
                mocked.monotonic.side_effect = lambda: self.now
            if target.endswith("sleep"):
                self.sleep = mocked
            if target.endswith("status"):
                self.status = mocked

    def advance(self, seconds):
        self.now += seconds

    async def handle(self, request):
        self.requests.append(request)
        action = self.actions.pop(0)
        if callable(action):
            response = await action(request)
        else:
            response = httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=EventStream(action),
            )
        self.streams.append(response)
        return response

    def events(self, deadline):
        return model_calls.openai_events(
            self.client, {"model": "test-model", "input": "test"}, 0, deadline
        )

    async def cancelled_response(self, request):
        return httpx2.Response(200, json={"id": "resp_test"})

    async def timeout(self, request):
        seconds = request.extensions["timeout"]["read"]
        self.advance(seconds)
        raise httpx2.ReadTimeout("timed out", request=request)

    async def body_timeout(self, request):
        advance = self.advance

        class TimeoutStream(httpx2.AsyncByteStream):
            async def __aiter__(self):
                event = response_event("response.created", 0)
                yield f"data: {json.dumps(event)}\n\n".encode()
                advance(request.extensions["timeout"]["read"])
                raise httpx2.ReadTimeout("stream timed out", request=request)

        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=TimeoutStream(),
        )

    async def run_model(self, deadline):
        finished = Mock()
        with patch("benchmark.model_calls.threading") as threads:
            threads.Event.return_value = finished
            result = await model_calls.openai_run(
                self.client,
                {
                    "model": "test-model",
                    "effort": "high",
                    "wall_clock_min": deadline / 60,
                    "max_tool_calls": 10,
                    "max_output_tokens": 4096,
                },
                "test",
            )
        finished.set.assert_called_once_with()
        self.assertTrue(all(stream.is_closed for stream in self.streams))
        return result

    async def test_expired_deadline_does_not_create_response(self):
        for deadline in (0, -1):
            self.assertEqual([e async for e in self.events(deadline)], [])
        self.assertEqual(self.requests, [])

    async def test_backoff_reaching_or_overshooting_deadline_does_not_reconnect(self):
        for overshoot in (0, 0.1):
            with self.subTest(overshoot=overshoot):
                self.now = 0
                self.requests.clear()
                self.actions = [[response_event("response.created", 0)]]
                self.sleep.side_effect = lambda seconds: self.advance(
                    seconds + overshoot
                )
                self.assertEqual(len([e async for e in self.events(1)]), 1)
                self.assertEqual(len(self.requests), 1)
                self.assertTrue(self.streams[-1].is_closed)

    async def test_reconnect_uses_remaining_timeout_and_skips_seen_events(self):
        created = response_event("response.created", 0)
        self.actions = [[created], [created, response_event("response.completed", 1)]]
        events = [e async for e in self.events(3)]
        self.assertEqual([event.sequence_number for event in events], [0, 1])
        self.assertEqual([request.method for request in self.requests], ["POST", "GET"])
        self.assertEqual(self.requests[1].url.path, "/v1/responses/resp_test")
        for request, remaining in zip(self.requests, (3, 2)):
            self.assertTrue(
                all(
                    value == remaining
                    for value in request.extensions["timeout"].values()
                )
            )
        self.assertTrue(all(stream.is_closed for stream in self.streams))

    async def test_token_progress_survives_reconnect_and_reconciles_with_final_usage(self):
        code_delta = {
            "type": "response.code_interpreter_call_code.delta",
            "sequence_number": 1,
            "item_id": "ci_test",
            "output_index": 0,
            "delta": "print(1)",
        }
        code_done = {
            "type": "response.output_item.done",
            "sequence_number": 2,
            "output_index": 0,
            "item": {
                "id": "ci_test",
                "type": "code_interpreter_call",
                "code": "print(1)",
                "status": "completed",
                "container_id": "cntr_test",
                "outputs": [],
            },
        }
        completed = response_event("response.completed", 3)
        completed["response"]["usage"] = {
            "input_tokens": 30,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 18},
            "total_tokens": 50,
        }
        created = response_event("response.created", 0)
        self.actions = [[created, code_delta], [created, code_delta, code_done, completed]]

        result = await self.run_model(10)

        progress = {
            call.args[1]: call.args[2]
            for call in self.status.call_args_list
            if len(call.args) == 3
        }
        self.assertEqual(progress["response 1 started"]["input"], 1)
        live_usage = progress["ran code (completed): print(1)"]
        self.assertEqual(live_usage["output"], 2)
        self.assertTrue(live_usage["input_is_estimate"])
        self.assertTrue(live_usage["is_estimate"])
        self.assertEqual(
            result["usage"],
            {"input": 30, "output": 20, "cache_read": 0, "cache_write": 0, "thinking": 18},
        )
        self.assertEqual(progress["run ended · completed"], result["usage"])

    async def test_deadline_during_reconnect_timeout_cancels_and_reports_wall_clock(
        self,
    ):
        self.actions = [
            [response_event("response.created", 0)],
            self.timeout,
            self.cancelled_response,
        ]
        result = await self.run_model(3)
        self.assertEqual(
            result["stop"],
            {"reason": "cut off", "budget_exhausted": "wall_clock", "error": None},
        )
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.requests[-1].url.path, "/v1/responses/resp_test/cancel")
        self.assertEqual(self.requests[-1].extensions["timeout"]["read"], 10)
        self.sleep.assert_called_once_with(1)

    async def test_backoff_deadline_cancels_even_if_cancellation_times_out(self):
        self.actions = [[response_event("response.created", 0)], self.timeout]
        result = await self.run_model(1)
        self.assertEqual(result["stop"]["budget_exhausted"], "wall_clock")
        self.assertIsNone(result["stop"]["error"])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[-1].url.path, "/v1/responses/resp_test/cancel")

    async def test_initial_request_timeout_at_deadline_reports_wall_clock(self):
        self.actions = [self.timeout]
        result = await self.run_model(1)
        self.assertEqual(result["stop"]["budget_exhausted"], "wall_clock")
        self.assertIsNone(result["stop"]["error"])
        self.assertEqual(len(self.requests), 1)
        self.sleep.assert_not_called()

    async def test_timeout_reading_stream_body_closes_and_cancels(self):
        for reconnect in (False, True):
            with self.subTest(reconnect=reconnect):
                self.now = 0
                self.requests.clear()
                self.actions = (
                    [[response_event("response.created", 0)]] if reconnect else []
                ) + [
                    self.body_timeout,
                    self.cancelled_response,
                ]
                result = await self.run_model(3)
                self.assertEqual(result["stop"]["budget_exhausted"], "wall_clock")
                self.assertIsNone(result["stop"]["error"])
                self.assertEqual(len(self.requests), 3 if reconnect else 2)
                self.assertEqual(
                    self.requests[-1].url.path, "/v1/responses/resp_test/cancel"
                )

    async def test_timeout_before_deadline_can_reconnect(self):
        async def early_timeout(request):
            self.advance(0.25)
            raise httpx2.ReadTimeout("timed out", request=request)

        self.actions = [
            [response_event("response.created", 0)],
            early_timeout,
            [
                response_event("response.created", 0),
                response_event("response.completed", 1),
            ],
        ]
        self.assertEqual(len([e async for e in self.events(10)]), 2)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.requests[-1].extensions["timeout"]["read"], 6.75)

    async def test_retry_limit_reports_stream_lost_without_final_sleep(self):
        self.actions = [[response_event("response.created", 0)], [], []]
        with patch("benchmark.model_calls.STREAM_RESUMES", 2):
            with self.assertRaises(model_calls.StreamLost):
                [e async for e in self.events(100)]
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertEqual(self.now, 3)

    async def test_text_still_streaming_at_deadline_is_kept(self):
        item_added = {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        }
        part_added = {
            "type": "response.content_part.added",
            "sequence_number": 2,
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        }
        delta = {
            "type": "response.output_text.delta",
            "sequence_number": 3,
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": "partial answer",
            "logprobs": [],
        }
        self.actions = [
            [response_event("response.created", 0), item_added, part_added, delta],
            self.timeout,
            self.cancelled_response,
        ]
        result = await self.run_model(3)
        self.assertEqual(result["stop"]["reason"], "cut off")
        self.assertEqual(
            result["responses"][0]["blocks"],
            [{"type": "text", "text": "partial answer"}],
        )

    async def test_tool_limit_is_sent_to_api(self):
        self.actions = [
            [
                response_event("response.created", 0),
                response_event("response.completed", 1),
            ]
        ]
        await self.run_model(3)
        self.assertEqual(json.loads(self.requests[0].content)["max_tool_calls"], 10)

    async def test_completed_response_does_not_cancel(self):
        self.actions = [
            [
                response_event("response.created", 0),
                response_event("response.completed", 1),
            ]
        ]
        result = await self.run_model(3)
        self.assertEqual(result["stop"]["reason"], "completed")
        self.assertEqual(len(self.requests), 1)

    async def test_closing_events_closes_active_stream_without_reconnecting(self):
        self.actions = [[response_event("response.created", 0)]]
        events = self.events(3)
        await anext(events)
        self.assertFalse(self.streams[0].is_closed)
        await events.aclose()
        self.assertTrue(self.streams[0].is_closed)
        self.assertEqual(len(self.requests), 1)
        self.sleep.assert_not_called()


class OpenAIBlockedStreamTests(unittest.IsolatedAsyncioTestCase):
    async def run_stream(self, mode):
        requests = []
        streams = []
        closed = asyncio.Event()

        class SlowStream(httpx2.AsyncByteStream):
            async def __aiter__(self):
                events = [
                    response_event("response.created", 0),
                    {
                        "type": "response.output_item.done",
                        "sequence_number": 1,
                        "output_index": 0,
                        "item": {
                            "id": "msg_test",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "checkpoint",
                                    "annotations": [],
                                }
                            ],
                        },
                    },
                ]
                for event in events:
                    yield f"data: {json.dumps(event)}\n\n".encode()
                if mode == "backoff":
                    return
                await asyncio.sleep(0.05)
                yield f"data: {json.dumps(response_event('response.in_progress', 2))}\n\n".encode()
                if mode == "keepalives":
                    while True:
                        await asyncio.sleep(0.02)
                        yield b": ping\n\n"
                else:
                    await asyncio.sleep(2)

            async def aclose(self):
                closed.set()

        async def handle(request):
            requests.append(request)
            if request.url.path.endswith("/cancel"):
                return httpx2.Response(200, json={"id": "resp_test"})
            if mode == "headers":
                await asyncio.sleep(2)
            response = httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, stream=SlowStream()
            )
            streams.append(response)
            return response

        async with openai.AsyncOpenAI(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        ) as client:
            started = time.monotonic()
            with patch("benchmark.model_calls.threading") as threads, patch("benchmark.model_calls.status"):
                result = await asyncio.wait_for(
                    model_calls.openai_run(
                        client,
                        {
                            "model": "test-model",
                            "effort": "high",
                            "wall_clock_min": 0.3 / 60,
                            "max_tool_calls": 10,
                            "max_output_tokens": 4096,
                        },
                        "test",
                    ),
                    timeout=1.5,
                )
                threads.Event.return_value.set.assert_called_once_with()
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.9)
        self.assertEqual(
            result["stop"],
            {
                "reason": "cut off",
                "budget_exhausted": "wall_clock",
                "error": None,
            },
        )
        self.assertTrue(all(stream.is_closed for stream in streams))
        if mode == "headers":
            self.assertEqual(len(requests), 1)
        else:
            self.assertTrue(closed.is_set())
            self.assertEqual(len(requests), 2)
            self.assertTrue(requests[-1].url.path.endswith("/resp_test/cancel"))
            self.assertEqual(
                result["responses"][0]["blocks"],
                [
                    {"type": "text", "text": "checkpoint"},
                ],
            )

    async def test_silence_after_progress_cannot_extend_deadline(self):
        await self.run_stream("silent")

    async def test_transport_keepalives_cannot_extend_deadline(self):
        await self.run_stream("keepalives")

    async def test_waiting_for_headers_cannot_extend_deadline(self):
        await self.run_stream("headers")

    async def test_deadline_interrupts_reconnect_backoff(self):
        await self.run_stream("backoff")


class OpenAISyncEntryTests(unittest.TestCase):
    def test_entry_point_closes_client_after_completed_response(self):
        async def handle(request):
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=EventStream(
                    [
                        response_event("response.created", 0),
                        response_event("response.completed", 1),
                    ]
                ),
            )

        client = openai.AsyncOpenAI(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        )
        with (
            patch("benchmark.model_calls.openai.AsyncOpenAI", return_value=client),
            patch("benchmark.model_calls.status"),
        ):
            result = model_calls.run_openai(
                {
                    "model": "test-model",
                    "effort": "high",
                    "wall_clock_min": 1,
                    "max_tool_calls": 10,
                    "max_output_tokens": 4096,
                },
                "test",
            )
        self.assertEqual(result["stop"]["reason"], "completed")
        self.assertTrue(client.is_closed())


def claude_events(blocks, *, finished=True):
    """Stream events for one Claude message; `finished=False` stops inside the last block."""
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "test-model",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        }
    ]
    for index, block in enumerate(blocks):
        is_text = block["type"] == "text"
        start = {**block, "text": ""} if is_text else block
        events.append(
            {"type": "content_block_start", "index": index, "content_block": start}
        )
        if is_text:
            delta = {"type": "text_delta", "text": block["text"]}
            events.append(
                {"type": "content_block_delta", "index": index, "delta": delta}
            )
        events.append({"type": "content_block_stop", "index": index})
    if not finished:
        return events[:-1]
    return events + [
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]


def claude_tool_call(number):
    return [
        {
            "type": "server_tool_use",
            "id": f"srvtoolu_{number}",
            "name": "bash_code_execution",
            "input": {"command": f"echo {number}"},
        },
        {
            "type": "bash_code_execution_tool_result",
            "tool_use_id": f"srvtoolu_{number}",
            "content": {
                "type": "bash_code_execution_result",
                "stdout": str(number),
                "stderr": "",
                "return_code": 0,
                "content": [],
            },
        },
    ]


class ClaudeStreamTests(unittest.IsolatedAsyncioTestCase):
    async def run_model(self, events, *, max_tool_calls=2, hang=False):
        requests = []

        class Stream(httpx2.AsyncByteStream):
            async def __aiter__(self):
                for event in events:
                    yield (
                        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
                    )
                if hang:
                    await asyncio.sleep(30)

        async def handle(request):
            requests.append(request)
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, stream=Stream()
            )

        async with anthropic.AsyncAnthropic(
            api_key="test-key",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        ) as client:
            with patch("benchmark.model_calls.threading"), patch("benchmark.model_calls.status"):
                result = await model_calls.claude_run(
                    client,
                    {
                        "model": "test-model",
                        "effort": "high",
                        "wall_clock_min": (2 if hang else 60) / 60,
                        "max_tool_calls": max_tool_calls,
                        "max_output_tokens": 4096,
                    },
                    "test",
                )
        self.assertEqual(len(requests), 1)
        return result

    async def test_call_past_limit_cuts_off_run(self):
        blocks = [
            {"type": "text", "text": "candidate"},
            *(block for n in (1, 2, 3) for block in claude_tool_call(n)),
        ]
        result = await self.run_model(claude_events(blocks))
        self.assertEqual(
            result["stop"],
            {"reason": "cut off", "budget_exhausted": "tool_calls", "error": None},
        )
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(
            [block["type"] for block in result["responses"][0]["blocks"]],
            ["text", "tool_call", "tool_output", "tool_call", "tool_output"],
        )

    async def test_final_answer_after_last_allowed_call_completes(self):
        blocks = [
            *claude_tool_call(1),
            *claude_tool_call(2),
            {"type": "text", "text": "final answer"},
        ]
        result = await self.run_model(claude_events(blocks))
        self.assertEqual(
            result["stop"],
            {"reason": "end_turn", "budget_exhausted": None, "error": None},
        )
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(
            result["responses"][0]["blocks"][-1],
            {"type": "text", "text": "final answer"},
        )

    async def test_text_still_streaming_at_deadline_is_kept(self):
        blocks = [
            {"type": "text", "text": "finished"},
            {"type": "text", "text": "partial answer"},
        ]
        result = await self.run_model(claude_events(blocks, finished=False), hang=True)
        self.assertEqual(result["stop"]["budget_exhausted"], "wall_clock")
        self.assertEqual(result["responses"][0]["blocks"], blocks)


if __name__ == "__main__":
    unittest.main()
