import json
import unittest
from dataclasses import replace

from dev.tests.server_fixtures import (
    FOREVER,
    FakeRuntime,
    FakeTokenizer,
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
    function_tool,
    openai_client,
    responses_body,
)
from server.chat_format import QWEN


class LongPromptTokenizer(FakeTokenizer):
    """A 200-token prompt, longer than a page, that ends with a two-token
    generation prompt, so a requested replay tail leaves a whole page."""

    GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n"

    def apply_chat_template(self, messages, **kwargs):
        rendered = "x" * 100
        if kwargs.get("add_generation_prompt"):
            rendered += self.GENERATION_PROMPT
        return (
            rendered if kwargs.get("tokenize") is False else self(rendered)["input_ids"]
        )

    def __call__(self, text, **kwargs):
        if text == self.GENERATION_PROMPT:
            return {"input_ids": [1001, 1002]}
        return {"input_ids": [1000] * 198 + [1001, 1002]}


class HeadTokenizer(FakeTokenizer):
    """A character-token tokenizer whose template writes a system turn, a
    tools turn and the conversation, so a prompt has a head for the opening's
    status to render and tokenize."""

    def _content(self, message):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return ""

    def apply_chat_template(self, messages, **kwargs):
        rendered = ""
        if kwargs.get("tools"):
            rendered += "<|im_start|>system\ntools\n<|im_end|>\n"
        for index, message in enumerate(messages):
            if index == 0 and message.get("role") == "system":
                rendered += (
                    "<|im_start|>system\n" + self._content(message) + "<|im_end|>\n"
                )
            else:
                rendered += (
                    f"<|im_start|>{message['role']}\n"
                    + self._content(message)
                    + "<|im_end|>\n"
                )
        if kwargs.get("add_generation_prompt"):
            rendered += "<|im_start|>assistant\n"
        return rendered

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) + 1000 for char in text]}


class ChatCompletionTests(HarnessTestCase):
    def test_usage_says_what_the_request_reused(self):
        # A state from the SSD cache, the prompt's KV matched past it: a state was lost.
        from server import protocol as wire

        runtime = FakeRuntime(
            Plan([[1], [2]], matched_tokens=1, start=(2, wire.StateSource.DISK, True))
        )
        harness = self.harness(runtime)
        payload = harness.chat(seed=7)
        self.assertEqual(
            payload["usage"]["prompt_tokens_details"],
            {
                "cached_tokens": 1,
                "pinned_tokens": 0,
                "prefix_tokens": 2,
                "state_source": "disk",
                "lost_state": True,
                # Matched KV past the state it resumed from.
                "reuse_end": "kv_without_state",
                "reuse_end_tokens": 1,
            },
        )

    def test_usage_reports_the_opening_tokens_a_pin_served(self):
        runtime = FakeRuntime(Plan([[1]], matched_tokens=1, pinned_tokens=1))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body()
        )
        self.assertEqual(status, 200)
        details = json.loads(payload)["usage"]["prompt_tokens_details"]
        self.assertEqual(details["pinned_tokens"], 1)
        self.assertEqual(details["cached_tokens"], 1)

    def test_nonstream_reasoning_usage_metrics_and_seed(self):
        runtime = FakeRuntime(Plan([[1], [26], [27]]))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(seed=7)
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        message = response["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "because ")
        self.assertEqual(message["content"], "answer\n")
        self.assertEqual(
            response["usage"],
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "prompt_tokens_details": {
                    "cached_tokens": 1,
                    "pinned_tokens": 0,
                    "prefix_tokens": 1,
                    "state_source": "memory",
                    "lost_state": False,
                    "reuse_end": "prefix_end",
                    "reuse_end_tokens": 1,
                },
                "completion_tokens_details": {"reasoning_tokens": 1},
            },
        )
        self.assertEqual(response["metrics"]["prefill"], {"tokens": 1})
        self.assertEqual(response["metrics"]["decode"], {"tokens": 2})
        self.assertEqual(
            response["metrics"]["request_latency"],
            {
                "start_to_first_token_ms": 1.0,
                "first_token_to_done_ms": 2.0,
                "wall_ms": 3.0,
                "ttft_ms": 1.0,
                "queue_to_start_ms": 0.0,
                "stream_tokens_per_second": 1000.0,
            },
        )
        self.assertNotIn("tokens_per_second", response["metrics"])
        self.assertNotIn("speculative", response["metrics"])
        self.assertNotIn("batch", response["metrics"])
        self.assertEqual(
            response["metrics"]["cache"],
            {
                "status": "hit",
                "matched_tokens": 1,
                "lane": 0,
                "deduplicated_tokens": 0,
            },
        )
        self.assertNotIn("queue_ms", response["metrics"])
        self.assertEqual(runtime.requests[0].frame.seed, 7)

    def test_every_generation_api_sends_the_cache_salt(self):
        # Responses and Messages go through chat bodies, with the salt too.
        requests = (
            ("/v1/chat/completions", chat_body(cache_salt="tenant-a")),
            (
                "/v1/completions",
                {"model": "test-model", "prompt": "hi", "max_tokens": 1}
                | {"cache_salt": "tenant-a"},
            ),
            ("/v1/responses", responses_body(cache_salt="tenant-a")),
            (
                "/v1/messages",
                {
                    "model": "test-model",
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "hi"}],
                    "cache_salt": "tenant-a",
                },
            ),
            ("/v1/chat/completions", chat_body()),
        )
        runtime = FakeRuntime(
            *(Plan([[1]], reason="length") for _ in range(len(requests)))
        )
        harness = self.harness(runtime)
        for path, body in requests:
            harness.post(path, body)
        *salted, unsalted = (request.frame.cache_salt for request in runtime.requests)
        # Persisted caches keep salted prompts under this value.
        self.assertEqual(salted, [0xC9D55DE1D7B39AF63B3B58B43F8BDEBE] * 4)
        self.assertEqual(unsalted, 0)
        harness.post("/v1/chat/completions", chat_body(cache_salt=""), status=400)

    def test_streaming_sse_and_usage(self):
        harness = self.harness(FakeRuntime(Plan([[1], [26], [27]], reason="length")))
        status, content_type, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(stream=True, stream_options={"include_usage": True}),
        )
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        events = [
            line[6:]
            for line in payload.decode().splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        self.assertEqual(deltas[0], {"role": "assistant", "content": ""})
        self.assertIn({"reasoning_content": "because "}, deltas)
        self.assertIn({"content": "answer\n"}, deltas)
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 3)
        self.assertAlmostEqual(
            chunks[-1]["metrics"]["request_latency"]["stream_tokens_per_second"],
            1000.0,
        )

    def test_stop_sequence_stops_native_without_emitting_the_marker(self):
        runtime = FakeRuntime(Plan([[14], [15], [4]], reason="length", delay=0.01))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(stop="second", reasoning_effort="none"),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(response["choices"][0]["message"]["content"], "first ")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(response["usage"]["completion_tokens"], 2)
        self.assertEqual((runtime.stop_count, runtime.cancel_count), (1, 0))

    def test_replay_tail_is_validated_by_chat_and_refused_by_completions(self):
        # The row validates malformed and page-zero values and refuses a raw
        # completion; the route test proves the field reaches the engine.
        short = self.harness(FakeRuntime(Plan([[1]])))
        status, _, payload = short.request(
            "POST", "/v1/chat/completions", chat_body(replay_tail_tokens="ten")
        )
        self.assertEqual(status, 400)
        self.assertIn(b"replay_tail_tokens", payload)
        status, _, payload = short.request(
            "POST", "/v1/chat/completions", chat_body(replay_tail_tokens=10)
        )
        self.assertEqual(status, 400)
        self.assertIn(b"replay_tail_tokens", payload)

        # A raw text completion has no generation prompt and refuses it.
        runtime = FakeRuntime(Plan([[1]]))
        long = self.harness(runtime, max_context=4096)
        status, _, payload = long.request(
            "POST",
            "/v1/completions",
            {
                "model": "test-model",
                "prompt": "hi",
                "max_tokens": 1,
                "replay_tail_tokens": 10,
            },
        )
        self.assertEqual(status, 400)
        self.assertIn(b"replay_tail_tokens", payload)

    def test_replay_tail_must_leave_a_page_and_start_at_the_generation_prompt(self):
        # A 200-token prompt ends with a two-token generation prompt; a tail
        # below it, past the last full page or at the prompt's end is refused.
        for tail in (1, 169, 200):
            with self.subTest(tail=tail):
                runtime = FakeRuntime(Plan([[1]]))
                harness = self.harness(
                    runtime, tokenizer=LongPromptTokenizer(), max_context=4096
                )
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    chat_body(replay_tail_tokens=tail),
                )
                self.assertEqual(status, 400, payload)
                self.assertIn(b"replay_tail_tokens", payload)
                self.assertEqual(runtime.requests, [])
        # Zero, the generation-prompt boundary and the largest valid tail leave
        # a whole page and are accepted.
        for tail in (0, 2, 168):
            with self.subTest(tail=tail):
                runtime = FakeRuntime(Plan([[1]]))
                harness = self.harness(
                    runtime, tokenizer=LongPromptTokenizer(), max_context=4096
                )
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    chat_body(replay_tail_tokens=tail),
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(
                    [request.frame.replay_tail_tokens for request in runtime.requests],
                    [tail],
                )

    def test_every_chat_shaped_api_forwards_the_replay_tail(self):
        """Chat, Responses and Messages all convert to the Chat body that
        carries request_fields.CHAT_DIALECT_FIELDS; a field only Chat
        forwards would be dropped by the other two without a 400."""
        bodies = (
            ("/v1/chat/completions", chat_body(replay_tail_tokens=10)),
            ("/v1/responses", responses_body(replay_tail_tokens=10)),
            ("/v1/messages", anthropic_body(replay_tail_tokens=10)),
        )
        runtime = FakeRuntime(*(Plan([[1]]) for _ in bodies))
        harness = self.harness(
            runtime, tokenizer=LongPromptTokenizer(), max_context=4096
        )
        for path, body in bodies:
            status, _, payload = harness.request("POST", path, body)
            self.assertEqual(status, 200, (path, payload))
        self.assertEqual(
            [request.frame.replay_tail_tokens for request in runtime.requests],
            [10, 10, 10],
        )

        # A malformed value names the field on every chat-shaped route.
        runtime = FakeRuntime(*(Plan([[1]]) for _ in bodies))
        harness = self.harness(
            runtime, tokenizer=LongPromptTokenizer(), max_context=4096
        )
        for path, body in bodies:
            status, _, payload = harness.request(
                "POST", path, {**body, "replay_tail_tokens": "ten"}
            )
            self.assertEqual(status, 400, (path, payload))
            self.assertIn(b"replay_tail_tokens", payload)
        self.assertEqual(runtime.requests, [])

    def test_pin_and_read_only_fields_reach_every_generation_frame(self):
        """Both flags are request fields of every generation API, as priority
        is: each route carries them into the engine's request frame, and a
        non-boolean is a 400 on each."""
        from server import protocol as wire

        bodies = (
            ("/v1/chat/completions", chat_body(pin_prefix=True)),
            ("/v1/responses", responses_body(pin_prefix=True)),
            ("/v1/messages", anthropic_body(pin_prefix=True)),
            ("/v1/completions", {"prompt": "hi", "max_tokens": 1, "pin_prefix": True}),
        )
        runtime = FakeRuntime(*(Plan([[1]]) for _ in bodies))
        harness = self.harness(runtime)
        for path, body in bodies:
            status, _, payload = harness.request("POST", path, body)
            self.assertEqual(status, 200, (path, payload))
        self.assertEqual(
            [
                request.frame.flags & wire.RequestFlag.PIN_PREFIX
                for request in runtime.requests
            ],
            [wire.RequestFlag.PIN_PREFIX] * len(bodies),
        )

        bodies = (
            ("/v1/chat/completions", chat_body(cache_read_only=True)),
            ("/v1/responses", responses_body(cache_read_only=True)),
            ("/v1/messages", anthropic_body(cache_read_only=True)),
            (
                "/v1/completions",
                {"prompt": "hi", "max_tokens": 1, "cache_read_only": True},
            ),
        )
        runtime = FakeRuntime(*(Plan([[1]]) for _ in bodies))
        harness = self.harness(runtime)
        for path, body in bodies:
            status, _, payload = harness.request("POST", path, body)
            self.assertEqual(status, 200, (path, payload))
        self.assertEqual(
            [
                request.frame.flags & wire.RequestFlag.CACHE_READ_ONLY
                for request in runtime.requests
            ],
            [wire.RequestFlag.CACHE_READ_ONLY] * len(bodies),
        )

        runtime = FakeRuntime(*(Plan([[1]]) for _ in bodies))
        harness = self.harness(runtime)
        for path, body in bodies:
            for field in ("pin_prefix", "cache_read_only"):
                status, _, payload = harness.request(
                    "POST", path, {**body, field: "yes"}
                )
                self.assertEqual(status, 400, (path, field, payload))
                self.assertIn(field.encode(), payload)
        self.assertEqual(runtime.requests, [])

    def test_opening_status_answers_from_the_engine_pin_set(self):
        """POST /v1/opening/status renders the opening's head as a chat
        request does, asks the engine whether a pin for it is held, and
        answers present or absent. No model run or prefill is submitted."""
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=HeadTokenizer(), max_context=4096)
        opening = {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "f", "parameters": {"type": "object"}},
                }
            ],
        }
        status, _, payload = harness.request("POST", "/v1/opening/status", opening)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), {"present": False})
        ((head, salt, opening_lo, opening_hi),) = runtime.opening_calls
        job = harness.app.prepare(opening, deadline=FOREVER)
        self.assertGreater(job.head_tokens, 0)
        # The engine rounds the exact head once; the server sends it unrounded.
        self.assertEqual(head, tuple(job.prompt_tokens[: job.head_tokens]))
        self.assertEqual(
            (salt, opening_lo, opening_hi), (0, job.opening_lo, job.opening_hi)
        )
        # The engine holds the pin now.
        runtime.opening_present = True
        status, _, payload = harness.request("POST", "/v1/opening/status", opening)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), {"present": True})
        self.assertEqual(len(runtime.opening_calls), 2)
        # A changed thinking setting is a different opening.
        other = {**opening, "enable_thinking": False}
        status, _, payload = harness.request("POST", "/v1/opening/status", other)
        self.assertEqual(status, 200)
        self.assertNotEqual(runtime.opening_calls[-1][2:], runtime.opening_calls[0][2:])
        # An opening with no head has no pin to hold, and asks the engine
        # nothing.
        calls = len(runtime.opening_calls)
        status, _, payload = harness.request(
            "POST",
            "/v1/opening/status",
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), {"present": False})
        self.assertEqual(len(runtime.opening_calls), calls)
        # A malformed body is a 400, before any engine question.
        for body in (
            {"model": "test-model"},
            {"model": "test-model", "messages": "hello"},
            {**opening, "enable_thinking": "yes"},
        ):
            status, _, payload = harness.request("POST", "/v1/opening/status", body)
            self.assertEqual(status, 400, body)
            self.assertIn(b"error", payload)
        self.assertEqual(len(runtime.opening_calls), calls)
        self.assertEqual(runtime.requests, [])

    def test_usage_counts_only_tokens_before_the_thinking_delimiter(self):
        # The fake vocabulary's </think> is token 26.
        harness = self.harness(
            FakeRuntime(Plan([[1], [26], [27]])),
            chat_format=replace(QWEN, think_end_id=26),
        )
        with openai_client(harness) as client:
            response = client.chat.completions.create(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                temperature=0,
            )
        self.assertEqual(response.choices[0].message.content, "answer\n")
        self.assertEqual(
            response.usage.completion_tokens_details.reasoning_tokens,
            1,
        )
        self.assertEqual(response.usage.prompt_tokens_details.cached_tokens, 1)

    def test_usage_counts_reasoning_tokens_before_a_call_from_the_reasoning(self):
        # Token 26 is </think>, and token 5 a call and the line break after it.
        harness = self.harness(
            FakeRuntime(Plan([[1], [5], [26], [27]])),
            chat_format=replace(QWEN, think_end_id=26, call_open_id=5),
        )
        with openai_client(harness) as client:
            response = client.chat.completions.create(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                tools=[function_tool("weather")],
                temperature=0,
            )
        message = response.choices[0].message
        self.assertEqual(message.reasoning_content, "because ")
        self.assertEqual(
            [
                (call.function.name, call.function.arguments)
                for call in message.tool_calls
            ],
            [("weather", '{"city":"Paris"}')],
        )
        self.assertEqual(message.content, "answer\n")
        self.assertEqual(response.usage.completion_tokens_details.reasoning_tokens, 1)

    def test_stream_options_null_uses_defaults(self):
        harness = self.harness(FakeRuntime(Plan([[3]])))
        status, content_type, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                stream=True,
                stream_options=None,
                reasoning_effort="none",
            ),
        )
        self.assertEqual((status, content_type), (200, "text/event-stream"))
        events = [
            line[6:]
            for line in payload.decode().splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual(
            chunks[0]["choices"][0]["delta"],
            {"role": "assistant", "content": ""},
        )
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_validation(self):
        harness = self.harness(FakeRuntime())
        invalid = [
            chat_body(stop=""),
            chat_body(stop=3),
            chat_body(stop=["x"] * 5),
            chat_body(stop=["x", ""]),
            chat_body(reasoning_effort="bad"),
            chat_body(seed=2**64),
            chat_body(n=True),
            chat_body(n=1.0),
            chat_body(logprobs=0),
            chat_body(temperature=float("nan")),
            chat_body(stream="true"),
            chat_body(messages=[{"role": "system", "content": "instructions"}]),
            chat_body(messages=[{"role": "assistant", "content": "answer"}]),
            chat_body(messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
            chat_body(
                messages=[{"role": "user", "content": [{"type": "text", "text": 3}]}]
            ),
            chat_body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": None, "tool_calls": 3},
                ]
            ),
            chat_body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "tool", "content": "result", "tool_call_id": {}},
                ]
            ),
            chat_body(tools=[{"type": "function", "function": "bad"}]),
            chat_body(tools=[function_tool("")]),
            chat_body(
                tools=[
                    function_tool("same"),
                    function_tool("same"),
                ]
            ),
            chat_body(tools=[function_tool("f", parameters=[])]),
            chat_body(parallel_tool_calls=1),
            chat_body(
                tools=[function_tool("weather")],
                tool_choice=function_tool([]),
            ),
            chat_body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "tool_calls": [{"function": "bad"}]},
                ]
            ),
        ]
        for body in invalid:
            harness.post("/v1/chat/completions", body, status=400)
        for stop in (None, [], "x", ["x", "y"]):
            body = chat_body()
            if stop is not None:
                body["stop"] = stop
            harness.post("/v1/chat/completions", body)


if __name__ == "__main__":
    unittest.main()
