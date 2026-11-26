"""Local OpenAI-compatible backend — the fully-offline path (bundled mlx).

Client and server share a filesystem: images travel as plain absolute paths and the server reads them from disk, so request size never bounds visual context. Contracts with the locus-mlx server (upstream mlx-vlm behind a thin operational layer), preserved exactly:

- consecutive user text/images merge into one user message (the chat template expects a single interleaved user turn), sent as its text concatenated when it holds no image, and a tool's reply is one tool message: its text alone, or its text and images interleaved in order (the bundled server carries a tool message's images to the template, mlx/chat_turns.py);
- the conversation only ever grows: every part is appended ahead of the call that sends it and stays, so each request's token sequence extends the last one's rather than rewriting its middle — the shape the bundled server's held conversation reuses on (analysis/README.md § Throughput, caching, concurrency);
- the calls inside `held()` carry one lease id (`x-locus-lease`), minted for the block, so the bundled server holds the conversation's cache between them, and the block's exit releases it (`POST /locus/release`) however the block ends, once a request has carried it;
- thinking arrives as `reasoning` on the message (`reasoning_content` is read first for compatibility); every assistant turn replays with its thinking under both keys, and the server hands `reasoning_content` to the chat template, which renders the thinking of the turns since the conversation's last user message and, under the card's `chat_template_kwargs` preserve_thinking, every earlier turn's for Qwen and every earlier tool-call turn's for Gemma 4;
- the default timeout is None — infinite — because local generation can outrun any fixed budget;
- every request is counted before send and refused loud when the count plus max_tokens exceeds the card's context_tokens. The count is the server's own, run here by the server's own code over the request as it will be sent (mlx/count.py), so the refusal, context_remaining and pricing (budget.py) all read the number the server will report. The server enforces the same bound when MAX_KV_SIZE is set; the client refusal is the informative half, made before a doomed request waits on admission;
- the renderer draws each screenshot at the size screenshot_size gives its viewport from the card's `image_tokens` value for its kind, activity or pulled, and that file is what is sent;
- every request streams (`stream_options.include_usage`) and is reassembled here into the same persisted record a non-streamed call would leave: content and reasoning deltas concatenated, tool-call deltas merged by index, usage from the terminal usage chunk. Streaming is what makes a long generation legible while it runs — the deltas are the run's progress, and the server serves one request at a time from admission to the end of its response;
- that terminal usage chunk carries a `timings` sibling to `usage` (prompt/generation token rates and ms, the embed step's ms, cache hits, peak model memory) that the openai SDK does not model; it survives as `model_extra` and is folded into the persisted usage record — the local analogue of Gemini's usage breakdown. The response's `x-locus-request` header is folded in too (`server_request`): it is the id keying the server's per-request memory telemetry, so the persisted record names its own rows in the server's memory log.

Config is stated, never defaulted: the conversation is constructed from a model card (cards.py) and sends the model, the thinking budget, every sampling value and the card's chat template options explicitly on every request — thinking is the backend's one mode, and enable_thinking rides the wire as an explicit true rather than falling to an upstream default. The persisted payload is therefore the complete record of the generation intent — nothing the server applies is absent from it. Omitted fields would fall to upstream's own defaults — the checkpoint's generation config, then upstream's schema.

Payload persistence is inherited from the Conversation protocol layer — the record home is stated at construction (record_dir), never optional.
"""

import json
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from locus.evidence.speak import say

from .protocol import Conversation, DryRun, Response, json_schema_of, tool_parts

NATIVE_PARAMS = {"temperature", "top_p", "presence_penalty"}


def _json_schema_format(schema: Any) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "result",
            "strict": False,
            "schema": json_schema_of(schema),
        },
    }


class OpenAICompatConversation(Conversation):
    def __init__(
        self,
        system_prompt: str,
        *,
        card: dict,
        record_dir: str | Path,
        base_url: str | None = None,
        timeout: float | None = None,
        dry_run: bool = False,
    ):
        from openai import OpenAI

        super().__init__(record_dir, system_prompt)
        # The card owns the endpoint — the same base_url the bundled server binds at boot.
        # An explicit base_url is only for a caller that intentionally redirects (tests).
        if base_url is None:
            try:
                base_url = card["base_url"]
            except KeyError:
                raise ValueError(
                    f"card for {card.get('name', card.get('model'))} declares "
                    f"no base_url — the local endpoint is the card's to "
                    f"declare"
                ) from None
        self.client = OpenAI(base_url=base_url, api_key="unused", timeout=timeout)
        self.base_url = base_url
        self.model = card["model"]
        self.thinking_budget = card["thinking_budget"]
        self.max_tokens = card["max_tokens"]
        self.image_tokens_by_kind = dict(card["image_tokens"])
        self.context_tokens = card["context_tokens"]
        self.sampling = dict(card["sampling"])
        self.template_options = dict(card.get("chat_template_kwargs", {}))
        self.card_name = card.get("name", card["model"])
        self.prices = card.get("pricing")
        self.dry_run = dry_run
        self.contents: list[dict] = []
        self._last_shape: tuple = (None, None)
        self._lease: str | None = None
        self._lease_sent = False

    @contextmanager
    def held(self):
        """The calls inside carry one lease, which the block's exit releases once a request has carried it; nested, the outer lease covers them."""
        if self._lease is not None:
            yield
            return
        self._lease, self._lease_sent = uuid.uuid4().hex, False
        try:
            yield
        finally:
            lease, self._lease = self._lease, None
            if self._lease_sent:
                release_lease(self.base_url, lease)

    def _user_parts(self) -> list[dict]:
        if self.contents and self.contents[-1]["role"] == "user":
            return self.contents[-1]["content"]
        message = {"role": "user", "content": []}
        self.contents.append(message)
        return message["content"]

    def _add_user_text(self, text: str) -> None:
        self._user_parts().append({"type": "text", "text": text})

    def _add_user_image(self, image_path: str, pushed: bool) -> str:
        """The image is sent as the file: the renderer drew it at its kind's size (screenshot_size)."""
        part = self._image_part(image_path)
        self._user_parts().append(part)
        return part["image_url"]["url"]

    def _image_part(self, image_path: str) -> dict:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"image not found: {image_path}")
        return {"type": "image_url", "image_url": {"url": str(path.resolve())}}

    def screenshot_size(self, width: int, height: int, *, pushed: bool) -> tuple:
        """The pixel size of a screenshot of a viewport this size, from the card's image_tokens value for its kind: activity_screenshots when pushed, pulled_screenshots for a pull (budget.image_geometry, which pricing also uses)."""
        from ..budget import image_geometry

        kind = "activity_screenshots" if pushed else "pulled_screenshots"
        return image_geometry(
            self.model, width, height, self.image_tokens_by_kind[kind]
        )

    def image_tokens(self, image_path: str) -> int:
        """What a pull costs: the server's own count of the image file, which was drawn at its kind's size. The pushed set is priced as a window before turn 1 (budget.price_payload), not here."""
        from PIL import Image

        from ..mlx.count import image_tokens

        with Image.open(image_path) as image:
            return image_tokens(self.model, *image.size)

    def context_remaining(self, appending=()) -> int:
        """What the model's context would still hold for this conversation to grow into, were `appending` added: context_tokens minus max_tokens (generation shares the context here, so the next call's ceiling stays reserved) minus the next request — the conversation with those parts, sent the way its last call was sent — counted by the server's own code (mlx/count.py). The parts are appended as add_* appends them, so the template renders them in place, then taken back off."""
        if not appending:
            return self.context_tokens - self.max_tokens - self._prompt_tokens()
        import copy

        standing = copy.deepcopy(self.contents)
        try:
            for part in appending:
                if part[0] == "text":
                    self._add_user_text(part[1])
                elif part[0] == "image":
                    self._add_user_image(part[1], pushed=False)
                elif part[0] == "tool":
                    self._add_tool_result(part[1], tool_parts(part[2]))
                else:
                    raise ValueError(f"unknown part kind {part[0]!r}")
            return self.context_tokens - self.max_tokens - self._prompt_tokens()
        finally:
            self.contents = standing

    def _billing(self) -> dict | None:
        """The card decides: the shipped local cards declare no pricing block, so their calls are free and the spend layer never engages; a card that does declare one has every call governed at its rates — which is also how the spend machinery is proven live for zero dollars, on a priced copy of a local card against the real server."""
        if self.prices is None:
            return None
        return {"model": self.card_name, "model_id": self.model, "prices": self.prices}

    def _spend_usage(self, usage_metadata: dict) -> dict:
        """The OpenAI usage shape into the ledger's vocabulary: prompt_tokens is everything sent, completion_tokens is everything generated with thinking inside it (the template streams thought and answer as one completion, undissectable here). No cache field is read — nothing on this wire bills a cached tier."""
        return {
            "input_tokens": usage_metadata.get("prompt_tokens") or 0,
            "cached_tokens": 0,
            "output_tokens": usage_metadata.get("completion_tokens") or 0,
            "thoughts_tokens": 0,
        }

    def _add_tool_result(self, call_id: str, parts: list[tuple]) -> list[str]:
        """One tool message: a reply that is text alone rides as its string; one with images rides as its parts in order."""
        if [kind for kind, _ in parts] == ["text"]:
            content = parts[0][1]
        else:
            content = [
                {"type": "text", "text": value}
                if kind == "text"
                else self._image_part(value)
                for kind, value in parts
            ]
        self.contents.append(
            {"role": "tool", "tool_call_id": call_id, "content": content}
        )
        if isinstance(content, str):
            return []
        return [
            item["image_url"]["url"] for item in content if item["type"] == "image_url"
        ]

    def _wire_messages(self) -> list[dict]:
        """The conversation as sent. A user message with no image rides as its text parts concatenated, as a text-only tool reply does: to the model, text parts are adjacent text, and upstream's server joins a text-only part list with spaces where it renders one holding an image with nothing between its parts."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        for message in self.contents:
            content = message["content"]
            if isinstance(content, list) and all(
                part["type"] == "text" for part in content
            ):
                message = {**message, "content": "".join(p["text"] for p in content)}
            messages.append(message)
        return messages

    def _request_params(self) -> dict:
        params: dict = {
            "model": self.model,
            "messages": self._wire_messages(),
            "max_tokens": self.max_tokens,
            "extra_body": {
                "enable_thinking": True,
                "thinking_budget": self.thinking_budget,
            },
        }
        if self.template_options:
            params["extra_body"]["chat_template_kwargs"] = dict(self.template_options)
        for key, value in self.sampling.items():
            if key in NATIVE_PARAMS:
                params[key] = value
            else:
                params["extra_body"][key] = value
        return params

    def wire_request(
        self, tools: list | None = None, response_schema: Any = None
    ) -> dict:
        """The chat-completions request this conversation would send as it stands, with these tools and this schema — the body the pre-send count and pricing read."""
        return self._request(*self._declarations(tools or [], response_schema))

    def _request(self, sent_tools: list, sent_schema: dict | None) -> dict:
        params = self._request_params()
        if sent_tools:
            params["tools"] = sent_tools
        if sent_schema is not None:
            params["response_format"] = sent_schema
        return params

    def _declarations(
        self, tools: list, response_schema: Any
    ) -> tuple[list, dict | None]:
        return (
            [{"type": "function", "function": t} for t in tools],
            None if response_schema is None else _json_schema_format(response_schema),
        )

    def sent_images(self) -> list[str]:
        """The file each image part sends, in order."""
        return [
            part["image_url"]["url"]
            for message in self.contents
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image_url"
        ]

    def _prompt_tokens(self) -> int:
        """The conversation's prompt as the server counts it, by the server's own code (mlx/count.py), sent the way its last call was sent."""
        from ..mlx.count import prompt_tokens

        return prompt_tokens(self.wire_request(*self._last_shape))

    def _refuse_oversized(self) -> None:
        prompt = self._prompt_tokens()
        if prompt + self.max_tokens > self.context_tokens:
            raise ValueError(
                f"request refused before send: {prompt} prompt tokens + "
                f"max_tokens {self.max_tokens} exceeds the model context "
                f"{self.context_tokens}. Compose a smaller window, or widen "
                f"the screenshot interval."
            )

    def _get_response(
        self,
        *,
        response_schema: Any = None,
        tools: list | None = None,
    ) -> Response:
        from .protocol import ToolCall

        if not self.contents:
            raise ValueError("conversation has no user content")
        self._last_shape = (tools, response_schema)
        self._refuse_oversized()
        params = self._request(*self._declared)

        if self.dry_run:
            raise DryRun(
                f"dry run: request to {self.model} assembled and persisted, not sent"
            )

        text_parts: list[str] = []
        thought_parts: list[str] = []
        calls_by_index: dict[int, dict] = {}
        usage_metadata: dict = {}

        # The phases the wire makes visible: the response headers arrive once the server has
        # admitted the request (mlx/serve.py holds the headers until then), and the
        # first delta is the first generated token — prefill over.
        self.progress = {
            "phase": "waiting",
            "line": "waiting for the server's admission",
        }
        # with_raw_response for the headers: x-locus-request, the server's telemetry id.
        self._lease_sent = self._lease_sent or self._lease is not None
        raw = self.client.chat.completions.with_raw_response.create(
            stream=True,
            stream_options={"include_usage": True},
            extra_headers={"x-locus-lease": self._lease} if self._lease else None,
            **params,
        )
        server_request = raw.headers.get("x-locus-request")
        self.progress = {
            "phase": "prefilling",
            "server_request": server_request,
            "line": f"admitted as server request {server_request}, prefilling",
        }
        deltas = 0
        stream = raw.parse()
        with stream:
            for chunk in stream:
                error = (chunk.model_extra or {}).get("error")
                if error:
                    raise RuntimeError(f"server error mid-stream: {error}")
                if chunk.usage is not None:
                    usage_metadata = chunk.usage.model_dump(exclude_none=True)
                    timings = (chunk.model_extra or {}).get("timings")
                    if timings:
                        usage_metadata["timings"] = timings
                for choice in chunk.choices or []:
                    delta = choice.delta
                    if delta is None:
                        continue
                    deltas += 1
                    self.progress = {
                        "phase": "generating",
                        "server_request": server_request,
                        "line": f"server request {server_request} generating, {deltas} delta(s) received",
                    }
                    if delta.content:
                        text_parts.append(delta.content)
                    thought = getattr(delta, "reasoning_content", None) or getattr(
                        delta, "reasoning", None
                    )
                    if thought:
                        thought_parts.append(thought)
                    for tc in delta.tool_calls or []:
                        slot = calls_by_index.setdefault(
                            tc.index, {"id": None, "name": None, "arguments": []}
                        )
                        if tc.id:
                            slot["id"] = tc.id
                        if tc.function and tc.function.name:
                            slot["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            slot["arguments"].append(tc.function.arguments)

        if server_request:
            usage_metadata["server_request"] = server_request
        # The server's non-streamed path strips both fields after splitting the
        # think block (responses_state._split_thinking); the deltas carry the
        # raw boundary whitespace, so strip here to reassemble the same record.
        text = "".join(text_parts).strip()
        thoughts = "".join(thought_parts).strip()
        wire_calls = [
            {
                "id": slot["id"],
                "type": "function",
                "function": {
                    "name": slot["name"],
                    "arguments": "".join(slot["arguments"]),
                },
            }
            for _, slot in sorted(calls_by_index.items())
        ]

        def parsed_arguments(raw: str) -> dict | None:
            """The call's argument object, or None when the streamed text is not one — the protocol's defect marker, answered in the tool's own channel rather than crashing a run minutes in on the model's own malformed writing."""
            try:
                arguments = json.loads(raw or "{}")
            except json.JSONDecodeError:
                return None
            return arguments if isinstance(arguments, dict) else None

        tool_calls = [
            ToolCall(
                id=call["id"],
                name=call["function"]["name"],
                arguments=parsed_arguments(call["function"]["arguments"]),
                wire_arguments=call["function"]["arguments"],
            )
            for call in wire_calls
        ]

        response = Response(
            text=text,
            thoughts_text=thoughts,
            usage_metadata=usage_metadata,
            tool_calls=tool_calls,
        )

        if tool_calls or response.text:
            turn: dict = {"role": "assistant", "content": text}
            if tool_calls:
                turn["tool_calls"] = wire_calls
            if response.thoughts_text:
                turn["reasoning_content"] = response.thoughts_text
                turn["reasoning"] = response.thoughts_text
            self.contents.append(turn)
        return response

    def progress_line(self) -> str:
        """While the call waits for admission, the line also says what the server holds — its /health carries the admission state — so a wait reads as a line with a length, never as a hang."""
        line = self.progress.get("line", "")
        if self.progress.get("phase") != "waiting":
            return line
        state = self._server_admission()
        if state is None:
            return line
        line = (
            f"{line}: it is serving {state['running']} request with "
            f"{state['waiting']} waiting, one at a time in arrival order"
        )
        reserved = state.get("reserved")
        if reserved and reserved["lease"] != self._lease:
            line += (
                f", the GPU reserved {reserved['seconds_left']}s more for another "
                f"conversation's next turn"
            )
        return line

    def _server_admission(self) -> dict | None:
        return server_admission(self.base_url)

    def _config_manifest(self) -> dict:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "enable_thinking": True,
            "thinking_budget": self.thinking_budget,
            "max_tokens": self.max_tokens,
            "context_tokens": self.context_tokens,
            **self.sampling,
            **(
                {"chat_template_kwargs": self.template_options}
                if self.template_options
                else {}
            ),
        }

    @property
    def execution_mode(self) -> str:
        return "stream"


def release_lease(base_url: str, lease: str) -> None:
    """Release a held conversation's lease at the card's server. The release changes nothing the analysis wrote, and a server that missed it frees the GPU itself once the reservation lapses, so a failure is said into the run's log and the run goes on to its end."""
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    url = base_url.rstrip("/").removesuffix("/v1") + "/locus/release"
    request = Request(
        url,
        data=json.dumps({"lease": lease}).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10):
            return
    except HTTPError as error:
        failed = f"refused it: {error.code} {error.read().decode(errors='replace')}"
    except (URLError, OSError) as error:
        failed = f"did not answer it ({error})"
    say(
        f"releasing lease {lease}: the server at {base_url} {failed}. If it holds the "
        f"conversation, it keeps the GPU for the conversation's next turn until the "
        f"reservation lapses (/health's admission.reserved says how long)."
    )


def server_health(base_url: str) -> dict | None:
    """The server's /health right now — among it `loaded_model`, the repo it serves, and `admission` (`running`, `waiting`, and `reserved` while the GPU is reserved for a held conversation's next turn) — or None when nothing answers at the card's base_url: no server, or one still loading its weights."""
    from urllib.error import URLError
    from urllib.request import urlopen

    health = base_url.rstrip("/").removesuffix("/v1") + "/health"
    try:
        with urlopen(health, timeout=2) as response:
            return json.load(response)
    except (URLError, OSError, ValueError):
        return None


def server_admission(base_url: str) -> dict | None:
    """The server's admission state right now, its /health `admission` block, or None when nothing answers (server_health)."""
    health = server_health(base_url)
    return None if health is None else health.get("admission")
