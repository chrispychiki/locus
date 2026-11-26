"""Thin locus layer over the upstream mlx-vlm server.

Upstream (mlx_vlm.server) owns generation: continuous batching, structured output, thinking budget, APC prefix caching, speculative decode.
This module boots it behind the operational guarantees a resident model demands — memory limits from the sysctl (main), one model and the routes its clients use and nothing else (ServedOnlyMiddleware), admission (AdmissionMiddleware: one request resident at a time, first come first served but for a held conversation's reserved next turn; the line waits and nothing is refused; the slot frees only once upstream's GPU loop has dropped the request, install_gpu_tracking), a leased conversation's cache held between its turns (held_turns.py), the liveness guard (serve_guarded), a startup that ends only once the model has loaded (LoadedAtStartupMiddleware), memory telemetry (TelemetryMiddleware), the rendered-prompt record (install_prompt_recording), a lock over upstream's caller-thread preprocessing (install_preprocess_serializer), the embed step timed, its pixel arrays released and upstream's whole-set feature cache kept out of it (install_embed_step), the presence penalty over the generated tokens (presence_penalty.py), every turn of a conversation reaching the chat template as it was sent, never compacted (chat_turns.py), a near-miss tool call read and an unreadable one left as the turn's text (tool_calls.py), and the served family's own patches (Qwen's per-image vision encode and fused attention; Gemma 4's in gemma4.py and shared_kv_attention.py). Every upstream-keyed patch verifies the source it stands in for at boot and refuses to serve on drift (patching.py).
README.md says what each is for.

Known upstream gaps, version-keyed — re-validate on every mlx-vlm upgrade:
- min_p is accepted per-request but never reaches the batched sampler; the cards therefore do not claim it.
- the presence penalty is taken off every token among the last presence_context_size of the whole sequence, the prompt included, while the cards' value is set for a penalty over the generated tokens alone.
  Patched here: presence_penalty.install_presence_penalty penalizes every generated token and none of the prompt.
- the chat template reads a tool message's images and the request's template options, but upstream drops the first before the template and gives a request no way to pass the second (chat_template_kwargs).
  Patched here: chat_turns.install_chat_turns carries both to the template.
- a request's images encode in one batch, so the vision-encode transient scales with the request's total pixels and no token-denominated guard bounds it — a large enough image batch aborts the server even when it fits the token context (MAX_KV_SIZE counts expanded vision tokens, so its guard doesn't close this). And the vision feature cache keys a request's whole image set, so a conversation's next turn, which sends the same images and a few more, encodes all of them again.
  Patched here: image_features.install_image_features encodes each of Qwen's images alone and keeps what it encodes, up to one context of image tokens, so an image the server has already encoded is not encoded again, the same output to float rounding on the pinned upstream; install_embed_step keeps upstream's cache out of the step.
- every request's cache is built from nothing, so a conversation's later turn prefills the whole conversation again; upstream's prefix cache keeps whole-prompt copies for a cache of sliding-window or recurrent layers, and restores a prefix only when what follows it is text, which a pull turn's is not.
  Patched here: held_turns.install_held_turns holds one leased conversation's cache between its turns, so a later turn prefills what it adds, and admission reserves the GPU for that conversation's next turn for as long as its prefills took, never longer than a prefill may run.
- on GPUs without neural accelerators, mlx reads a multi-token chunk of a head-dim-256 model by materializing its whole score table, so prefill memory grows with the prompt (16 GiB per 2,048-token chunk at 256k keys).
  Patched here: fused_attention.install_fused_attention has Qwen's attention ask mlx for its fused kernel, which never holds the table.
- the GPU loop keeps a request's pixel arrays referenced after encoding them, through the request's prefill and decode and until the next request arrives (over 1 GiB for 47k image tokens), and its prefill time starts after the step that builds the prompt's embeddings and encodes its images, whose time it reports nowhere.
  Patched here: install_embed_step times that step for the request's serve-log line and a streamed response's timings, with how many of its images it encoded, and drops the pixel arrays from the request's inputs once they are encoded.
- a caller that disconnects ends its HTTP response at once, while the GPU loop drops the request only at its next step, or never hears the cancel and runs it to its last token.
  Patched here: install_gpu_tracking counts the requests the loop holds, and admission frees its slot only once that count is zero.
- the chat-completions handler compacts a conversation unless the request sends `context_management: []`: it re-renders and preprocesses the request to count it, clamps max_tokens to the context left, and past the context limit replaces the conversation's head with a model-written summary where it would otherwise refuse the request.
  Patched here: chat_turns.install_chat_turns has the handler never compact, and refuses a request that asks it to.
- Gemma 4: an image prompt prefills unchunked, with prompt × prompt masks and the image overlay on every layer and past the sliding window; a prompt's last chunk is whatever is left, and a full-attention layer (head size 512) materializes the whole score table of a chunk under 1,024 tokens (on GPUs with neural accelerators, under 2,017 at 16 query heads, more at fewer), 8 GiB at 16 query heads and a full context; a request's images encode as one graph, all of them again on a conversation's next turn; every image is resized to fill the processor config's 280-token budget; the checkpoint's chat template is stale, and Google's canonical one renders a tool reply's text and then all of its images; and the reasoning split tries the single-token thinking markers the thinking budget needs ahead of its own pair for the whole channel header, so every returned thought begins with the header's `thought`.
  Patched here: gemma4.py, whose docstring says what each patch does.
- Gemma 4's full-attention layers (head size 512, and in every size but E4B eight query heads to a KV head) decode through mlx's two-pass single-query kernel, where each query head's thread group loads its KV head's keys and values from device memory itself, eight loads of the same bytes, which grow with the keys, so the longer the context, the more of each decode step they take.
  Patched here: shared_kv_attention.install_shared_kv_attention reads those steps through mlx's own computation with each KV head's rows loaded once, the same output bit for bit, checked against mlx's call at boot; where the check finds a difference the server serves through mlx's kernel and its boot log says so.
- a request can opt into a resumable stream (`resumable`, `continuation`, `continue_final_message`), whose generation answers a session object instead of the request's own queue and can stay suspended in the GPU loop, its cache resident, after the response ends; and into messages the handler adds around the conversation (`transient_context`, `tool_result_context`), which the count (count.py) does not render; and into running the model across distributed workers (`distributed`), which upstream answers with a 503 only once the request has waited its turn.
  Refused here: ServedOnlyMiddleware answers a request that sets any of the six with a 400.
- a turn carrying a tool-call region whose calls the parser cannot read fails the whole response.
  Patched here: tool_calls.install_tool_calls reads a call one known repair away from readable, and leaves any other unreadable call's turn as its text.
- the startup loads the model in a task it does not wait for, so the port answers before the model is loaded, and a load that fails is logged while the server stays up serving nothing.
  Patched here: LoadedAtStartupMiddleware ends the startup only once the load has, and fails it, ending the process, when the load fails.
- with a draft model loaded (speculative decoding), a request's logits processors reach only its first generated token, so the presence penalty is dropped without an error, and structured output is refused. The server configures no draft model.

Usage: locus-mlx-serve <card name>   (an openai-compatible card in config/cards/)
"""

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import urlparse

from locus.evidence.refusal import Refused

from . import require_extra
from .held_turns import LEASE_HEADER, RELEASE_ROUTE
from .paths import PIDFILE

# The bundled server's own settings, the same for every model it serves.
SERVER_ENV = {
    # Thinking is the chat template's default, since analysis always thinks (each card's sampling is
    # its vendor's thinking-mode recommendation); a request can turn it off.
    "MLX_VLM_ENABLE_THINKING": "1",
    # Upstream abandons a generation after 600 s without a token, and a long prefill can take longer.
    # The longest a prefill may run is also the longest a held conversation's reservation lasts
    # (held_turns.Held.seconds).
    "MLX_VLM_TOKEN_QUEUE_TIMEOUT": "3600",
    # Upstream's prompt cache stays off; analysis/README.md § Throughput, caching, concurrency says why.
    "APC_ENABLED": "0",
    # Upstream's default prefill chunk, stated so it holds; a Gemma 4 boot raises it where the
    # model's query heads need a longer chunk to keep its scores out of memory (gemma4.prefill_step).
    "PREFILL_STEP_SIZE": "2048",
}


# The card owns which repo the server loads (`model`), the context it holds (`context_tokens` → MAX_KV_SIZE), the endpoint analysis dials (`base_url` → bind host/port), and the model's thinking markers when they aren't upstream's (`thinking_markers`); the server derives them all at boot, reading the card only through cards.load_card as analysis does, so what it serves, guards, and where it listens cannot drift from what analysis requests and prices.
def serving_env(name: str) -> dict[str, str]:
    """The environment the bundled server serves the card `name` under, over what it inherits: the server's own settings (SERVER_ENV), the card's context as MAX_KV_SIZE, and the card's thinking markers when it declares them. The boot applies it to the server; the count (count.py) runs upstream under it, so both read the same settings."""
    from locus.analysis.model.cards import load_card

    card = load_card(name)
    env = {**SERVER_ENV, "MAX_KV_SIZE": str(card["context_tokens"])}
    if "thinking_markers" in card:
        start, end = card["thinking_markers"]
        env["MLX_VLM_THINKING_START_TOKEN"] = start
        env["MLX_VLM_THINKING_END_TOKEN"] = end
    return env


def undeclared_count_env(slug: str) -> list[str]:
    """The count-affecting variables (count.COUNT_ENV) this process inherits that the card `slug`'s serving env does not set. The count prices with the serving env's values alone, so a value only the server's shell held would make every price silently wrong."""
    from .count import COUNT_ENV

    declared = serving_env(slug)
    return sorted(key for key in COUNT_ENV if key in os.environ and key not in declared)


def bind_from_card(card: dict) -> tuple[str, int]:
    """Host and port the server binds, derived from the card's base_url — the same endpoint analysis dials."""
    url = card.get("base_url")
    if not isinstance(url, str) or not url:
        raise ValueError(
            "card declares no base_url — the endpoint analysis dials "
            "(and this server binds) is the card's; declare it in the card's "
            "file in config/cards/ under the deployment root"
        )
    parsed = urlparse(url)
    if not parsed.hostname or parsed.port is None:
        raise ValueError(
            f"card base_url {url!r} must be an absolute URL with an explicit "
            f"host and port so analysis and the server agree on one endpoint"
        )
    return parsed.hostname, parsed.port


def bind_for(name: str) -> tuple[str, int]:
    """Bind host/port for a card, read from it."""
    from locus.analysis.model.cards import load_card

    return bind_from_card(load_card(name))


def sole_bind() -> tuple[str, int]:
    """The unique host:port among the openai-compatible cards.

    Probe tools and readiness checks use this when no card is in hand: one resident model means one bind, and the card is still the owner of the number.
    """
    from locus.analysis.model.cards import OPENAI_COMPATIBLE, models_speaking

    binds = {bind_for(name) for name in models_speaking(OPENAI_COMPATIBLE)}
    if len(binds) != 1:
        raise ValueError(
            f"bootable cards must share one bind address so probe tools can "
            f"find the server without restating a port; found "
            f"{sorted(binds) if binds else 'none'}"
        )
    return next(iter(binds))


# The routes this server answers, each at the paths upstream serves it on: chat completions, which
# reaches upstream's GPU generator (runtime.response_generator.generate) and so passes admission
# and is what the memory telemetry brackets, the two reads a client of it makes — the model
# list and /health — and the release of a held conversation's lease (AdmissionMiddleware), which
# is this server's own. Every other route is refused (ServedOnlyMiddleware).
GENERATING_ROUTES = frozenset({"/v1/chat/completions", "/chat/completions"})
MODEL_LIST_ROUTES = frozenset({"/v1/models", "/models"})
SERVED_ROUTES = GENERATING_ROUTES | MODEL_LIST_ROUTES | {"/health", RELEASE_ROUTE}

# The chat-request fields that opt into upstream behavior this server refuses, each with why.
# A false, empty or null value changes nothing upstream, so the refusal passes it.
_RESUMABLE = (
    "a resumable stream's generation answers a session instead of the request and can stay "
    "suspended in the GPU loop after its response ends, where admission cannot see it"
)
_ADDED_CONTEXT = (
    "it adds a message to the conversation that the price of the request never counted; "
    "send the conversation as it is to be rendered"
)
_DISTRIBUTED = (
    "it runs the model across distributed workers, which this server does not configure: it "
    "serves its one model on this machine"
)
REFUSED_FIELDS = {
    "resumable": _RESUMABLE,
    "continuation": _RESUMABLE,
    "continue_final_message": _RESUMABLE,
    "transient_context": _ADDED_CONTEXT,
    "tool_result_context": _ADDED_CONTEXT,
    "distributed": _DISTRIBUTED,
}

logger = logging.getLogger("locus.analysis.mlx.serve")


def route(scope) -> str:
    return scope.get("path", "").rstrip("/")


def generating(scope) -> bool:
    return scope["type"] == "http" and route(scope) in GENERATING_ROUTES


def install_log_handler() -> None:
    handler = logging.StreamHandler(sys.stderr)
    # Log stamps are full UTC instants with a Z, so a serve-log line diffs
    # cleanly against memory.jsonl's epoch stamps and every other locus clock —
    # a reader is never handed a zone-less wall-clock to guess at.
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%Y-%m-%dT%H:%M:%SZ"
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    logging.root.addHandler(handler)
    logging.root.setLevel(logging.INFO)


def serve_guarded(app, port: int, host: str = "127.0.0.1") -> None:
    """Refuse to boot while another server process is alive (refuse_if_resident), then launch uvicorn. Host and port are the card's (bind_from_card); this function only enforces liveness and launches."""
    refuse_if_resident(port, host)
    PIDFILE.parent.mkdir(parents=True, exist_ok=True)
    PIDFILE.write_text(str(os.getpid()))
    try:
        import uvicorn

        uvicorn.run(app, host=host, port=port)
    finally:
        if PIDFILE.exists() and PIDFILE.read_text().strip() == str(os.getpid()):
            PIDFILE.unlink()


def refuse_if_resident(port: int, host: str = "127.0.0.1") -> None:
    """Exit when another server process is alive or a foreign process holds the port.

    Liveness is the pidfile plus signal 0, not the port: uvicorn's graceful shutdown closes the listening sockets and only then waits for in-flight connections (Server.shutdown in uvicorn/server.py — https://github.com/encode/uvicorn — "Stop accepting new connections" via server.close(), then _wait_tasks_to_complete), so the port reads free while a prior server still holds tens of GiB wired. Two resident model instances on one machine is the state it does not recover from. The port check catches only foreign (non-locus) processes squatting on the port. The boot runs this before its first GPU work too, so a boot that will be refused allocates nothing beside the resident server.
    """
    if PIDFILE.exists():
        prior = int(PIDFILE.read_text().strip())
        alive = (
            "Another MLX server (pid {pid}) is {state} — its in-flight generation can "
            "outlive its listening socket, so the port being free proves nothing. One "
            "resident model per machine. Stop it with scripts/stop-server.sh (SIGTERM, "
            "bounded wait, SIGKILL, verified by process death), then boot."
        )
        try:
            os.kill(prior, 0)
        except ProcessLookupError:
            print(f"Removing stale pidfile for dead pid {prior}.", flush=True)
            PIDFILE.unlink()
        except PermissionError:
            # EPERM is not "no such process": it is the kernel confirming the process exists and
            # refusing us the signal — what a server booted under sudo looks like to a later
            # unprivileged boot. Reading it as death would remove the pidfile and boot a second
            # resident model.
            print(
                alive.format(
                    pid=prior,
                    state="alive and owned by another user (the kernel refused us the signal)",
                ),
                flush=True,
            )
            sys.exit(1)
        else:
            print(alive.format(pid=prior, state="still alive"), flush=True)
            sys.exit(1)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    in_use = sock.connect_ex((host, port)) == 0
    sock.close()
    if in_use:
        print(
            f"{host}:{port} is held by a non-locus process (no live pidfile). "
            f"All MLX servers share the card's endpoint by design to eliminate "
            f"resource contention.",
            flush=True,
        )
        sys.exit(1)


def install_heif_decode() -> None:
    """Register HEIC/HEIF decoding with PIL, process-wide. The server is handed bare file paths and loads them with PIL, which cannot open HEIF containers on its own; registration makes them decode like any other image format."""
    from pillow_heif import register_heif_opener

    register_heif_opener()


def _wired_cap_bytes() -> int:
    """The operator's dial, read from the machine — a failed read is an error, never a zero the boot would take for a memory ceiling."""
    read = subprocess.run(
        ["sysctl", "-n", "iogpu.wired_limit_mb"],
        capture_output=True,
        text=True,
        check=False,
    )
    if read.returncode != 0:
        raise SystemExit(
            f"could not read iogpu.wired_limit_mb ({read.stderr.strip() or f'sysctl exited {read.returncode}'}). The sysctl is the operator's dial — set it to the machine's measured safe maximum, e.g.: sudo sysctl iogpu.wired_limit_mb=<mb>"
        )
    cap_mb = int(read.stdout.strip() or 0)
    if cap_mb <= 0:
        raise SystemExit(
            f"iogpu.wired_limit_mb is {cap_mb}. The sysctl is the operator's dial — set it to the machine's measured safe maximum, e.g.: sudo sysctl iogpu.wired_limit_mb=<mb>"
        )
    return cap_mb * 2**20


async def _buffered_response(asgi_app, scope, receive) -> tuple[dict, bytes]:
    """The app's whole response to a request — its start message and its body — held instead of sent, for a small non-streamed body that is rewritten before it goes out."""
    start = {}
    body = bytearray()

    async def capture(message):
        if message["type"] == "http.response.start":
            start.update(message)
        elif message["type"] == "http.response.body":
            body.extend(message.get("body", b""))

    await asgi_app(scope, receive, capture)
    return start, bytes(body)


async def _send_json(send, status: int, payload, headers=()) -> None:
    body = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                *((k, v) for k, v in headers if k.lower() != b"content-length"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class ServedOnlyMiddleware:
    """The server answers only for the model it booted, and only on the routes a client of that model uses (SERVED_ROUTES).

    Upstream is a multi-model server. A chat request naming another model makes it unload the resident weights and load that one in their place — fetching it from the Hub when it is not on disk — and one carrying an adapter path loads the adapter onto them, so what answers is no longer what the card prices and guards; the routes for other model kinds (embeddings, reranking, audio, image) load theirs beside the resident weights. Its other routes — other protocols, settings, cache and offload control, unload — have no caller here. A chat request can also set fields that opt into upstream behavior admission and the count do not cover (REFUSED_FIELDS, each with why). So every route outside SERVED_ROUTES is refused, websockets included, and a chat request naming another model, carrying an adapter path or setting a refused field is refused before it waits in line for admission; each refusal names what is served. The model list lists the served model alone, since upstream's also lists every model it finds on disk. The allowlist is the whole rule, so a route a later upstream adds is refused with nothing to update.

    A chat request's body is read whole to check it, then handed on as one message. A body that is not a JSON object passes through to upstream, whose own validation answers it."""

    def __init__(self, asgi_app, served: str):
        self.asgi_app = asgi_app
        self.served = served

    def _what_is_served(self) -> str:
        return f"this server serves only {self.served}, at /v1/chat/completions, with /v1/models, /health and {RELEASE_ROUTE} beside it"

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.asgi_app(scope, receive, send)
        if scope["type"] != "http" or route(scope) not in SERVED_ROUTES:
            refusal = f"{self._what_is_served()}; {scope.get('path', '')} is not served"
            if scope["type"] == "websocket":
                return await send(
                    {"type": "websocket.close", "code": 1008, "reason": refusal}
                )
            return await _send_json(send, 404, {"detail": refusal})
        if route(scope) in MODEL_LIST_ROUTES:
            return await self._models(scope, receive, send)
        if generating(scope):
            return await self._chat(scope, receive, send)
        return await self.asgi_app(scope, receive, send)

    async def _models(self, scope, receive, send):
        start, body = await _buffered_response(self.asgi_app, scope, receive)
        try:
            listing = json.loads(body)
        except ValueError:
            listing = None
        if not (isinstance(listing, dict) and isinstance(listing.get("data"), list)):
            await send(start)
            return await send({"type": "http.response.body", "body": body})
        listing["data"] = [
            m
            for m in listing["data"]
            if isinstance(m, dict) and m.get("id") == self.served
        ]
        await _send_json(
            send, start.get("status", 200), listing, start.get("headers", [])
        )

    async def _chat(self, scope, receive, send):
        chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        body = b"".join(chunks)
        try:
            request = json.loads(body)
        except ValueError:
            request = None
        if isinstance(request, dict):
            model = request.get("model")
            if model != self.served:
                return await _send_json(
                    send,
                    400,
                    {
                        "detail": f"{self._what_is_served()}; the request names model {model!r}"
                    },
                )
            adapter = request.get("adapter_path")
            if adapter is not None:
                return await _send_json(
                    send,
                    400,
                    {
                        "detail": f"{self._what_is_served()}, with no adapter; the request carries adapter_path {adapter!r}"
                    },
                )
            for field, why in REFUSED_FIELDS.items():
                if request.get(field):
                    return await _send_json(
                        send,
                        400,
                        {
                            "detail": f"{self._what_is_served()}; the request sets {field}, which is refused: {why}"
                        },
                    )
        del request
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await self.asgi_app(scope, replay, send)


class Admission:
    """What admission holds: the request being served, the line behind it, and the lease the GPU is reserved for, for /health — and how many requests upstream's GPU loop still holds, which is what the slot waits out before it frees.

    A request's HTTP response can end while the GPU loop is still working on it: a caller that disconnects mid-prefill ends its response at once, and the loop drops the request only at its next step (or, if upstream never hears the cancel, at its last token). The GPU count is fed from upstream's own generation path (install_gpu_tracking): a request is counted from the moment upstream starts preparing it for the GPU until the loop sends it its terminal message — None, or the exception it failed with — which the loop sends only once it has removed the request from its batch.

    The line is first come, first served, with one exception: after a request of a lease whose response reached its end and which left the server holding its conversation (held_turns.py), the slot is reserved for that lease's next request for as long as the held conversation's prefills took (held_turns.Held.seconds), and only that lease's requests are admitted until the reservation lapses or the lease is released. The line's methods run on the event loop alone."""

    def __init__(self):
        from collections import deque

        self.running = 0
        self._in_gpu = 0
        self._lock = threading.Lock()
        self._wakers: list = []
        self._line: deque = deque()
        self._serving = False
        self._reserved: tuple[str, float] | None = None
        self._timer = None

    @property
    def waiting(self) -> int:
        return len(self._line)

    @property
    def serving(self) -> bool:
        """Whether a request holds the slot."""
        return self._serving

    def state(self) -> dict:
        from .held_turns import summary

        state = {"running": self.running, "waiting": self.waiting}
        if self._reserved is not None:
            lease, deadline = self._reserved
            left = deadline - time.monotonic()
            if left > 0:
                state["reserved"] = {"lease": lease, "seconds_left": round(left, 1)}
        held = summary()
        if held is not None:
            state["held"] = held
        return state

    def join(self, lease: str | None):
        """A place in the line: a future that resolves when the request is admitted."""
        import asyncio

        future = asyncio.get_running_loop().create_future()
        self._line.append((lease, future))
        self._admit()
        return future

    def withdraw(self, future) -> None:
        """Leave the line: a waiter that was admitted frees the slot unused; one still waiting leaves its place."""
        if future.done() and not future.cancelled():
            self.leave(None, completed=False)
            return
        future.cancel()
        self._line = type(self._line)(e for e in self._line if e[1] is not future)

    def leave(self, turn, completed: bool) -> None:
        """The admitted request is done and off the GPU: when its response reached its end and the request left the server holding its conversation (held_turns.reservation), reserve the slot for its lease's next request; then admit the next waiter. A request that failed, or whose caller left before its response ended, earns nothing: no next turn is coming that the reservation would serve."""
        from .held_turns import reservation

        self._serving = False
        seconds = reservation(turn) if completed else 0.0
        if seconds > 0:
            self._reserved = (turn.lease, time.monotonic() + seconds)
        self._admit()

    def end_lease(self, lease: str) -> bool:
        """The lease is released: its reservation ends and its held conversation is dropped."""
        from .held_turns import release

        if self._reserved is not None and self._reserved[0] == lease:
            self._reserved = None
        released = release(lease)
        self._admit()
        return released

    def _admit(self) -> None:
        import asyncio

        if self._serving:
            return
        if self._reserved is not None:
            lease, deadline = self._reserved
            left = deadline - time.monotonic()
            if left > 0:
                for entry in self._line:
                    if entry[0] == lease and not entry[1].done():
                        return self._grant(entry)
                if self._line:
                    if self._timer is not None:
                        self._timer.cancel()
                    self._timer = asyncio.get_running_loop().call_later(
                        left, self._admit
                    )
                return
            self._reserved = None
        while self._line:
            entry = self._line[0]
            if entry[1].done():
                self._line.popleft()
                continue
            return self._grant(entry)

    def _grant(self, entry) -> None:
        lease, future = entry
        self._line.remove(entry)
        self._serving = True
        if self._reserved is not None and self._reserved[0] == lease:
            self._reserved = None
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        future.set_result(True)

    def entered_gpu(self) -> None:
        with self._lock:
            self._in_gpu += 1

    def left_gpu(self) -> None:
        with self._lock:
            self._in_gpu -= 1
            if self._in_gpu:
                return
            wakers, self._wakers = self._wakers, []
        for loop, event in wakers:
            loop.call_soon_threadsafe(event.set)

    async def gpu_drained(self) -> None:
        """Return once upstream's GPU loop holds no request."""
        import asyncio

        event = asyncio.Event()
        with self._lock:
            if not self._in_gpu:
                return
            self._wakers.append((asyncio.get_running_loop(), event))
        await event.wait()


class AdmissionMiddleware:
    """Admission to the generating routes: one request resident at a time, first come first served but for a held conversation's reserved next turn (Admission), the line as long as it is.

    A request carrying a lease (held_turns.LEASE_HEADER) is a turn of a conversation the server may hold between turns; the turn is set for the handler and the GPU thread to fill, and `POST /locus/release` with `{"lease": ...}` ends the lease. A request holds the slot from admission until its response is done, whatever ended it, and upstream's GPU loop has dropped it (Admission.gpu_drained) — a caller that disconnects ends its response while the loop is still prefilling or decoding for it. One resident request is the whole memory policy: the machine holds the weights, one cache, and one prefill's working set, never a batch, and whether that fits under the dial is not projectable from the request — memory is a function of upstream's forward pass over the request's exact shape, not of its token count — so nothing is refused for memory; a request that does not fit dies in Metal, and the cut is made after the fact (analysis/README.md). It is also the whole throughput policy on this backend: a prefill saturates the GPU and starves every decode sharing it, and a batched decode over rows padded to the longest reads more cache per step than it saves in weights, so a second resident request costs more than it returns. The line behind the slot is as long as it is — a waiting caller holds its own request body in this process's heap and nothing else (the body is read off the socket while it waits, which is how its disconnect is seen, and a caller that disconnects leaves the line) — and /health says how long."""

    def __init__(self, asgi_app, admission):
        self.asgi_app = asgi_app
        self.admission = admission

    async def _release(self, scope, receive, send):
        if scope.get("method") != "POST":
            return await _send_json(
                send, 405, {"detail": f"{RELEASE_ROUTE} takes a POST"}
            )
        chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        try:
            lease = json.loads(b"".join(chunks)).get("lease")
        except (ValueError, AttributeError):
            lease = None
        if not isinstance(lease, str) or not lease:
            return await _send_json(
                send,
                400,
                {"detail": f'{RELEASE_ROUTE} takes {{"lease": "<the lease id>"}}'},
            )
        released = self.admission.end_lease(lease)
        await _send_json(send, 200, {"lease": lease, "released": released})

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and route(scope) == RELEASE_ROUTE:
            return await self._release(scope, receive, send)
        if not generating(scope):
            return await self.asgi_app(scope, receive, send)
        import asyncio

        from .held_turns import TURN, Turn

        lease = dict(scope.get("headers", [])).get(LEASE_HEADER.encode())
        lease = lease.decode() if lease else None
        turn = None
        if lease is not None:
            turn = Turn(lease)
            TURN.set(turn)

        # A waiter's socket is watched for disconnect, and a disconnected waiter is never
        # admitted: a prefill for a dead socket is minutes of GPU the line behind it pays
        # for. What the watch read off the socket before admission (the request body) is
        # replayed to the app, which sees the request whole.
        buffered: list = []
        gone = asyncio.Event()

        async def watch():
            while True:
                message = await receive()
                buffered.append(message)
                if message["type"] == "http.disconnect":
                    gone.set()
                    return

        watcher = asyncio.create_task(watch())
        admitted = self.admission.join(lease)
        left = asyncio.create_task(gone.wait())

        async def settle(*tasks):
            """Every helper ended and awaited, whatever it was doing, and the place in line left — the slot handed back if it was already granted: on every exit but the admitting one, admission is left exactly as found."""
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.admission.withdraw(admitted)

        try:
            await asyncio.wait({admitted, left}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # The caller's own task is being cancelled (the server shutting down): a place
            # left in line would be granted later with nobody to free the slot, and nothing
            # would ever be admitted again.
            await settle(watcher, left)
            raise
        if gone.is_set():
            await settle(watcher, left)
            return
        left.cancel()
        watcher.cancel()
        await asyncio.gather(left, watcher, return_exceptions=True)

        async def replay():
            if buffered:
                return buffered.pop(0)
            return await receive()

        # Whether the response's last body was sent: a caller that left mid-response is not
        # coming back for a next turn.
        completed = False

        async def sending(message):
            nonlocal completed
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True

        self.admission.running += 1
        try:
            return await self.asgi_app(scope, replay, sending)
        finally:
            # The response ending is not the request leaving the GPU: a caller that
            # disconnects ends its response while the loop still prefills or decodes it,
            # so the slot is held until the loop has dropped every request it holds.
            try:
                await self.admission.gpu_drained()
            finally:
                self.admission.running -= 1
                self.admission.leave(turn, completed)


class TelemetryMiddleware:
    """Pure ASGI (BaseHTTPMiddleware buffers and breaks SSE streaming): brackets each generating request with the full-signal memory sampler and logs the summary when the response — streamed or not — finishes sending, with the time its embed step took and how many of its images the step encoded (install_embed_step). Then releases the allocator's buffer cache, memory the process would otherwise go on holding between requests. The clear runs after the end snapshot, so the telemetry still records what the request held.

    The bracket opens by resetting mlx's peak, so the peak every reader of this request sees — the serve-log line, the memory.jsonl rows, the `timings` upstream returns — is this request's own. It sits inside admission, which opens only once the GPU loop holds nothing, so no other request's work lands in it. mlx restarts the peak from zero and raises it at each allocation, so a reading before the request first allocates — its start row — is 0. The peak counts mlx's live arrays only — the weights, the KV cache, the kept image features, the request's working set — never the allocator's buffer cache or the machine's wired memory, which the snapshot reads beside it.

    The request id keying the telemetry rides back on the response as the `x-locus-request` header — it is minted here, so this is the only place the caller can learn which memory.jsonl rows and serve-log line are its own."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if not generating(scope):
            return await self.asgi_app(scope, receive, send)
        import mlx.core as mx

        from .telemetry import MemoryTelemetry

        mx.reset_peak_memory()
        embed_step.clear()
        telemetry = MemoryTelemetry(uuid.uuid4().hex[:12])
        started = time.time()

        async def sending(message):
            if message["type"] == "http.response.start":
                message = {
                    **message,
                    "headers": [
                        *message.get("headers", []),
                        (b"x-locus-request", telemetry.request_id.encode()),
                    ],
                }
            await send(message)

        try:
            await self.asgi_app(scope, receive, sending)
        finally:
            summary = telemetry.end()
            images = embed_step.get("images")
            embed = (
                f", embed step {embed_step['seconds']:.1f}s, {images} "
                f"image{'' if images == 1 else 's'} in the request, "
                f"{embed_step['encoded']} encoded"
                if embed_step
                else ""
            )
            logger.info(
                f"request {telemetry.request_id} done in {time.time() - started:.1f}s{embed}: wired max {summary['max_system_wired_gib']} GiB, end {summary['end']}"
            )
            mx.clear_cache()


EXPECTED_LIFESPAN_SHA256 = {
    "_application_lifespan": "068cf2df22a75ff1fc2fcb7a87e6bf0104716971117a06cc6e159e6a2f7978c2",
    "_preload_models": "db20412110ec6b6fb69c62080f96bbafd0cc01f7833aef1bc9eb0e898430d90c",
}


class LoadedAtStartupMiddleware:
    """The server's startup ends only once the served model has loaded, and fails when the load does.

    Upstream starts loading the model in a task its startup does not wait for (_application_lifespan), and a load that fails is logged and recorded in `runtime.preload_failures` while the server goes on serving nothing (_preload_models). This holds the lifespan's `startup.complete` until the load has ended. uvicorn binds the port only after startup, so the port answers only once the model is loaded — what scripts/start-server.sh waits for — and a failed load is sent as `startup.failed`, on which uvicorn exits the process with the load's error."""

    @staticmethod
    def verify_upstream() -> None:
        """Refuse the boot unless upstream's startup and model load are the pinned source (patching.py)."""
        import importlib

        from .patching import expect_source

        upstream = importlib.import_module("mlx_vlm.server.app")
        for name, sha in EXPECTED_LIFESPAN_SHA256.items():
            expect_source(
                "loaded at startup",
                name,
                getattr(upstream, name),
                sha,
                "The wait rests on the startup loading the served model in one task that "
                "clears runtime.preload_in_progress when it ends and records a failed load "
                "under runtime.preload_failures['text_generation'] — re-verify both against "
                "the installed version, then re-pin (analysis/src/locus/analysis/mlx/serve.py).",
            )

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "lifespan":
            return await self.asgi_app(scope, receive, send)
        import asyncio
        import importlib

        runtime = importlib.import_module("mlx_vlm.server.app").runtime

        async def sending(message):
            if message["type"] == "lifespan.startup.complete":
                while runtime.preload_in_progress:
                    await asyncio.sleep(0.5)
                failed = runtime.preload_failures.get("text_generation")
                if failed is not None:
                    message = {
                        "type": "lifespan.startup.failed",
                        "message": f"the served model {failed['model']} did not load: {failed['error']}",
                    }
            await send(message)

        return await self.asgi_app(scope, receive, sending)


class HealthMemoryMiddleware:
    """Add the live memory snapshot to upstream's /health under `memory`, and the admission state under `admission` — the request being served, how many wait, any reservation and the held conversation (Admission.state) — so a caller in line can read where it stands. The memory read is best-effort — on failure `memory` carries the reason. /health is a small non-streamed JSON body, so it is buffered and rewritten, under upstream's status; a body upstream sends that is not a JSON object — an error page — is carried whole, stripped, as `upstream_error`."""

    def __init__(self, asgi_app, admission=None):
        self.asgi_app = asgi_app
        self.admission = admission

    async def __call__(self, scope, receive, send):
        if not (
            scope["type"] == "http"
            and scope.get("method") == "GET"
            and route(scope) == "/health"
        ):
            return await self.asgi_app(scope, receive, send)

        start, body = await _buffered_response(self.asgi_app, scope, receive)

        from .telemetry import memory_snapshot

        try:
            payload = json.loads(body or b"{}")
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            payload = {"upstream_error": body.decode(errors="replace").strip()}
        payload["current_timestamp"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        )
        try:
            payload["memory"] = memory_snapshot()
        # The snapshot reads the machine through subprocesses, a regex, and dict lookups, so its
        # failure modes are open-ended; /health is what a caller asks whether the server is up at
        # all, and it answering outranks every one of them.
        except Exception as exc:  # noqa: BLE001
            payload["memory"] = {"error": f"{type(exc).__name__}: {exc}"}
        if self.admission is not None:
            payload["admission"] = self.admission.state()
        await _send_json(
            send, start.get("status", 200), payload, start.get("headers", [])
        )


def install_prompt_recording() -> None:
    """Record each request's rendered prompt — the exact templated string upstream hands the tokenizer — to data/mlx/rendered_prompt.txt, latest request winning. Upstream exposes the rendering nowhere (its response and debug log carry only counts), and the rendering is the one place image placement is checkable against the wire, so the server writes it where the integration suite and a reader can open it."""
    from mlx_vlm.server import openai as server_openai

    from .paths import rendered_prompt

    render = server_openai.apply_chat_template

    def recording(*args, **kwargs):
        rendered = render(*args, **kwargs)
        if isinstance(rendered, str):
            path = rendered_prompt()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rendered)
        return rendered

    server_openai.apply_chat_template = recording


# The one lock over every use of the served tokenizer off the GPU thread.
preprocess_lock = threading.Lock()


def install_preprocess_serializer() -> None:
    """Serialize upstream's caller-thread CPU preprocessing.

    Upstream runs _cpu_preprocess (prepare_inputs: Rust tokenizer encode + image load/resize) on each request's own thread against ONE shared processor instance (server/generation.py: _cpu_preprocess runs on the caller thread before the request is queued to the GPU thread), and the HF fast tokenizer's Rust core raises "RuntimeError: Already borrowed" on concurrent use — a PyO3 RefCell double-borrow on one shared tokenizer (huggingface/tokenizers#537, huggingface/transformers#12658). Upstream holds its own _tokenizer_lock around the generate path's preprocessing, but validate_context_budget — run on the caller thread before every streaming response opens — preprocesses outside it. One process-wide lock around _cpu_preprocess covers every path, serializing CPU-side preprocessing; GPU batching is untouched. A held conversation's tokenizing of its generation prompt takes the same lock (held_turns.py)."""
    from mlx_vlm.server import generation

    original = generation.ResponseGenerator._cpu_preprocess

    def serialized(self, *args, **kwargs):
        with preprocess_lock:
            return original(self, *args, **kwargs)

    generation.ResponseGenerator._cpu_preprocess = serialized


EXPECTED_GPU_EMBED_SHA256 = (
    "ad945605ec505fa9975ff9a45d958fb03a6343f1f2ef8d8743aca3774d385ceb"
)


EXPECTED_USAGE_CHUNK_SHA256 = (
    "b99682e0574ad2d849db59fe7a042ec9ce7ea0c826e0a7f28cf47da537a77d29"
)

# The embed step of the request the GPU loop holds: its seconds, its image count and how many of
# those images it encoded, set as the step returns and read into that request's serve-log line
# and its stream's timings. Admission serves one request at a time and opens only once the loop
# holds nothing, so one slot is one request's.
embed_step: dict = {}


def install_embed_step() -> None:
    """Time a request's embed step, for its serve-log line and a streamed response's timings, keep upstream's vision feature cache out of it, and release its pixel arrays after it.

    _gpu_embed is the GPU loop's step between admitting a request and prefilling it: it builds the prompt's embeddings, encoding the request's images on the way. Upstream's prefill time starts after it and nothing reports how long it took. The patch times the whole step; TelemetryMiddleware writes the seconds and the image count into the request's serve-log line, and the stream's closing usage chunk carries the time as `embed_ms` in its `timings`, beside upstream's `prompt_ms` and `predicted_ms`. The step's time includes the image encode: the served family's per-image encode (image_features.py, gemma4.py) materializes each image it encodes inside the step, and the log line says how many of the request's images that was, the rest having been kept from earlier requests.

    Upstream's own feature cache stores a request's encoded images as one block under a key made from the whole set, and a model handed that cache reads the block instead of calling its encoder. It can only hit where the per-image encode would encode nothing, it would hold a second copy of every set, and it would be a second way for a request's image features to be reached; the step runs with the generator's cache unset, so the per-image encode is the only one.

    Upstream's GPU loop keeps the request it last admitted bound to a loop variable, and the request holds its preprocessed inputs — pixel_values among them, an mlx array of every image's patches — which _gpu_embed encodes: the arrays stay referenced through the request's whole prefill and decode, and past it, until the next request rebinds the name. Nothing reads them after _gpu_embed (its output carries the encoded embeddings, and the per-image encode keeps its own encoded copy of each image), so dropping them from the inputs once it returns frees them at the encode.

    It is keyed to the exact source of _gpu_embed, the step whose contract the timing and the release rest on, and of _chat_usage_chunk, which builds the chunk that carries the timings (patching.py owns the policy)."""
    from mlx_vlm.server import generation, openai, schemas

    from .patching import expect_source

    expect_source(
        "embed step",
        "ResponseGenerator._gpu_embed",
        generation.ResponseGenerator._gpu_embed,
        EXPECTED_GPU_EMBED_SHA256,
        "The timing rests on _gpu_embed being the whole step between admission and "
        "prefill, the release on it reading the pixel arrays only to encode them and "
        "returning nothing that references them, and upstream's feature cache staying out "
        "on it handing the models the generator's vision_cache and nothing else — "
        "re-verify all three against the installed version, then re-pin.",
    )
    expect_source(
        "embed step",
        "server/openai.py _chat_usage_chunk",
        openai._chat_usage_chunk,
        EXPECTED_USAGE_CHUNK_SHA256,
        "The embed step's time is added to the timings of the stream's closing usage "
        "chunk, which _chat_usage_chunk builds — re-verify that it still builds that chunk "
        "and what its timings hold against the installed version, then re-pin.",
    )
    embed = generation.ResponseGenerator._gpu_embed

    from .image_features import last_encode

    def embedding(self, raw_inputs, images=None, *args, **kwargs):
        self.vision_cache = None
        last_encode.update(images=0, encoded=0, keys=[])
        started = time.perf_counter()
        embedded = embed(self, raw_inputs, images, *args, **kwargs)
        embed_step.update(
            seconds=time.perf_counter() - started,
            images=len(images or []),
            encoded=last_encode["encoded"],
        )
        for key in [k for k in raw_inputs if k.startswith("pixel_values")]:
            del raw_inputs[key]
        return embedded

    generation.ResponseGenerator._gpu_embed = embedding

    class Timings(schemas.GenerationTimings):
        embed_ms: float

    class UsageChunk(schemas.ChatStreamChunk):
        timings: Timings | schemas.StreamingTimings | None = None

    usage_chunk = openai._chat_usage_chunk

    def with_embed_step(*args, **kwargs):
        chunk = usage_chunk(*args, **kwargs)
        if not embed_step:
            return chunk
        fields = {name: getattr(chunk, name) for name in type(chunk).model_fields}
        fields["timings"] = Timings(
            **chunk.timings.model_dump(), embed_ms=embed_step["seconds"] * 1000
        )
        return UsageChunk(**fields)

    openai._chat_usage_chunk = with_embed_step


EXPECTED_GPU_LIFECYCLE_SHA256 = {
    "QueuedGenerationRequest": "3ce0aecafeecd5a1f46a65b73a4c0863cbf9eabfc463d18ff697d15c0483d7b7",
    "_notify_queues": "6556e1c7ea3bc865a0c5d77a55c4e0f1a315a904c39f3adfb9e1b66afb2cd714",
    "ResponseGenerator.generate": "c276ded9efa044f1dbcb0ff1653fc9428cf4638969e4042a63ba748e6b7e0900",
    "ResponseGenerator._run_impl": "37b8e5c87f0b73b67acb9e62489fb18e7031661b46dc5040d335388418bbdd1c",
    "ResponseGenerator._start_batch_request": "82232d7075681c260b840f12794e3f2f9aa733e6e8cba98bd81747976afdb270",
    "ResponseGenerator._schedule_continuations": "146c359546c0156706f82887f247e2708632ec213c6996244dbc70141ad3710f",
    "ResponseGenerator._step_group": "8a0fdf807b99c726cd530c0e21312f51348a9adf84c4530433bea10beac92f8d",
    "ResponseGenerator._step": "d373d6949ed21b8e2020445146a0cc7077608a97512ef5af68b26a6da54d3428",
    "ResponseGenerator._emit_responses": "274790f052037925b66994ed997dae3a46e49483cd4c93521048ff5b1f046bcb",
    "ResponseGenerator._flush": "899d4235cca53dccb26f286447706e30b3d5b963878d0bf6ce27e7af8380121a",
    "ContinuationMiddleware.__call__": "75f048c559e920fcbe9d4dcbba97abc2e5e17dae7adcb038533b15d450a86e81",
    "continuation.start_generation": "9e00b646f66086f32b4b6d3b7e1d648705fc199803dec7f3f163e12dc1cdde8b",
}


def install_gpu_tracking(admission: Admission) -> None:
    """Count the requests upstream's GPU loop holds, so admission frees its slot only once the loop has dropped them.

    ResponseGenerator.generate runs on a worker thread the caller's handler awaits: it preprocesses the request (tokenizing, loading and resizing images — seconds for a large image set), builds one QueuedGenerationRequest, and hands it to the GPU loop's queue; the loop answers a request that carries no session on the request's own rqueue and ends every such request it took with a terminal message — None when it finishes or is cancelled (sent after the request is out of its batch), an exception when starting or stepping it fails. A caller that disconnects while generate is still preprocessing ends its response at once, but the worker thread runs on and queues the request anyway. So a request is counted from the moment generate starts until the first terminal message put on its rqueue — or until generate raises before building one, which queues nothing. A request with a session is answered on the session instead, and the loop can suspend it with no terminal message at all; only a resumable stream carries one — upstream's continuation middleware decides which request fields make a stream resumable, and its start_generation gives such a stream its session — and ServedOnlyMiddleware refuses those fields (REFUSED_FIELDS). Every path to those messages and to a session lives in the pinned functions, so the count is keyed to their exact source and the server refuses to boot on drift (patching.py owns the policy)."""
    from mlx_vlm.server import continuation, generation

    from .patching import expect_source

    pinned = {
        "QueuedGenerationRequest": generation.QueuedGenerationRequest,
        "_notify_queues": generation._notify_queues,
        "ContinuationMiddleware.__call__": continuation.ContinuationMiddleware.__call__,
        "continuation.start_generation": continuation.start_generation,
        **{
            f"ResponseGenerator.{name}": getattr(generation.ResponseGenerator, name)
            for name in (
                "generate",
                "_run_impl",
                "_start_batch_request",
                "_schedule_continuations",
                "_step_group",
                "_step",
                "_emit_responses",
                "_flush",
            )
        },
    }
    for name, fn in pinned.items():
        expect_source(
            "GPU tracking",
            name,
            fn,
            EXPECTED_GPU_LIFECYCLE_SHA256[name],
            "The count rests on every request without a session that the GPU loop takes "
            "ending with a terminal message on its rqueue (None once it is out of its batch, "
            "or an exception), and on a request carrying a session only when it sets "
            "a field ServedOnlyMiddleware refuses (serve.REFUSED_FIELDS) — re-verify every "
            "path to those messages and to a session against the installed version, then "
            "re-pin.",
        )

    import threading

    queued = generation.QueuedGenerationRequest
    built = threading.local()

    class TrackedRequest(queued):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.request = True
            put = self.rqueue.put
            ended = threading.Event()

            def tracking(item, *put_args, **put_kwargs):
                put(item, *put_args, **put_kwargs)
                if (
                    item is None or isinstance(item, BaseException)
                ) and not ended.is_set():
                    ended.set()
                    admission.left_gpu()

            self.rqueue.put = tracking

    generate = generation.ResponseGenerator.generate

    def tracked_generate(self, *args, **kwargs):
        built.request = False
        admission.entered_gpu()
        try:
            return generate(self, *args, **kwargs)
        except BaseException:
            if not built.request:
                admission.left_gpu()
            raise

    generation.QueuedGenerationRequest = TrackedRequest
    generation.ResponseGenerator.generate = tracked_generate


def install_qwen3(context_tokens: int) -> None:
    """Qwen's own patches: each image encoded alone and kept, up to `context_tokens` image tokens, and its attention through mlx's fused kernel."""
    from .fused_attention import install_fused_attention
    from .image_features import install_image_features

    install_image_features(context_tokens)
    logger.info(
        f"per-image vision encode installed: each of a request's images encodes alone, and up to {context_tokens} image tokens of encoded images are kept, so one already encoded is not encoded again"
    )
    install_fused_attention()
    logger.info(
        "fused attention installed: Qwen's attention reads every chunk of more than eight tokens through mlx's fused kernel, never materializing the score table"
    )


def install_gemma4(context_tokens: int) -> None:
    """Gemma 4's own patches (gemma4.py), its encoded images kept up to `context_tokens` image tokens."""
    from .gemma4 import (
        install_image_aligned_prefill,
        install_image_features,
        install_image_scatter,
        install_processor_contract,
        install_reasoning_markers,
    )

    install_processor_contract()
    install_reasoning_markers()
    install_image_features(context_tokens)
    install_image_scatter()
    install_image_aligned_prefill()
    from .shared_kv_attention import install_shared_kv_attention

    difference = install_shared_kv_attention(context_tokens)
    if difference is None:
        logger.info(
            f"shared-KV attention installed: a decode step reads Gemma 4's full-attention layers with each KV head's keys and values loaded once for its query heads, bit for bit mlx's own output on this GPU at every key count checked up to {context_tokens}"
        )
    else:
        logger.warning(
            f"shared-KV attention not installed, so every decode step reads Gemma 4's full-attention layers through mlx's own kernel, which loads each KV head's keys and values once for every query head that reads them: {difference} (shared_kv_attention.py)"
        )
    logger.info(
        f"gemma4 installed: an image is encoded at the size it was sent, each of a request's images encodes alone and up to {context_tokens} image tokens of encoded images are kept, their features are placed in the prompt by a scatter, an image prompt prefills in chunks ending at image boundaries with the image overlay on the sliding layers within their window, the canonical chat template renders with a system message's parts joined, a replayed thought closed at its last character, an assistant message's text before its tool calls and a tool reply's parts in the order sent, and returned thinking has no channel header"
    )


# Each supported family's own patches. The card loader refuses a card of any other family
# (cards.SUPPORTED_FAMILIES).
FAMILY_PATCHES = {"qwen3": install_qwen3, "gemma4": install_gemma4}


def held_min_suffix(family: str) -> int:
    """The fewest tokens a held conversation's turn prefills: for Gemma 4 its prefill step as the boot set it, the shortest chunk its prefill runs; none for Qwen, whose attention holds at most eight rows of scores for a chunk of any length (fused_attention.py)."""
    return int(os.environ["PREFILL_STEP_SIZE"]) if family == "gemma4" else 0


def main() -> None:
    """The server's entry point: a refusal from anywhere below ends the boot with its message as the exit message."""
    try:
        _boot()
    except Refused as refusal:
        raise SystemExit(str(refusal)) from None


def _boot() -> None:
    require_extra("mlx.core", "mlx_vlm", "uvicorn", "pillow_heif")
    install_log_handler()
    from locus.analysis.model.cards import OPENAI_COMPATIBLE, load_card, models_speaking

    if len(sys.argv) != 2:
        raise SystemExit(
            f"usage: locus-mlx-serve <card name>; openai-compatible cards: "
            f"{models_speaking(OPENAI_COMPATIBLE)}"
        )
    slug = sys.argv[1]
    try:
        card = load_card(slug)
    except ValueError as exc:
        raise SystemExit(exc) from exc
    undeclared = undeclared_count_env(slug)
    if undeclared:
        raise SystemExit(
            f"{', '.join(undeclared)} set in the environment and not in the serving env "
            f"of {slug!r} (serve.serving_env): each changes how a request is counted, and "
            f"pricing counts with the serving env alone (count.py), so the server would "
            f"count differently from every price. Unset it, then boot."
        )

    cap = _wired_cap_bytes()
    import mlx.core as mx

    mx.set_wired_limit(cap)
    mx.set_memory_limit(cap)

    hf_repo = card["model"]
    try:
        host, port = bind_from_card(card)
    except ValueError as exc:
        raise SystemExit(exc) from exc
    # Before any GPU work: the shared-KV check (gemma4) allocates gigabytes, which a boot that the
    # guard will refuse must not put beside the resident server.
    refuse_if_resident(port, host)

    os.environ["MLX_VLM_PRELOAD_MODEL"] = hf_repo
    # The serving env — SERVER_ENV and what the card sets — beats an inherited shell value,
    # loudly. To override, edit the card or SERVER_ENV.
    for key, value in serving_env(slug).items():
        inherited = os.environ.get(key)
        if inherited is not None and inherited != value:
            logger.warning(
                f"{key}={inherited!r} in the environment; the serving env says {value!r} and wins"
            )
        os.environ[key] = value
    # Gemma 4's chunks are never shorter than the step, so the step is the model's own: high
    # enough for its query heads that every chunk keeps its scores out of memory (gemma4.py).
    if card["family"] == "gemma4":
        from .gemma4 import prefill_step

        step = prefill_step(hf_repo, int(SERVER_ENV["PREFILL_STEP_SIZE"]))
        os.environ["PREFILL_STEP_SIZE"] = str(step)
        logger.info(f"prefill step {step} tokens, for {hf_repo}'s query heads")

    from .telemetry import memory_snapshot

    logger.info(
        f"Wired and memory limits set to {cap // 2**20} MB (the iogpu.wired_limit_mb sysctl — the operator's dial). The wired limit keeps up to that many bytes resident (mlx.core.set_wired_limit). The memory limit matches it so the allocator reclaims its own cache at the dial instead of growing past it toward MLX's default of 1.5x the device's recommended working set; past the limit MLX keeps allocating while the machine still has RAM or swap and raises when it has neither (mlx.core.set_memory_limit)."
    )
    logger.info(f"Boot memory snapshot: {memory_snapshot()}")
    logger.info(
        f"Serving {hf_repo} ({slug}) via upstream mlx_vlm.server on {host}:{port} (card base_url)"
    )

    from .held_turns import install_held_turns, verify_upstream

    # First: the held conversation patches functions other patches wrap, so their upstream
    # source is verified before anything replaces it.
    verify_upstream()
    install_heif_decode()
    install_preprocess_serializer()
    install_embed_step()

    from mlx_vlm.server import app

    install_prompt_recording()

    from .presence_penalty import install_presence_penalty

    install_presence_penalty()
    logger.info(
        "presence penalty installed: a request's presence_penalty is taken off every token it has generated, and none of its prompt"
    )

    from .chat_turns import install_chat_turns

    install_chat_turns()
    logger.info(
        "chat turns installed: no conversation is compacted, and a tool message's images and a request's chat_template_kwargs reach the chat template"
    )

    from .tool_calls import install_tool_calls

    install_tool_calls()
    logger.info(
        "tool calls installed: a call one known repair away from readable is read, and any other unreadable call leaves the turn as its text"
    )

    # Last: Gemma 4's wraps PromptProcessingBatch.__init__, which the presence penalty verifies.
    FAMILY_PATCHES[card["family"]](card["context_tokens"])

    admission = Admission()
    install_gpu_tracking(admission)
    # After every other patch, over the request class, the batch constructor and the prefill step
    # as they leave them. Gemma 4's prefill is never shorter than its step (gemma4.chunk_end), so
    # a held conversation's turn prefills at least that much.
    min_suffix = held_min_suffix(card["family"])
    install_held_turns(min_suffix)
    logger.info(
        "held turns installed: a leased conversation's cache is held between its turns, a later "
        "turn prefilling only what it adds"
        + (f", at least {min_suffix} tokens" if min_suffix else "")
        + ", and the GPU is reserved for its next turn for as long as its prefills took"
    )
    app.add_middleware(HealthMemoryMiddleware, admission=admission)
    app.add_middleware(TelemetryMiddleware)
    app.add_middleware(AdmissionMiddleware, admission=admission)
    app.add_middleware(ServedOnlyMiddleware, served=hf_repo)
    LoadedAtStartupMiddleware.verify_upstream()
    app.add_middleware(LoadedAtStartupMiddleware)

    serve_guarded(app, port, host=host)


if __name__ == "__main__":
    main()
