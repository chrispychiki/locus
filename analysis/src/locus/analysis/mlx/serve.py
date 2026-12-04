"""Thin locus layer over the upstream mlx-vlm server.

Upstream (mlx_vlm.server) owns generation: continuous batching, structured output, thinking budget.
This module runs it behind the operational guarantees a resident model demands — one server to a user account, its deployment's, up until it is stopped (lifecycle.py), memory limits from the sysctl (main), the requests Locus's own clients make and nothing else, each on the settings it carries (ServedOnlyMiddleware), admission (AdmissionMiddleware: one request resident at a time, first come first served but for a held conversation's reserved next turn; the line waits and nothing is refused; the slot frees only once the last of the request's work has ended, upstream's included, install_gpu_tracking), one model loaded at a time, the one the request being served names (LoadedModel), a leased conversation's cache held between its turns (held_turns.py), memory telemetry (TelemetryMiddleware), the rendered-prompt record (install_prompt_recording), a lock over upstream's caller-thread preprocessing (install_preprocess_serializer), the embed step timed, its pixel arrays released and upstream's whole-set feature cache kept out of it (install_embed_step), the presence penalty over the generated tokens (presence_penalty.py), every turn of a conversation reaching the chat template as it was sent, never compacted (chat_turns.py), a near-miss tool call read and an unreadable one left as the turn's text (tool_calls.py), and each supported family's own patches (Qwen's per-image vision encode and fused attention; Gemma 4's in gemma4.py and shared_kv_attention.py). Every upstream-keyed patch verifies the source it stands in for, at boot or before the load that needs it, and refuses to serve on drift (patching.py).
What each is for is said beside its code.

Known upstream gaps, version-keyed — re-validate on every mlx-vlm upgrade:
- min_p is accepted per-request but never reaches the batched sampler; the cards therefore do not claim it.
- the presence penalty is taken off every token among the last presence_context_size of the whole sequence, the prompt included, while the cards' value is set for a penalty over the generated tokens alone.
  Patched here: presence_penalty.install_presence_penalty penalizes every generated token and none of the prompt.
- the chat template reads a tool message's images and the request's template options, but upstream drops the first before the template and gives a request no way to pass the second (chat_template_kwargs).
  Patched here: chat_turns.install_chat_turns carries both to the template.
- a request's images encode in one batch, so the vision-encode transient scales with the request's total pixels and no token-denominated guard bounds it — a large enough image batch runs out of memory even when it fits the token context (MAX_KV_SIZE counts expanded vision tokens, so its guard doesn't close this). And the vision feature cache keys a request's whole image set, so a conversation's next turn, which sends the same images and a few more, encodes all of them again.
  Patched here: image_features.install_image_features encodes each of Qwen's images alone and keeps what it encodes, up to one context of image tokens, so an image the server has already encoded is not encoded again, the same output to float rounding on the pinned upstream; install_embed_step keeps upstream's cache out of the step.
- every request's cache is built from nothing, so a conversation's later turn prefills the whole conversation again; upstream's prefix cache keeps whole-prompt copies for a cache of sliding-window or recurrent layers, and restores a prefix only when what follows it is text, which a pull turn's is not.
  Patched here: held_turns.install_held_turns holds one leased conversation's cache between its turns, so a later turn prefills what it adds, and admission reserves the GPU for that conversation's next turn for as long as its prefills took, never longer than a prefill may run.
- on GPUs without neural accelerators, mlx reads a multi-token chunk of a head-dim-256 model by materializing its whole score table, so prefill memory grows with the prompt (16 GiB per 2,048-token chunk at 256k keys).
  Patched here: fused_attention.install_fused_attention has Qwen's attention ask mlx for its fused kernel, which never holds the table.
- the GPU loop keeps a request's pixel arrays referenced after encoding them, through the request's prefill and decode and until the next request arrives (over 1 GiB for 47k image tokens), and its prefill time starts after the step that builds the prompt's embeddings and encodes its images, whose time it reports nowhere.
  Patched here: install_embed_step times that step for the request's serve-log line and a streamed response's timings, with how many of its images it encoded, and drops the pixel arrays from the request's inputs once they are encoded.
- a caller that disconnects ends its HTTP response at once, while the GPU loop drops the request only at its next step, or never hears the cancel and runs it to its last token, and a worker thread started for the request can begin its part only then.
  Patched here: install_gpu_tracking counts the request's work, refusing what starts once the request is over, and admission frees its slot only once that count is zero.
- an error the GPU loop does not catch ends its thread and nothing else, and everything waiting on it, a load included, waits forever.
  Patched here: install_gpu_tracking ends the server.
- the chat-completions handler compacts a conversation unless the request sends `context_management: []`: it re-renders and preprocesses the request to count it, clamps max_tokens to the context left, and past the context limit replaces the conversation's head with a model-written summary where it would otherwise refuse the request.
  Patched here: chat_turns.install_chat_turns has the handler never compact, and refuses a request that asks it to.
- Gemma 4: an image prompt prefills unchunked, with prompt × prompt masks and the image overlay on every layer and past the sliding window; a prompt's last chunk is whatever is left, and a full-attention layer (head size 512) materializes the whole score table of a chunk under 1,024 tokens (on GPUs with neural accelerators, under 2,017 at 16 query heads, more at fewer), 8 GiB at 16 query heads and a full context; a request's images encode as one graph, all of them again on a conversation's next turn; every image is resized to fill the processor config's 280-token budget; the checkpoint's chat template is stale, and Google's canonical one renders a tool reply's text and then all of its images; and the reasoning split tries the single-token thinking markers the thinking budget needs ahead of its own pair for the whole channel header, so every returned thought begins with the header's `thought`.
  Patched here: gemma4.py, whose docstring says what each patch does.
- Gemma 4's full-attention layers (head size 512, and in every size but E4B eight query heads to a KV head) decode through mlx's two-pass single-query kernel, where each query head's thread group loads its KV head's keys and values from device memory itself, eight loads of the same bytes, which grow with the keys, so the longer the context, the more of each decode step they take.
  Patched here: shared_kv_attention.install_shared_kv_attention reads those steps through mlx's own computation with each KV head's rows loaded once, the same output bit for bit, checked against mlx's call before each Gemma 4 load; where the check finds a difference the server serves through mlx's kernel and its log says so.
- a request can opt into a resumable stream (`resumable`, `continuation`, `continue_final_message`), whose generation answers a session object instead of the request's own queue and can stay suspended in the GPU loop, its cache resident, after the response ends; and into messages the handler adds around the conversation (`transient_context`, `tool_result_context`), which the count (count.py) does not render; and into running the model across distributed workers (`distributed`), which upstream answers with a 503 only once the request has waited its turn.
  Refused here: ServedOnlyMiddleware answers a request that sets any of the six with a 400.
- a turn carrying a tool-call region whose calls the parser cannot read fails the whole response.
  Patched here: tool_calls.install_tool_calls reads a call one known repair away from readable, and leaves any other unreadable call's turn as its text.
- a request naming another model makes the handler itself swap to it, and what that leaves behind is the last model's: it goes on without a GPU thread that has not ended in 10 seconds, which still holds the last model's weights, the structured-output tokenizer is cached by its Python id, which a later model's tokenizer can have reused, and the settings and patches stay the last model's.
  Done here instead: LoadedModel swaps before the request reaches the handler, loading only once the last model's memory is back and everything kept for it is cleared.
- with a draft model loaded (speculative decoding), a request's logits processors reach only its first generated token, so the presence penalty is dropped without an error, and structured output is refused. The server configures no draft model.
"""

import ctypes
import functools
import gc
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import sysconfig
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from locus.evidence.refusal import Refused

from . import lifecycle, paths, require_extra
from .held_turns import LEASE_HEADER, RELEASE_ROUTE
from .image_features import KeptFeatures

# The bundled server's own settings, the same for every model it serves.
SERVER_ENV = {
    # Thinking is the chat template's default, since analysis always thinks (each card's sampling is
    # its vendor's thinking-mode recommendation); a request can turn it off.
    "MLX_VLM_ENABLE_THINKING": "1",
    # Upstream abandons a generation after 600 s without a token, and a long prefill can take longer.
    # The longest a prefill may run is also the longest a held conversation's reservation lasts
    # (held_turns.Held.seconds).
    "MLX_VLM_TOKEN_QUEUE_TIMEOUT": "3600",
    # Upstream's prompt cache stays off: it serves neither model's turns (held_turns.py says why),
    # and for a cache with sliding-window or recurrent layers, as both models' have, its
    # whole-prompt copies come to roughly three of the prompt's KV where an uncached server
    # holds one.
    "APC_ENABLED": "0",
    # Upstream's default prefill chunk, stated so it holds; a Gemma 4 load raises it where the
    # model's query heads need a longer chunk to keep its scores out of memory (gemma4.prefill_step).
    "PREFILL_STEP_SIZE": "2048",
}


THINKING_MARKERS = ("MLX_VLM_THINKING_START_TOKEN", "MLX_VLM_THINKING_END_TOKEN")


# The card owns which repo the server loads (`model`), its family, the context it holds (`context_tokens` → MAX_KV_SIZE), and the model's thinking markers when they aren't upstream's (`thinking_markers`). The server reads no card: each chat request carries what its own card says (carried), and is served on exactly that, whatever happens to a card in between. What counts the request and what serves it are its client's runtime and the server's, which are the same or the request is refused (runtime).
def serving_env(card) -> dict[str, str]:
    """The environment the bundled server serves `card` (a cards.LocalCard) under, over what it inherits: the server's own settings (SERVER_ENV), the card's context as MAX_KV_SIZE, and the card's thinking markers when it declares them. The server loads the model under it, and the count (count.py) runs upstream under it, so both read the same settings."""
    env = {**SERVER_ENV, "MAX_KV_SIZE": str(card.context_tokens)}
    if card.thinking_markers is not None:
        env.update(zip(THINKING_MARKERS, card.thinking_markers, strict=True))
    return env


def settings(card) -> dict:
    """Everything but its name that `card`'s model is loaded on: its family and its serving env."""
    return {"family": card.family, "env": serving_env(card)}


# The headers every chat request carries its settings, and its client's runtime, in.
SETTINGS_HEADER = "x-locus-settings"
RUNTIME_HEADER = "x-locus-runtime"

# What a request refused for its runtime is told to do.
RESTART = "stop it (analysis/scripts/stop-server.sh), and the next run starts one on the deployment as it is now"


def carried(card) -> dict[str, str]:
    """The headers a chat request for `card`'s model is sent with."""
    return {
        SETTINGS_HEADER: json.dumps(settings(card)),
        RUNTIME_HEADER: loaded_runtime(),
    }


@functools.cache
def loaded_runtime() -> str:
    """This process's runtime as the disk held it when the process first sent a request (runtime), kept for the process's life: an update on disk after that does not change the code it has loaded, so a process running across an update and a restart of the server is not taken for one the new server serves."""
    return runtime()


def runtime() -> str:
    """What a request is counted and served by, read from this process's disk: Python's version, every package installed in its environment, with its version, Locus's own source, and the Hugging Face cache models are read from. A request is counted by its client and served by its deployment's server, which goes on importing as it serves (each model's code at its first load, among much else), so once the deployment changes under a running server (an update, a package installed), the client and the server would count and serve a request differently, and the server refuses it instead (ServedOnlyMiddleware, AdmissionMiddleware)."""
    import locus
    from huggingface_hub import constants

    digest = hashlib.sha256(f"{sys.version}\n{constants.HF_HUB_CACHE}\n".encode())
    packages = Path(sysconfig.get_path("purelib"))
    for info in sorted(packages.glob("*.dist-info")):
        digest.update(f"{info.name}\n".encode())
    sources = [
        (str(source.relative_to(root)), source)
        for root in map(Path, locus.__path__)
        for source in root.rglob("*.py")
    ]
    for name, source in sorted(sources):
        digest.update(f"{name}\n".encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def carried_settings(scope) -> dict | None:
    """The settings a chat request carries, or None when they are not settings this server serves under: a family it patches, and its own SERVER_ENV with a context and, at most, the thinking markers. A client whose SERVER_ENV differs counts its requests under settings this server's patches are not for, and nothing else in the process's environment is a request's to set."""
    try:
        sent = json.loads(dict(scope["headers"]).get(SETTINGS_HEADER.encode(), b""))
        family, env = sent["family"], sent["env"]
        cards = {
            name: str(env[name])
            for name in ("MAX_KV_SIZE", *THINKING_MARKERS)
            if name in env
        }
    except (ValueError, TypeError, KeyError):
        return None
    if (
        family not in list(FAMILY_PATCHES)
        or sent != {"family": family, "env": {**SERVER_ENV, **cards}}
        or not re.fullmatch("[1-9][0-9]{0,8}", cards.get("MAX_KV_SIZE", ""))
        or not all(value.isprintable() for value in cards.values())
    ):
        return None
    return sent


# The routes this server answers, each at the paths upstream serves it on: chat completions, which
# reaches upstream's GPU generator (runtime.response_generator.generate) and so passes admission
# and is what the memory telemetry brackets, /health, and the release of a held conversation's
# lease (AdmissionMiddleware), which is this server's own. Every other route is refused
# (ServedOnlyMiddleware).
GENERATING_ROUTES = frozenset({"/v1/chat/completions", "/chat/completions"})
SERVED_ROUTES = GENERATING_ROUTES | {"/health", RELEASE_ROUTE}

# Where a chat request's scope carries the model it names and that model's settings.
MODEL = "locus.model"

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
    "serves its models on this machine"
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


def roll_own_log() -> None:
    """Roll the serve log once the server has filled it, or go over to the new one when the last was full as this server started (lifecycle.claim). Everything the server says goes to the file its starter opened (lifecycle._start), some of it past Python's streams, so the new file takes over the process's descriptors. A roll that fails is said in the log and tried again after the next request, whose answer does not depend on it."""
    if os.fstat(2).st_size < paths.LOG_MAX_BYTES:
        return
    try:
        paths.roll_if_full(paths.serve_log())
        new = os.open(paths.serve_log(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    except OSError:
        logger.exception("the serve log did not roll")
        return
    os.dup2(new, 1)
    os.dup2(new, 2)
    os.close(new)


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
    """The server answers only the requests Locus's own clients make: each chat request carries its settings (carried), and only the routes those clients use are served (SERVED_ROUTES).

    Upstream serves whatever model a chat request names, on its own settings, fetching it from the Hub when it is not on disk. One carrying an adapter path loads the adapter onto the model, so what answers is no longer what the card prices and guards; the routes for other model kinds (embeddings, reranking, audio, image) load theirs beside the resident weights. Its other routes — other protocols, settings, cache and offload control, unload, the list of every model on disk — have no caller here. A chat request can also set fields that opt into upstream behavior admission and the count do not cover (REFUSED_FIELDS, each with why). So every route outside SERVED_ROUTES is refused, websockets included, and a chat request that does not carry its settings and its runtime, carries an adapter path or sets a refused field is refused before it waits in line for admission. The allowlist is the whole rule, so a route a later upstream adds is refused with nothing to update.

    A chat request counted on another runtime than the server started on (runtime, loaded_runtime) is refused before anything else is checked, and told to restart the server: its settings can differ from the ones this server serves under for that reason alone, and a refusal of them would point away from the restart.

    A chat request's body is read whole to check it, then handed on as one message, with the model it names and the settings it carries in its scope, where admission finds what to load (MODEL). A body that is not a JSON object passes through to upstream, whose own validation answers it."""

    def __init__(self, asgi_app, started_on=None):
        self.asgi_app = asgi_app
        # The server's runtime as it started, or None to serve a request counted on any.
        self.started_on = started_on

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.asgi_app(scope, receive, send)
        if scope["type"] != "http" or route(scope) not in SERVED_ROUTES:
            refusal = (
                f"this server serves /v1/chat/completions, with /health and "
                f"{RELEASE_ROUTE} beside it; {scope.get('path', '')} is not served"
            )
            if scope["type"] == "websocket":
                return await send(
                    {"type": "websocket.close", "code": 1008, "reason": refusal}
                )
            return await _send_json(send, 404, {"detail": refusal})
        if not generating(scope):
            return await self.asgi_app(scope, receive, send)
        sent = dict(scope["headers"]).get(RUNTIME_HEADER.encode(), b"").decode()
        if self.started_on is not None and sent and sent != self.started_on:
            return await _send_json(
                send,
                409,
                {
                    "detail": (
                        f"the request was counted on another Python, other packages, "
                        f"Locus code or Hugging Face cache than this server started on: "
                        f"{RESTART}"
                    )
                },
            )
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
            model, settings = request.get("model"), carried_settings(scope)
            refusal = None
            if not isinstance(model, str) or not model:
                refusal = f"it names model {model!r}"
            elif settings is None:
                refusal = (
                    f"it carries no settings this server serves under (the "
                    f"{SETTINGS_HEADER} header of Locus's own clients; `uv run "
                    f"locus-mlx-chat` puts one prompt to a model)"
                )
            elif self.started_on is not None and not sent:
                refusal = (
                    f"it carries no runtime (the {RUNTIME_HEADER} header of Locus's own "
                    f"clients)"
                )
            elif request.get("adapter_path") is not None:
                refusal = (
                    f"it carries adapter_path {request['adapter_path']!r}, and models "
                    f"are served with no adapter"
                )
            else:
                for field, why in REFUSED_FIELDS.items():
                    if request.get(field):
                        refusal = f"it sets {field}, which is refused: {why}"
                        break
            if refusal is not None:
                return await _send_json(
                    send, 400, {"detail": f"the request is refused: {refusal}"}
                )
            scope = {**scope, MODEL: (model, settings)}
        del request
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await self.asgi_app(scope, replay, send)


def footprint() -> int:
    """The bytes macOS charges this process, Metal's buffers and compressed memory included: unlike mlx's own counts, it falls only as the OS takes freed memory back."""
    # rusage_info_v0: a 16-byte uuid, then 64-bit fields, the eighth of them phys_footprint.
    usage = (ctypes.c_uint64 * 12)()
    if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 0, usage) != 0:
        raise OSError("macOS did not say what this process's memory footprint is")
    return usage[9]


# How far the process's footprint may be from where an unload should leave it: more than the rest
# of the process changes by while a model unloads, and less than would matter beside the next one.
FOOTPRINT_SLACK_BYTES = 2**30

# How long an unload may take to give the memory back: many times what the OS takes, so one that
# runs out means something still holds the model, and no longer, since the line waits for it.
UNLOAD_S = 30

EXPECTED_SWAP_SHA256 = {
    "app._unload_model_cache_group": "df44fe51a28b694745e26bf5baaf3734fb7d753c2233a102ecb5fcc4db7eb3b3",
    "app.get_cached_model": "0f017321c472a666ff886cfa12174c9d1ac19d07d04f267829b52fe0d784cef7",
    "app._get_cached_model": "015935858e7716dd82354ca7d4754a1d92cbf6cc99119e033d1b02b05d3d5a8d",
    "ResponseGenerator.stop_and_join": "234d81ace4df4bf1f0ca96753de7f9f4cfb40c181359f4b3ddc5362573228860",
    "ResponseGenerator._run": "346e3ae496a663db5f9d4af37e616e6fa6f9fa5e4b35923cf5c9142060294a6d",
    "structured.build_json_schema_logits_processor": "9cc3977edbd1eb4057d3ad73458ded4766e9464f84d8127f30c8ec3d9c4c479d",
}


class LoadedModel:
    """The one model in memory, and the swap to another.

    The request holding the slot has its model loaded before it goes on (AdmissionMiddleware). The slot frees only once the last of its request's work has ended (Admission), so nothing is using the model a swap unloads. This process never has two models in memory at once: upstream's unload can return while its GPU thread still holds the weights, and the OS takes freed memory back a moment after mlx lets go of it, so the next model loads only once this process's footprint has fallen by what mlx held, or, after a load that failed, is back where it was before that load. Memory that does not come back fails the request, and every later one, until it does.

    A swap leaves nothing of the last model for the next to use. What this server keeps between requests goes: the held conversation, the kept image features, the settings of the last model's card. So does upstream's one cache that outlives a model and could reach another: the tokenizers it builds structured output on, kept by the Python id of the model's own tokenizer, which a later one can be given, and would then be handed the earlier model's vocabulary with no error. Each family's patches are to that family's modules, or pass other models' calls through, so they are all installed at boot and stay (FAMILY_PATCHES)."""

    def __init__(self, kept: KeptFeatures):
        self.kept = kept
        self.loaded: tuple[str, dict] | None = None
        # What the process's footprint must fall to, give or take the slack, before another load.
        self._empty: int | None = None

    @staticmethod
    def verify_upstream() -> None:
        """Refuse the boot unless the upstream functions a swap rests on are the pinned source (patching.py)."""
        import importlib

        from mlx_vlm import structured
        from mlx_vlm.server.generation import ResponseGenerator

        from .patching import expect_source

        upstream = importlib.import_module("mlx_vlm.server.app")
        for name, sha in EXPECTED_SWAP_SHA256.items():
            owner, _, function = name.partition(".")
            holds = {
                "app": upstream,
                "ResponseGenerator": ResponseGenerator,
                "structured": structured,
            }[owner]
            expect_source(
                "model swap",
                name,
                getattr(holds, function),
                sha,
                "A swap rests on the unload ending the GPU thread, which lets go of the "
                "model as it ends, and dropping everything else upstream keeps for it; on "
                "the load keying what it loads by the model, its adapter and the runtime "
                "config, so that the chat handler finds it there; and on the structured-"
                "output tokenizers, kept in _llg_tokenizer_cache, being the one thing kept "
                "past an unload that the next model could be handed — re-verify them "
                "against the installed version, then re-pin "
                "(analysis/src/locus/analysis/mlx/serve.py).",
            )

    def load(self, model: str, settings: dict) -> None:
        """Have `model` loaded on `settings`, swapping when anything else is, or raise Refused with why it is not. Run off the event loop, by the request holding the slot."""
        import importlib

        import mlx.core as mx
        from mlx_vlm import structured

        from . import count, held_turns

        upstream = importlib.import_module("mlx_vlm.server.app")
        if self.loaded == (model, settings):
            return
        if self.loaded is not None:
            held = mx.get_active_memory() + mx.get_cache_memory()
            self._empty = footprint() - held
            self.loaded = None
        upstream._unload_model_cache_group("text_generation")
        count.set_serving_env(settings["env"])
        held_turns.reset(min_suffix=0)
        self.kept.reset(int(settings["env"]["MAX_KV_SIZE"]))
        structured._llg_tokenizer_cache.clear()
        self._wait_until_empty()
        self._empty = footprint()
        began = time.monotonic()
        try:
            if settings["family"] == "gemma4":
                prepare_gemma4(model, settings)
            upstream.get_cached_model(model, None, model_kind="text_generation")
        except Exception as failed:  # noqa: BLE001
            # Only its words are kept: its traceback's frames hold whatever had loaded.
            why = (
                getattr(failed, "detail", None) or f"{type(failed).__name__}: {failed}"
            )
        else:
            self.loaded = (model, settings)
            logger.info(f"{model} loaded in {time.monotonic() - began:.1f}s")
            return
        raise Refused(f"{model} did not load: {why}")

    def _wait_until_empty(self) -> None:
        import mlx.core as mx

        deadline = time.monotonic() + UNLOAD_S
        while True:
            gc.collect()
            mx.clear_cache()
            if self._empty is None:
                return
            over = footprint() - self._empty
            if over <= FOOTPRINT_SLACK_BYTES:
                return
            if time.monotonic() > deadline:
                raise Refused(
                    f"the last model's memory has not all come back: {over / 2**30:.1f} "
                    f"GiB of it is still held {UNLOAD_S}s after its unload, and loading "
                    f"another beside it could leave the machine unrecoverable. Stop the "
                    f"server (analysis/scripts/stop-server.sh); the next run starts another"
                )
            time.sleep(0.1)


# The place in line (Admission.join) of the request whose context this is: asyncio.to_thread runs
# each of a request's threads in a copy of its context.
PLACE: ContextVar = ContextVar("locus_place", default=None)


class Admission:
    """What admission holds: the request being served, the line behind it, and the lease the GPU is reserved for, for /health — and how much of the request's work is still going on off the event loop, which is what the slot waits out before it frees.

    A request can be over, its caller gone or its task cancelled, while work of its own goes on: the GPU loop drops an abandoned request only at its next step (or, if upstream never hears the cancel, at its last token), and a thread started for it runs to its end, or starts only then. So each piece of work that uses or changes the loaded model asks to start and says when it has ended (start_work, end_work): the model's load, upstream's own lookup of it, which would load another in its place, and the generation, until the GPU loop has let go of it (install_gpu_tracking). Once its request is over, work that has not started is refused, and the slot frees as the last that has ends. Both are decided under one lock, and neither waits on the request's task, so however it ends, nothing of one request's runs during another's.

    The line is first come, first served, with one exception: after a request of a lease whose response reached its end and which left the server holding its conversation (held_turns.py), the slot is reserved for that lease's next request for as long as the held conversation's prefills took (held_turns.Held.seconds), and only that lease's requests are admitted until the reservation lapses or the lease is released. Everything but start_work and end_work runs on the event loop alone."""

    def __init__(self):
        from collections import deque

        self._lock = threading.Lock()
        # The place of the request that holds the slot, while it can still start work.
        self._holder = None
        self._working = 0
        # What frees the slot, and the loop to run it on, once no work is left.
        self._free: tuple | None = None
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

        state = {"running": int(self._serving), "waiting": self.waiting}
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

    def leave(self, place, turn, completed: bool) -> None:
        """The request at `place` is over, however it ended: a waiter's place leaves the line, and the slot frees once the last of its holder's work has ended."""
        import asyncio

        if place is not self._holder:
            place.cancel()
            self._line = type(self._line)(e for e in self._line if e[1] is not place)
            return
        with self._lock:
            self._holder = None
            if self._working:
                loop = asyncio.get_running_loop()
                self._free = (loop, lambda: self._freed(turn, completed))
                return
        self._freed(turn, completed)

    def _freed(self, turn, completed: bool) -> None:
        """The slot is free: when the last request's response reached its end and the request left the server holding its conversation (held_turns.reservation), reserve the slot for its lease's next request; then admit the next waiter. A request that failed, or whose caller left before its response ended, earns nothing: no next turn is coming that the reservation would serve."""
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
        self._holder = future
        if self._reserved is not None and self._reserved[0] == lease:
            self._reserved = None
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        future.set_result(True)

    def start_work(self) -> None:
        """Count a piece of work of the request this thread runs for, or raise when that request is over."""
        place = PLACE.get()
        with self._lock:
            if place is None or place is not self._holder:
                raise RuntimeError(
                    "the request this work is for no longer holds the slot"
                )
            self._working += 1

    def end_work(self) -> None:
        with self._lock:
            self._working -= 1
            if self._working or self._free is None:
                return
            (loop, freed), self._free = self._free, None
        # The loop closes only as the process ends, and no request waits for the slot then.
        loop.call_soon_threadsafe(freed)

    @contextmanager
    def work(self):
        self.start_work()
        try:
            yield
        finally:
            self.end_work()


class AdmissionMiddleware:
    """Admission to the generating routes: one request resident at a time, first come first served but for a held conversation's reserved next turn (Admission), the line as long as it is. Once admitted, a request has the model it names loaded (LoadedModel), and when that fails it is answered with why; one whose caller has gone by the time the model is loaded goes no further.

    A request carrying a lease (held_turns.LEASE_HEADER) is a turn of a conversation the server may hold between turns; the turn is set for the handler and the GPU thread to fill, and `POST /locus/release` with `{"lease": ...}` ends the lease. A request holds the slot from admission until its response is done, whatever ended it, and the last of its work has ended (Admission) — a caller that disconnects ends its response while the GPU loop is still prefilling or decoding for it. One resident request is the whole memory policy: the machine holds the weights, one cache, and one prefill's working set, never a batch, and whether that fits under the dial is not projectable from the request — memory is a function of upstream's forward pass over the request's exact shape, not of its token count: text and image tokens cost differently, the encoder's transient tracks pixels, and the allocator rounds on top, so a peak is fixed for a given shape and this pin but not linear in any count, not in any config, and not recoverable from other requests' peaks — so nothing is refused for memory; Metal fails a request that does not fit, and the cut is made after the fact. It is also the whole throughput policy on this backend: a prefill saturates the GPU and starves every decode sharing it, and a batched decode over rows padded to the longest reads more cache per step than it saves in weights, so a second resident request costs more than it returns. The line behind the slot is as long as it is — a waiting caller holds its own request body in this process's heap and nothing else (the body is read off the socket while it waits, which is how its disconnect is seen, and a caller that disconnects leaves the line) — and /health says how long."""

    def __init__(self, asgi_app, admission, loaded: LoadedModel, started_on=None):
        self.asgi_app = asgi_app
        self.admission = admission
        self.loaded = loaded
        # The server's runtime as it started, or None to serve on any.
        self.started_on = started_on

    def unlike(self) -> str | None:
        """Why the runtime a request would be served on is no longer the one the server started on, which its request was counted on (ServedOnlyMiddleware), or None when it is (runtime). Asked once the request holds the slot, just before serving it imports what it needs."""
        if self.started_on is None or runtime() == self.started_on:
            return None
        return (
            f"this server's Python, packages, Locus code or Hugging Face cache have "
            f"changed since it started: {RESTART}"
        )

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

        # A waiter's socket is watched for disconnect, until its model is loaded, and a
        # disconnected waiter goes no further: a prefill for a dead socket is minutes of GPU
        # the line behind it pays for. What the watch read off the socket meanwhile (the
        # request body) is replayed to the app, which sees the request whole.
        buffered: list = []
        gone = asyncio.Event()

        async def watch():
            while True:
                message = await receive()
                buffered.append(message)
                if message["type"] == "http.disconnect":
                    gone.set()
                    return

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

        def load(model, settings) -> str | None:
            """Why the model did not load, or None once it has."""
            with self.admission.work():
                try:
                    self.loaded.load(model, settings)
                except Refused as why:
                    return str(why)

        unloaded = unlike = None
        place = self.admission.join(lease)
        PLACE.set(place)
        watcher = asyncio.create_task(watch())
        left = asyncio.create_task(gone.wait())
        try:
            await asyncio.wait({place, left}, return_when=asyncio.FIRST_COMPLETED)
            if not gone.is_set():
                unlike = self.unlike()
            if not gone.is_set() and unlike is None and MODEL in scope:
                unloaded = await asyncio.to_thread(load, *scope[MODEL])
            if not gone.is_set() and unlike is None and unloaded is None:
                left.cancel()
                watcher.cancel()
                await asyncio.gather(left, watcher, return_exceptions=True)
                return await self.asgi_app(scope, replay, sending)
        finally:
            # First, and without waiting on anything, so every way out leaves admission, the
            # request's own task being cancelled among them.
            self.admission.leave(place, turn, completed)
            left.cancel()
            watcher.cancel()
        if unlike is not None:
            logger.error(unlike)
            await _send_json(send, 409, {"detail": unlike})
        if unloaded is not None:
            logger.error(unloaded)
            await _send_json(send, 503, {"detail": unloaded})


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
            try:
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
            finally:
                mx.clear_cache()
                roll_own_log()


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
    """Record each request's rendered prompt — the exact templated string upstream hands the tokenizer — to one file (paths.rendered_prompt), latest request winning. Upstream exposes the rendering nowhere (its response and debug log carry only counts), and the rendering is the one place image placement is checkable against the wire, so the server writes it where the integration suite and a reader can open it."""
    from mlx_vlm.server import openai as server_openai

    render = server_openai.apply_chat_template

    def recording(*args, **kwargs):
        rendered = render(*args, **kwargs)
        if isinstance(rendered, str):
            paths.rendered_prompt().write_text(rendered)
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
    "ResponseGenerator.generate": "4ddec0ba533d65411dce2f625a5aa22a822d1bd9c056459cb5646587b0a72496",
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
    """Count upstream's part of a request's work (Admission), so admission frees its slot only once upstream is done with the request: its lookup of the model, and the generation, until the GPU loop has dropped it. And end the server when that loop dies, since nothing it held would ever be dropped.

    ResponseGenerator.generate runs on a worker thread the caller's handler awaits: it preprocesses the request (tokenizing, loading and resizing images — seconds for a large image set), builds one QueuedGenerationRequest, and hands it to the GPU loop's queue; the loop answers a request that carries no session on the request's own rqueue and ends every such request it took with a terminal message — None when it finishes or is cancelled (sent after the request is out of its batch), an exception when starting or stepping it fails. A caller that disconnects while generate is still preprocessing ends its response at once, but the worker thread runs on and queues the request anyway. So a request is counted from the moment generate starts, which it does only while its request holds the slot, until the first terminal message put on its rqueue — or until generate raises before building one, which queues nothing. The handler's call to get_cached_model, on a worker thread too, would unload the model of whichever request was being served if it ran late, so it runs only while its request holds the slot.

    What the loop does not catch ends its thread with no terminal message to anyone, and, while it loads a model, with nothing to end the load's wait. The process ends at once instead, before the thread's own cleanup: every caller's connection breaks, and the next request or run starts another server (lifecycle.up). A loop that hangs rather than dies is not noticed. A request with a session is answered on the session instead, and the loop can suspend it with no terminal message at all; only a resumable stream carries one — upstream's continuation middleware decides which request fields make a stream resumable, and its start_generation gives such a stream its session — and ServedOnlyMiddleware refuses those fields (REFUSED_FIELDS). Every path to those messages and to a session lives in the pinned functions, so the count is keyed to their exact source and the server refuses to boot on drift (patching.py owns the policy)."""
    from mlx_vlm.server import continuation, generation
    from mlx_vlm.server import openai as server_openai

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
                    admission.end_work()

            self.rqueue.put = tracking

    generate = generation.ResponseGenerator.generate

    def tracked_generate(self, *args, **kwargs):
        built.request = False
        admission.start_work()
        try:
            return generate(self, *args, **kwargs)
        except BaseException:
            if not built.request:
                admission.end_work()
            raise

    get_cached_model = server_openai.get_cached_model

    def tracked_get(*args, **kwargs):
        with admission.work():
            return get_cached_model(*args, **kwargs)

    run = generation.ResponseGenerator._run_impl

    def running(self):
        try:
            return run(self)
        except BaseException:  # noqa: BLE001
            try:
                logger.critical("the GPU thread died: exiting", exc_info=True)
            finally:
                os._exit(1)

    generation.QueuedGenerationRequest = TrackedRequest
    generation.ResponseGenerator.generate = tracked_generate
    generation.ResponseGenerator._run_impl = running
    # The name the chat handler calls, whose source chat_turns.py pins.
    server_openai.get_cached_model = tracked_get


def install_qwen3(kept: KeptFeatures) -> None:
    """Qwen's own patches: each image encoded alone and kept, and its attention through mlx's fused kernel."""
    from .fused_attention import install_fused_attention
    from .image_features import install_image_features

    install_image_features(kept)
    install_fused_attention()
    logger.info(
        "qwen3 installed: each of a request's images encodes alone and is kept, up to a context of image tokens, so one already encoded is not encoded again, and attention reads every chunk of more than eight tokens through mlx's fused kernel, never materializing the score table"
    )


def install_gemma4(kept: KeptFeatures) -> None:
    """Gemma 4's own patches (gemma4.py), but for those each load of a Gemma 4 model makes (prepare_gemma4)."""
    from .gemma4 import (
        install_image_aligned_prefill,
        install_image_features,
        install_image_scatter,
        install_reasoning_markers,
    )

    install_reasoning_markers()
    install_image_features(kept)
    install_image_scatter()
    install_image_aligned_prefill()
    logger.info(
        "gemma4 installed: each of a request's images encodes alone and is kept, up to a context of image tokens, their features are placed in the prompt by a scatter, an image prompt prefills in chunks ending at image boundaries with the image overlay on the sliding layers within their window, and returned thinking has no channel header"
    )


def prepare_gemma4(model: str, settings: dict) -> None:
    """What a load of the Gemma 4 model `model` needs first. The processor contract needs the canonical chat template, so a deployment that never serves Gemma 4 never fetches it. The prefill step is the model's own: no chunk is shorter than the step, and it is high enough for the model's query heads that every chunk keeps its scores out of memory (gemma4.py); a held conversation's turn prefills at least that much. The shared-KV check, up to the model's context, allocates gigabytes, so it runs while no model is loaded."""
    from . import held_turns
    from .gemma4 import install_processor_contract, prefill_step
    from .shared_kv_attention import install_shared_kv_attention

    install_processor_contract()
    step = prefill_step(model, int(settings["env"]["PREFILL_STEP_SIZE"]))
    os.environ["PREFILL_STEP_SIZE"] = str(step)
    held_turns.reset(min_suffix=step)
    logger.info(
        f"{model}: prefill step {step} tokens, for its query heads; images encode at the size they are sent, and the canonical chat template renders with a system message's parts joined, a replayed thought closed at its last character, an assistant message's text before its tool calls and a tool reply's parts in the order sent"
    )
    context_tokens = int(settings["env"]["MAX_KV_SIZE"])
    difference = install_shared_kv_attention(context_tokens)
    if difference is None:
        logger.info(
            f"shared-KV attention installed: a decode step reads Gemma 4's full-attention layers with each KV head's keys and values loaded once for its query heads, bit for bit mlx's own output on this GPU at every key count checked up to {context_tokens}"
        )
    else:
        logger.warning(
            f"shared-KV attention not installed, so every decode step reads Gemma 4's full-attention layers through mlx's own kernel, which loads each KV head's keys and values once for every query head that reads them: {difference} (shared_kv_attention.py)"
        )


# Each supported family's own patches, all installed at boot whichever models are served. A card of
# any other family is refused when the roster is read (cards.Family), and a request by its settings
# (carried_settings).
FAMILY_PATCHES = {"qwen3": install_qwen3, "gemma4": install_gemma4}


def main() -> None:
    """The server's entry point, which lifecycle.py starts: a refusal from anywhere below ends the boot with its message as the exit message."""
    try:
        _boot()
    except Refused as refusal:
        raise SystemExit(str(refusal)) from None


def _boot() -> None:
    install_log_handler()
    # Before anything else: the process that loses the account's one server goes no further, and
    # all the time the boot takes, mlx's import included, is time macOS has to take back a dead
    # server's memory (lifecycle.py).
    lifecycle.claim()
    # Before anything is imported from it.
    started_on = runtime()
    require_extra("mlx.core", "mlx_vlm", "uvicorn", "pillow_heif")

    cap = _wired_cap_bytes()
    import mlx.core as mx

    # mlx names this sysctl as the system limit its wired limit must stay under.
    mx.set_wired_limit(cap)
    mx.set_memory_limit(cap)

    from .telemetry import memory_snapshot

    logger.info(
        f"Wired and memory limits set to {cap // 2**20} MB (the iogpu.wired_limit_mb sysctl — the operator's dial). The wired limit keeps up to that many bytes resident (mlx.core.set_wired_limit). The memory limit matches it so the allocator reclaims its own cache at the dial instead of growing past it toward MLX's default of 1.5x the device's recommended working set; past the limit MLX keeps allocating while the machine still has RAM or swap and raises when it has neither (mlx.core.set_memory_limit)."
    )
    logger.info(f"Boot memory snapshot: {memory_snapshot()}")

    from .held_turns import install_held_turns, verify_upstream

    # First: the held conversation and the swap rest on functions the patches replace, so their
    # upstream source is verified before anything does.
    verify_upstream()
    LoadedModel.verify_upstream()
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

    # After the presence penalty, which verifies the PromptProcessingBatch.__init__ that Gemma 4's
    # patch wraps. Nothing is kept until a load sets the bound (LoadedModel).
    kept = KeptFeatures(0)
    for install in FAMILY_PATCHES.values():
        install(kept)

    admission = Admission()
    install_gpu_tracking(admission)
    # After every other patch, over the request class, the batch constructor and the prefill step
    # as they leave them.
    install_held_turns()
    logger.info(
        "held turns installed: a leased conversation's cache is held between its turns, a later turn prefilling only what it adds, and the GPU is reserved for its next turn for as long as its prefills took"
    )
    loaded = LoadedModel(kept)
    app.add_middleware(HealthMemoryMiddleware, admission=admission)
    app.add_middleware(TelemetryMiddleware)
    app.add_middleware(
        AdmissionMiddleware, admission=admission, loaded=loaded, started_on=started_on
    )
    app.add_middleware(ServedOnlyMiddleware, started_on=started_on)

    import uvicorn

    logger.info(
        f"serving Locus's requests via upstream mlx_vlm.server on {paths.socket_path()} (pid {os.getpid()})"
    )
    roll_own_log()
    uvicorn.run(app, uds=str(paths.socket_path()))
