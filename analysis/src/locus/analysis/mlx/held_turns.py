"""A conversation's cache held on the server between its turns, so a later turn prefills only what it adds.

An analysis is one conversation over several requests: turn 1, then a pull turn or a repair turn that sends the same conversation with more at its end. Upstream builds every request's cache from nothing, so each turn prefills the whole conversation again. Upstream's own prefix cache serves neither model's turns: it restores part of a stored prompt only when every layer's cache is plain KV, so for Gemma's sliding-window layers and Qwen's recurrent layers it keeps and restores whole-prompt copies, and it restores only a prefix that leaves a text-only suffix, which a pull turn never does.

**The lease.** A client that will send a conversation in several turns names it with a lease id on each request (the `x-locus-lease` header) and releases it when the conversation ends (`POST /locus/release`). After one of its requests runs to the end of its response, the server keeps that request's cache and reserves the GPU for the lease's next turn: admission (serve.AdmissionMiddleware) admits only that lease's requests for as long as the server's prefills spent building the held cache, never longer than a prefill may run at all (Held.seconds). That time is what the held cache saves the next turn; past it, the reservation lapses, the line moves on, and the cache stays only until another request is admitted. A client that never comes back costs the line at most that time, a release ends the reservation at once, and one conversation at most is held: a request of another lease, or a swap to another model, drops it before its embed step, so no request's peak ever carries a second conversation's cache, as large as a whole context's, on top of its own.

**What is held.** A request's cache is the prompt's state plus what it generated, and the next turn's prompt shares the conversation as it was sent, never the generation prompt the template appended or the reply as generated (the next render writes the reply in its own form: Gemma's template drops the newlines between a text and a tool call, and renders the generation prompt after a tool reply differently once a reply follows it). So the held conversation ends where this request's prompt ends less its generation prompt: the conversation rendered without one, whose tokens the prompt's must end with. The full-attention layers' plain KV is trimmed back to a held point by cutting its length. A sliding-window layer has overwritten what lay outside its window and a recurrent layer holds one state, so neither can be cut back: their state is snapshotted during the prefill at each held point, the prefill ending a chunk there — a sliding layer's as the window the next chunk reads, a recurrent layer's whole. The points are the conversation's end and, where the family requires each prefill of a held conversation to run at least a minimum (Gemma's prefill step: a full-attention chunk shorter than that materializes its score table against the whole context), the latest point at least that far before the end and outside every image; a turn restores at the latest held point that leaves it the minimum, so every chunk it prefills is a full step.

**Reuse is exact and keyed by content.** A turn is restored only when the lease matches, the new prompt's tokens begin with the held conversation's tokens up to the point restored, and its images begin with the held conversation's images, key for key (image_features.image_key, a hash of everything an image's encode reads): an image's token ids are its placeholder repeated, the same for any image of its size, so the tokens alone cannot tell two images apart. Video and audio are not keyed, so a request carrying either is never held. A request of another lease, or of none, drops the held cache before its embed step, and so does a swap to another model; a turn of the lease that does not match drops it once its images are keyed; either prefills cold. The restored turn prefills the rest through upstream's own warm-start path (a PromptProcessingBatch handed the cache and the suffix, the path upstream's prefix cache takes), with every sequence-aligned input sliced as upstream slices it, and the caches at the restore point are those a cold prefill ending a chunk there holds; with the same chunk boundaries the computation is the cold one's. A request prefilled cold ends its chunks elsewhere, so the same request served restored and served cold agree to float rounding, not bit for bit, and a decode at a near-tie can take a different token: which one an analysis's turn gets depends on whether its conversation was still held.

The server admits one request at a time (serve.AdmissionMiddleware), so one request is resident on the GPU thread at a time, and the turn it belongs to is module state. Every upstream source this rests on is pinned; on drift the server refuses to boot (patching.py).
"""

import logging
import threading
import time
import weakref
from contextvars import ContextVar
from dataclasses import dataclass, field

logger = logging.getLogger("locus.analysis.mlx.held_turns")

LEASE_HEADER = "x-locus-lease"
RELEASE_ROUTE = "/locus/release"

EXPECTED_SHA256 = {
    "BatchGenerator._build_mixed_prompt_batch": "5e87f91fa999c8069fdedc9b7976b70f5760744cea35c37e8df827f5ed87411d",
    "BatchGenerator._prefill_step": "a26d2e8cd97ed0bfa5c07479c73b01f3da3718fd5a89a632e399f0df9ecfde75",
    "BatchGenerator._advance_prompt_batch": "2d9a3939c27efb8f72c0e1a23c41d6ebbad1752dca78c80a0331d568a5fe55fd",
    "PromptProcessingBatch.__init__": "7ff5403e3d4852a0ef0021f0ea6050755bf73e7d4143478e6c7c8f1e885526fa",
    "PromptProcessingBatch.prompt_step": "5ad9715dbba6bf117db967a1c8fddfb2f5159f79c10f8287deea0072eb656f42",
    "PromptProcessingBatch.needs_processing": "6685a2796ae38f3b78b9f96812d935846f54618d46ee3126be3ae9740a856e9f",
    "PromptProcessingBatch._next_apc_checkpoint_column": "e00d5ccfc82e0fe8161d7f23d4fac4beaa9cec4dd57269386a25d1cd8e9d2c08",
    "PromptProcessingBatch.generate": "b83bcedbc806108884b94af4056f190a9984791cf75d713e8eb8778b88c07760",
    "GenerationBatch.filter": "fa446fc00888a747bb5eff74ca474a1347a0edf139b0203d069dc07677cf079f",
    "PromptProcessingBatch.remove": "beb1961544eece5763894e55ac6a6f2e20bec77281902c3a560675eb4c157c4e",
    "BatchGenerator.remove": "9284dcd0516728466ce1902e7d56f8ffaf9e7c66e05a9a08d12a90e3716bbf4f",
    "BatchGenerator._extend_generation_batch": "a9b6a69780aa3d49bd723bfcf90a380aa4756d1cc60376048e6c6155fb5c1d95",
    "_merge_prefill_prompt_kwargs": "f3630e4a8fcd3c90f883d7fae5a791cb5fd8bc7e2fe7e4c021e7ee431d65a8f7",
    "ResponseGenerator.generate": "4ddec0ba533d65411dce2f625a5aa22a822d1bd9c056459cb5646587b0a72496",
    "ResponseGenerator._start_batch_request": "82232d7075681c260b840f12794e3f2f9aa733e6e8cba98bd81747976afdb270",
    "KVCache.update_and_fetch": "9cf2722ab3a6f71dba0e66bfb4f290b9611c740fa7958e84f61a616056d3df5b",
    "KVCache.trim": "8e020b3f950f96a9c9ec66502e8bb744764de418d527a7c8616cff80433dcb79",
    "RotatingKVCache.update_and_fetch": "ed32230c3e25c2069d2de1e0a0c6080eed12146f2fd17a81f494329e7d96249c",
    "RotatingKVCache._update_concat": "c6c2f77502e1d00255dabc557222162df41d5db9d504ee2272fe6e73a98cf2ad",
    "RotatingKVCache._update_in_place": "c35f2b94adeaab86e18e106a9a4873d10095a142cb1328d1171f3a262ff41a15",
    "RotatingKVCache._temporal_order": "0581f6130e8af66b9147164b0d3fa7c9c15024b9ce05d07da40a94a69a660549",
    "RotatingKVCache._trim": "efb538060684a5cf21c3e1910851f7d198bd8a6ffa3f0d9c0a5999108ec2c5f3",
    "RotatingKVCache.prefix_cache_restore": "7f400f5095d80f40b68876b6cc395db7a3b06f368032bd093d1a183d67d602ff",
    "ArraysCache.prefix_cache_snapshot": "c91041eb2474e9228cf58c523fd31f734803775c4ca26771e4dc6ec2fd493eeb",
    "ArraysCache.prefix_cache_restore": "66269854cd7e03c70c38a0155befe17424677370d50c59b3e2b600b9c6a798a8",
    "prompt_utils.apply_chat_template": "5eee3cf69caf915035df528f75150005fb0ae50e5cbe6c4225c3460a3966f8d8",
}

OWES = (
    "The held conversation rests on: the chat handler rendering the prompt through the server "
    "module's apply_chat_template with the generation prompt appended, and generate building one "
    "QueuedGenerationRequest on the caller's thread from that prompt; _start_batch_request "
    "inserting the request's full token ids with the embed step's full-length kwargs; the batch "
    "generator handing a single admitted sequence to _build_mixed_prompt_batch, adopting a batch "
    "it returns and otherwise building a cold PromptProcessingBatch, whose constructor takes a "
    "warm cache with the suffix and its embeddings, sets the token context from the ids it is "
    "given, and makes no cache of its own when handed one; prompt_step ending a chunk at the "
    "column _next_apc_checkpoint_column names and generate handing the batch's cache objects to "
    "the generation batch, which releases them by clearing its list, as removing a cancelled "
    "request's only row does in prefill and in decode (BatchGenerator.remove), never filtering "
    "the cache objects themselves; a generation batch adopted whole when the generator holds "
    "none (_extend_generation_batch); a plain KVCache written at "
    "its offset, so trimming its offset cuts it back; a RotatingKVCache's multi-token update "
    "putting it in temporal order (_temporal_order) and keeping its last max_size - 1 entries "
    "(_trim) before appending, and restored through prefix_cache_restore; an ArraysCache "
    "snapshotted and restored whole through prefix_cache_snapshot/prefix_cache_restore, every "
    "write to a sliding cache either replacing its arrays or writing into them in place, and "
    "mlx copying an array's buffer on a write while another array shares it — re-verify those "
    "against the installed version, then re-pin "
    "(analysis/src/locus/analysis/mlx/held_turns.py)."
)

# The turn the request being handled belongs to: set by admission from the lease header, filled
# by the chat handler's render (the conversation without its generation prompt) and by generate
# (the generation prompt's tokens), and carried onto the queued request for the GPU thread.
TURN: ContextVar["Turn | None"] = ContextVar("locus_turn", default=None)


@dataclass
class Point:
    """A held point: the snapshot of every layer that cannot be cut back (None for a plain-KV layer, which is trimmed), and the seconds the conversation's prefills spent reaching it: a restored turn's own prefill added to the seconds of the point it restored from."""

    states: list
    seconds: float


@dataclass(eq=False)
class Turn:
    """One request of a leased conversation, from admission to its last token."""

    lease: str
    # Its lease was released while it was in flight, so nothing is held from it.
    released: bool = False
    conversation: str | None = None
    generation_tokens: list[int] | None = None
    # Set on the GPU thread.
    ids: list[int] | None = None
    image_keys: list[bytes] | None = None
    end: int | None = None
    start: int = 0
    seconds_at_start: float = 0.0
    kept: dict = field(default_factory=dict)
    boundaries: list[int] = field(default_factory=list)
    points: dict = field(default_factory=dict)
    batch: object = None
    caches: list | None = None
    started: float = 0.0

    def __post_init__(self):
        with _lock:
            _in_flight.add(self)


@dataclass
class Held:
    """The one held conversation: its lease, its tokens up to its end, the key of each of its images in order, the caches its last request left (plain-KV layers carry generated tokens past the end, cut back on restore), its held points, and the turn that left it."""

    lease: str
    ids: list[int]
    image_keys: list[bytes]
    caches: list
    points: dict
    turn: Turn
    # Its bytes, measured on the GPU thread as it is held (nbytes), so /health reads a number
    # rather than building arrays off that thread.
    size: int = 0

    @property
    def end(self) -> int:
        return len(self.ids)

    @property
    def seconds(self) -> float:
        """The reservation the lease earns: the seconds the conversation's prefills spent reaching its end, never more than the longest a prefill may run here — upstream abandons a generation that goes that long without a token (serve.SERVER_ENV's MLX_VLM_TOKEN_QUEUE_TIMEOUT), so a measurement past it, inflated by whatever slowed those prefills, prices work the server would not finish."""
        from .serve import SERVER_ENV

        return min(
            self.points[self.end].seconds,
            float(SERVER_ENV["MLX_VLM_TOKEN_QUEUE_TIMEOUT"]),
        )

    def nbytes(self) -> int:
        from mlx.utils import tree_flatten

        arrays = [c.state for c in self.caches] + [
            p.states for p in self.points.values()
        ]
        return sum(a.nbytes for _, a in tree_flatten(arrays) if hasattr(a, "nbytes"))


_lock = threading.Lock()
_held: Held | None = None
# Every turn still referenced: waiting, running, the last one upstream's loop keeps bound, and the
# one that left the held conversation.
_in_flight: "weakref.WeakSet[Turn]" = weakref.WeakSet()
# The turn of the request resident on the GPU thread, or None for a request with no lease.
_current: Turn | None = None
# Each held prefill of the loaded model runs at least this many tokens (reset).
_min_suffix = 0


def summary() -> dict | None:
    """The held conversation for /health: its lease, tokens, held points and bytes, or None."""
    with _lock:
        held = _held
    if held is None:
        return None
    return {
        "lease": held.lease,
        "tokens": held.end,
        "points": sorted(held.points),
        "reservation_seconds": round(held.seconds, 1),
        "gib": round(held.size / 2**30, 2),
    }


def reservation(turn: Turn | None) -> float:
    """The seconds the lease's next turn is reserved for after `turn`: what the conversation it left the server holding earns (Held.seconds), or 0 when it left none — a request that never reached the GPU, or failed there, leaves the server holding nothing of its own, whatever an earlier turn left."""
    with _lock:
        if turn is None or _held is None or _held.turn is not turn:
            return 0.0
        return _held.seconds


def release(lease: str) -> bool:
    """End the lease: drop its held conversation, if the server holds it, and hand its memory back to the machine — and a request of it still in flight when the release arrives, waiting or running, ends without holding."""
    global _held
    import mlx.core as mx

    with _lock:
        for turn in _in_flight:
            if turn.lease == lease:
                turn.released = True
        if _held is None or _held.lease != lease:
            return False
        held, _held = _held, None
    del held
    mx.clear_cache()
    logger.info(f"lease {lease} released: its held conversation is dropped")
    return True


def reset(min_suffix: int) -> None:
    """Another model is being loaded: drop the held conversation, which was the last one's, and run each held prefill of the new one at least `min_suffix` tokens: for Gemma 4 its prefill step, the shortest chunk its prefill runs (serve.prepare_gemma4), and 0, no minimum, for Qwen, whose attention holds at most eight rows of scores for a chunk of any length (fused_attention.py)."""
    global _min_suffix
    _drop("its model is being unloaded")
    _min_suffix = min_suffix


def _drop(why: str) -> None:
    global _held
    import mlx.core as mx

    with _lock:
        held, _held = _held, None
    if held is not None:
        logger.info(
            f"held conversation of lease {held.lease} ({held.end} tokens) dropped: {why}"
        )
        del held
        mx.clear_cache()


def _detached(tree):
    """The tree with every array a distinct array: a later in-place write into the live cache then copies the buffer it shares with this one, so the snapshot keeps what it held."""
    import mlx.core as mx
    from mlx.utils import tree_map

    return tree_map(lambda x: mx.contiguous(x) if isinstance(x, mx.array) else x, tree)


def _window(c) -> dict:
    """A sliding layer's snapshot as the next prefill chunk reads it: upstream's concatenating update (RotatingKVCache._update_concat) puts the cache in temporal order and keeps its last max_size - 1 keys and values before appending the chunk, so that is all the snapshot keeps — never the chunk that just ran on top of the window. A restored turn's first write is always such a chunk (its prefill runs at least the family's minimum, never one token), and with what it keeps the same it computes what the cold prefill computes."""
    keys, values = c._temporal_order(c.keys), c._temporal_order(c.values)
    cut = keys.shape[2] - c.max_size + 1
    keys, values = c._trim(cut, keys), c._trim(cut, values)
    keep, max_size, offset, _ = c.meta_state
    return {
        "state": _detached((keys, values)),
        "meta_state": (keep, max_size, offset, str(keys.shape[2])),
    }


def _snapshot(caches) -> list:
    from mlx_vlm.models.cache import ArraysCache, KVCache, RotatingKVCache

    states = []
    for c in caches:
        if type(c) is KVCache:
            states.append(None)
        elif type(c) is RotatingKVCache:
            states.append(_window(c))
        elif type(c) is ArraysCache:
            states.append(_detached(c.prefix_cache_snapshot()))
        else:
            raise RuntimeError(
                f"a held conversation cannot cut back or snapshot a {type(c).__name__} layer"
            )
    return states


def _restore(held: Held, at: int, model) -> list:
    """The caches at held point `at`: each plain-KV layer of the held caches cut back to it, every other layer restored from the point's snapshot into a fresh cache."""
    fresh = model.make_cache()
    caches = []
    for live, state, made in zip(
        held.caches, held.points[at].states, fresh, strict=True
    ):
        if state is None:
            live.trim(live.offset - at)
            caches.append(live)
        else:
            made.prefix_cache_restore(_detached(state))
            caches.append(made)
    for c in caches:
        offset = getattr(c, "offset", at)
        if int(offset) != at:
            raise RuntimeError(
                f"held conversation restored at {at} tokens, but a {type(c).__name__} layer is at {offset}"
            )
    return caches


def _restore_point(held: Held, ids: list[int], end: int) -> int | None:
    """The latest held point the new prompt's tokens match up to that leaves the prefill at least the minimum before the new conversation's end."""
    for at in sorted(held.points, reverse=True):
        if end - at >= max(_min_suffix, 1) and ids[:at] == held.ids[:at]:
            return at
    return None


def _image_tokens(prompt_kwargs) -> "object | None":
    import numpy as np

    for key in ("mm_token_type_ids", "token_type_ids"):
        types = prompt_kwargs.get(key)
        if types is not None:
            types = np.array(types)
            vision = (types == 1) | (types == 2)
            return vision[0] if vision.any() else None
    return None


def _boundaries(turn: Turn, prompt_kwargs) -> list[int]:
    """The held points this prefill ends a chunk at, in prompt positions: the conversation's end, and, under a minimum prefill, the latest point at least the minimum before it that no image straddles and that leaves the minimum after the restore point."""
    end, start = turn.end, turn.start
    if end is None or end <= start:
        return []
    points = [end]
    if _min_suffix:
        vision = _image_tokens(prompt_kwargs)
        b = end - _min_suffix
        while (
            vision is not None
            and b > start
            and vision[b - start - 1]
            and vision[b - start]
        ):
            b -= 1
        if b - start >= _min_suffix:
            points.insert(0, b)
    return points


def _kept_points(turn: Turn) -> dict:
    """The points the conversation holds after this turn: its end and, under a minimum prefill, the latest point at least the minimum before it, from this turn's points and those it restored from."""
    points = {**turn.kept, **turn.points}
    keep = {turn.end}
    if _min_suffix:
        earlier = [at for at in points if at <= turn.end - _min_suffix]
        if earlier:
            keep.add(max(earlier))
    return {at: points[at] for at in keep if at in points}


def finished(turn: Turn | None, ok: bool) -> None:
    """The request of `turn` ended — called on the GPU thread before its terminal message is sent, so the conversation is held before admission reads its reservation. It is held when the request ran without error past its conversation's end and its images were all keyed. The turn then lets go of its caches and snapshots: the request object carrying it outlives the request in upstream's loop, so what the turn still referenced would stay resident past a release and into the next request."""
    global _current
    if _current is not turn:
        return
    _current = None
    if turn is None:
        return
    try:
        _hold(turn, ok)
    finally:
        turn.caches, turn.points, turn.kept, turn.batch = None, {}, {}, None


def _hold(turn: Turn, ok: bool) -> None:
    global _held
    if (
        not ok
        or turn.end is None
        or turn.end not in turn.points
        or turn.caches is None
        or turn.image_keys is None
    ):
        logger.info(
            f"lease {turn.lease}: nothing held from this request ("
            + (
                "it failed"
                if not ok
                else "its media were not all keyed: only images are, each by the encode"
                if turn.image_keys is None
                else "it ended before its conversation's end was prefilled"
            )
            + ")"
        )
        return
    held = Held(
        lease=turn.lease,
        ids=turn.ids[: turn.end],
        image_keys=turn.image_keys,
        caches=turn.caches,
        points=_kept_points(turn),
        turn=turn,
    )
    held.size = held.nbytes()
    with _lock:
        if turn.released:
            logger.info(
                f"lease {turn.lease}: released while its request ran; nothing held"
            )
            return
        _held = held
    logger.info(
        f"lease {turn.lease}: holding {held.end} tokens (points {sorted(held.points)}, "
        f"{held.size / 2**30:.2f} GiB); its next turn is reserved for {held.seconds:.1f}s, "
        f"what its prefills took"
    )


def verify_upstream() -> None:
    """Refuse the boot unless every upstream function the held conversation rests on is the pinned source. Run before any patch is installed, since several of these are patched by others first (patching.py owns the policy)."""
    from mlx_vlm import prompt_utils
    from mlx_vlm.generate import ar
    from mlx_vlm.models import cache
    from mlx_vlm.server import generation

    from .patching import expect_source

    pinned = {
        "BatchGenerator._build_mixed_prompt_batch": ar.BatchGenerator._build_mixed_prompt_batch,
        "BatchGenerator._prefill_step": ar.BatchGenerator._prefill_step,
        "BatchGenerator._advance_prompt_batch": ar.BatchGenerator._advance_prompt_batch,
        "PromptProcessingBatch.__init__": ar.PromptProcessingBatch.__init__,
        "PromptProcessingBatch.prompt_step": ar.PromptProcessingBatch.prompt_step,
        "PromptProcessingBatch.needs_processing": ar.PromptProcessingBatch.needs_processing,
        "PromptProcessingBatch._next_apc_checkpoint_column": ar.PromptProcessingBatch._next_apc_checkpoint_column,
        "PromptProcessingBatch.generate": ar.PromptProcessingBatch.generate,
        "GenerationBatch.filter": ar.GenerationBatch.filter,
        "PromptProcessingBatch.remove": ar.PromptProcessingBatch.remove,
        "BatchGenerator.remove": ar.BatchGenerator.remove,
        "BatchGenerator._extend_generation_batch": ar.BatchGenerator._extend_generation_batch,
        "_merge_prefill_prompt_kwargs": ar._merge_prefill_prompt_kwargs,
        "ResponseGenerator.generate": generation.ResponseGenerator.generate,
        "ResponseGenerator._start_batch_request": generation.ResponseGenerator._start_batch_request,
        "KVCache.update_and_fetch": cache.KVCache.update_and_fetch,
        "KVCache.trim": cache.KVCache.trim,
        "RotatingKVCache.update_and_fetch": cache.RotatingKVCache.update_and_fetch,
        "RotatingKVCache._update_concat": cache.RotatingKVCache._update_concat,
        "RotatingKVCache._update_in_place": cache.RotatingKVCache._update_in_place,
        "RotatingKVCache._temporal_order": cache.RotatingKVCache._temporal_order,
        "RotatingKVCache._trim": cache.RotatingKVCache._trim,
        "RotatingKVCache.prefix_cache_restore": cache.RotatingKVCache.prefix_cache_restore,
        "ArraysCache.prefix_cache_snapshot": cache.ArraysCache.prefix_cache_snapshot,
        "ArraysCache.prefix_cache_restore": cache.ArraysCache.prefix_cache_restore,
        "prompt_utils.apply_chat_template": prompt_utils.apply_chat_template,
    }
    for what, fn in pinned.items():
        expect_source("held turns", what, fn, EXPECTED_SHA256[what], OWES)


def install_held_turns() -> None:
    """Hold a leased conversation's cache between its turns. Installed after every other patch, over the functions they leave, its upstream verified first (verify_upstream)."""
    import mlx.core as mx
    from mlx_vlm.generate import ar
    from mlx_vlm.server import generation
    from mlx_vlm.server import openai as server_openai

    from .image_features import last_encode
    from .serve import preprocess_lock

    served_render = server_openai.apply_chat_template

    def rendering(
        processor, config, prompt, add_generation_prompt=True, *args, **kwargs
    ):
        # The conversation renders through the same function the prompt does, first, so the
        # prompt is the last render the server records.
        turn = TURN.get()
        if (
            turn is not None
            and add_generation_prompt
            and not kwargs.get("return_messages")
        ):
            conversation = served_render(
                processor, config, prompt, False, *args, **kwargs
            )
            turn.conversation = conversation if isinstance(conversation, str) else None
        return served_render(
            processor, config, prompt, add_generation_prompt, *args, **kwargs
        )

    server_openai.apply_chat_template = rendering

    generate = generation.ResponseGenerator.generate

    def generating(self, prompt, *args, **kwargs):
        turn = TURN.get()
        if turn is not None:
            turn.generation_tokens = None
            if turn.conversation is not None and prompt.startswith(turn.conversation):
                with preprocess_lock:
                    turn.generation_tokens = self.tokenizer.encode(
                        prompt[len(turn.conversation) :], add_special_tokens=False
                    )
            else:
                logger.info(
                    f"lease {turn.lease}: the prompt does not begin with its conversation as "
                    f"rendered without a generation prompt, so nothing is held from it"
                )
        return generate(self, prompt, *args, **kwargs)

    generation.ResponseGenerator.generate = generating

    queued = generation.QueuedGenerationRequest

    class TurnRequest(queued):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.turn = TURN.get()
            put = self.rqueue.put
            ended = threading.Event()

            def ending(item, *put_args, **put_kwargs):
                if (
                    item is None or isinstance(item, BaseException)
                ) and not ended.is_set():
                    ended.set()
                    finished(self.turn, ok=item is None)
                put(item, *put_args, **put_kwargs)

            self.rqueue.put = ending

    generation.QueuedGenerationRequest = TurnRequest

    start = generation.ResponseGenerator._start_batch_request

    def starting(self, request, *args, **kwargs):
        global _current
        turn = getattr(request, "turn", None)
        with _lock:
            held = _held
        if held is not None and (turn is None or turn.lease != held.lease):
            _drop(
                "the next request admitted belongs to another conversation"
                if turn is not None
                else "the next request admitted holds no lease"
            )
        _current = turn
        if turn is not None:
            turn.ids = turn.end = turn.batch = turn.caches = turn.image_keys = None
            turn.start, turn.seconds_at_start = 0, 0.0
            turn.kept, turn.boundaries, turn.points = {}, [], {}
        started = start(self, request, *args, **kwargs)
        # The embed step has run: every image of the request was encoded or found by its key, in
        # order (image_features.KeptFeatures), unless the encode took a path that keys none. Only
        # images are keyed, so a request carrying video or audio is never held.
        if (
            turn is not None
            and not request.videos
            and not request.audio
            and last_encode["images"] == len(request.images or [])
        ):
            turn.image_keys = list(last_encode["keys"])
        return started

    generation.ResponseGenerator._start_batch_request = starting

    build_mixed = ar.BatchGenerator._build_mixed_prompt_batch

    def building(self, sequences, picks=None):
        global _held
        turn = _current
        if turn is None or len(sequences) != 1:
            return build_mixed(self, sequences, picks)
        uid, ids, max_tokens, prompt_kwargs, processors, criteria = sequences[0]
        ids = list(ids)
        turn.ids = ids
        tail = turn.generation_tokens
        if tail and len(tail) < len(ids) and ids[-len(tail) :] == tail:
            turn.end = len(ids) - len(tail)
        elif tail is not None:
            # A tail of None was logged where the conversation's render failed to match.
            logger.info(
                f"lease {turn.lease}: the prompt's tokens do not end with its generation "
                f"prompt's, so nothing is held from it"
            )
        with _lock:
            held = _held
        if held is None or held.lease != turn.lease:
            return build_mixed(self, sequences, picks)
        keys = turn.image_keys
        if keys is None or keys[: len(held.image_keys)] != held.image_keys:
            _drop(
                "the lease's new prompt does not carry the held conversation's images, "
                "key for key"
            )
            return build_mixed(self, sequences, picks)
        if turn.end is None:
            _drop(
                "where the lease's new conversation ends in its prompt is unknown, so it "
                "cannot be matched against the held one"
            )
            return build_mixed(self, sequences, picks)
        at = _restore_point(held, ids, turn.end)
        if at is None:
            _drop(
                "the lease's new prompt does not begin with the held conversation at a point "
                "that leaves a full prefill"
            )
            return build_mixed(self, sequences, picks)
        with _lock:
            _held = None
        caches = _restore(held, at, self.model)
        turn.start = at
        turn.seconds_at_start = held.points[at].seconds
        # The restore point is at least the minimum before this turn's end, so no held point
        # before it can be the one this turn's conversation keeps (_kept_points).
        turn.kept = {at: held.points[at]}
        del held
        inputs_embeds, merged = ar._merge_prefill_prompt_kwargs([prompt_kwargs], [ids])
        # The prompt's embeddings are built here, before the restored caches are written to: a
        # cold prefill builds them inside its first chunk, against an empty cache, and inside
        # this turn's first chunk their transient would sit on top of the whole context's.
        mx.eval(inputs_embeds)
        suffix_kwargs = {
            k: (
                ar._slice_sequence_aligned_prompt_kwarg(k, v, start=at)
                if isinstance(v, mx.array)
                and ar._is_sequence_aligned_prompt_kwarg(k, v, len(ids))
                else v
            )
            for k, v in merged.items()
        }
        batch_cls = ar._generate_module_override(
            "PromptProcessingBatch", ar.PromptProcessingBatch
        )
        logger.info(
            f"lease {turn.lease}: {at} of {len(ids)} prompt tokens restored from its held "
            f"conversation; prefilling {len(ids) - at}"
        )
        batch = batch_cls(
            model=self.model,
            uids=[uid],
            input_ids=[ids[at:]],
            max_tokens=[max_tokens],
            inputs_embeds=inputs_embeds[:, at:, :],
            prompt_kwargs=suffix_kwargs,
            logits_processors=[processors],
            thinking_budget_criteria=[criteria],
            prefill_step_size=self._prefill_chunk_size(1),
            kv_bits=self.kv_bits,
            kv_key_bits=getattr(self, "kv_key_bits", None),
            kv_value_bits=getattr(self, "kv_value_bits", None),
            kv_key_scheme=getattr(self, "kv_key_scheme", None),
            kv_value_scheme=getattr(self, "kv_value_scheme", None),
            kv_group_size=self.kv_group_size,
            kv_quant_scheme=self.kv_quant_scheme,
            quantized_kv_start=getattr(
                self, "quantized_kv_start", ar.DEFAULT_QUANTIZED_KV_START
            ),
            warm_cache=caches,
            apc_meta=[{"full_input_ids": ids, "prefix_len": at}],
            greedy_sampling=getattr(self, "greedy_sampling", False),
        )
        # A logits processor reads the whole sequence so far, as on a cold prefill.
        if batch._token_context:
            batch._token_context = [list(ids)]
        return batch

    ar.BatchGenerator._build_mixed_prompt_batch = building

    init = ar.PromptProcessingBatch.__init__

    def constructing(self, *args, **kwargs):
        init(self, *args, **kwargs)
        turn = _current
        if turn is None or turn.ids is None or turn.batch is not None:
            return
        turn.batch = self
        turn.caches = list(self.prompt_cache)
        turn.boundaries = _boundaries(turn, self._prompt_kwargs)
        turn.started = time.perf_counter()

    ar.PromptProcessingBatch.__init__ = constructing

    next_column = ar.PromptProcessingBatch._next_apc_checkpoint_column

    def boundary_column(self):
        turn = _current
        if turn is not None and turn.batch is self and self._inputs_embeds is not None:
            start = self._processed_prompt_columns
            end = start + self._inputs_embeds.shape[1]
            for at in turn.boundaries:
                column = at - turn.start
                if start < column < end:
                    return column
        return next_column(self)

    ar.PromptProcessingBatch._next_apc_checkpoint_column = boundary_column

    prompt_step = ar.PromptProcessingBatch.prompt_step

    def stepping(self):
        n = prompt_step(self)
        turn = _current
        if turn is None or turn.batch is not self or not n:
            return n
        at = turn.start + self._processed_prompt_columns
        if at in turn.boundaries:
            import mlx.core as mx

            mx.eval([c.state for c in self.prompt_cache])
            seconds = turn.seconds_at_start + time.perf_counter() - turn.started
            # Evaluated here: a lazy snapshot would keep the whole pre-trim arrays it is cut from,
            # which the live cache replaces at its next write.
            states = _snapshot(self.prompt_cache)
            mx.eval(states)
            turn.points[at] = Point(states=states, seconds=seconds)
        return n

    ar.PromptProcessingBatch.prompt_step = stepping
