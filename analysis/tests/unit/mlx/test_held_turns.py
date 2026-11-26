import mlx.core as mx
import numpy as np
import pytest
from locus.analysis.mlx import held_turns
from mlx import nn
from mlx_vlm.generate import ar
from mlx_vlm.models.cache import ArraysCache, KVCache, RotatingKVCache


def _chunk(n, seed):
    key = mx.random.key(seed)
    return mx.random.normal((1, 2, n, 4), key=key), mx.random.normal(
        (1, 2, n, 4), key=mx.random.key(seed + 100)
    )


class TestSlidingWindowSnapshot:
    @pytest.mark.parametrize("chunks", [[3], [5, 6], [9, 7], [8, 8, 8]])
    def test_a_restored_window_meets_the_next_chunk_as_the_live_cache_does(
        self, chunks
    ):
        live = RotatingKVCache(max_size=8)
        for seed, n in enumerate(chunks):
            live.update_and_fetch(*_chunk(n, seed))
        snapshot = held_turns._window(live)
        restored = RotatingKVCache(max_size=8)
        restored.prefix_cache_restore(snapshot)
        assert restored.offset == live.offset

        nxt = _chunk(5, 99)
        live_k, live_v = live.update_and_fetch(*nxt)
        got_k, got_v = restored.update_and_fetch(*nxt)
        assert mx.array_equal(live_k, got_k).item()
        assert mx.array_equal(live_v, got_v).item()
        assert live.meta_state == restored.meta_state

    def test_it_keeps_the_window_and_not_the_chunk_that_ran_on_it(self):
        live = RotatingKVCache(max_size=8)
        live.update_and_fetch(*_chunk(20, 0))
        assert live.keys.shape[2] == 20
        snapshot = held_turns._window(live)
        assert snapshot["state"][0].shape[2] == 7


V, D, W = 37, 8, 8


def _table():
    return mx.random.normal((V, D), key=mx.random.key(3))


class _Toy(nn.Module):
    """A weightless model with one layer of each cache kind a held conversation handles: plain KV (cut back), a sliding window (snapshotted as its window) and a recurrent state (snapshotted whole), so a restore that gets any of them wrong changes the logits."""

    def __init__(self, sliding=True):
        super().__init__()
        self.out = mx.random.normal((D, V), key=mx.random.key(7)) * 0.7
        # Small enough that no key takes all of a softmax, so every key a restore hands back counts.
        self.q = mx.random.normal((D, D), key=mx.random.key(8)) * 0.05
        self.sliding = sliding

    def make_cache(self):
        return [
            KVCache(),
            RotatingKVCache(max_size=W, keep=0) if self.sliding else KVCache(),
            ArraysCache(size=1),
        ]

    def __call__(
        self, input_ids, cache=None, inputs_embeds=None, position_ids=None, **_
    ):
        h = inputs_embeds
        if h is None:
            h = _table()[input_ids]
            position_ids = mx.array([[cache[0].offset]])
        h = h + mx.sin(position_ids.astype(mx.float32))[..., None] * 0.3
        batch, n, _ = h.shape
        # The layers are stacked, each reading the one before, so a wrong restore of any layer
        # reaches the prompt's last token through the later layers' caches, as in a real model.
        window = cache[1]
        if isinstance(window, RotatingKVCache):
            mask = (
                window.make_mask(n, window_size=W, return_array=True) if n > 1 else None
            )
        else:
            o = window.offset
            rows, cols = mx.arange(o, o + n)[:, None], mx.arange(o + n)[None]
            mask = (rows >= cols) & (rows < cols + W)
        k, v = window.update_and_fetch(h[:, None], h[:, None])
        scores = (h[:, None] @ self.q) @ k.transpose(0, 1, 3, 2)
        if mask is not None:
            scores = mx.where(mask, scores, -1e9)
        h = h + (mx.softmax(scores, axis=-1) @ v)[:, 0]
        state = cache[2][0]
        if state is None:
            state = mx.zeros((batch, D))
        steps = []
        for t in range(n):
            # A slow running mean, so what the state held at a restore still shows turns later.
            state = 0.98 * state + 0.2 * h[:, t]
            steps.append(state)
        cache[2][0] = state
        h = h + mx.stack(steps, axis=1)
        start = cache[0].offset
        k, v = cache[0].update_and_fetch(h[:, None], h[:, None])
        scores = (h[:, None] @ self.q) @ k.transpose(0, 1, 3, 2)
        causal = mx.arange(start, start + n)[:, None] >= mx.arange(start + n)[None]
        h = h + (mx.softmax(mx.where(causal, scores, -1e9), axis=-1) @ v)[:, 0]
        return h @ self.out


class _Stop:
    def add_eos_token_ids(self, ids):
        pass

    def __call__(self, token):
        return False


class _Tokenizer:
    stopping_criteria = _Stop()


GENERATION_PROMPT = [1, 2, 3]


def _conversations():
    """Four turns of one conversation, each the last plus what it adds, and each prompt the conversation plus its generation prompt."""
    pieces = [
        [int(x) for x in np.random.RandomState(seed).randint(4, V, size=size)]
        for seed, size in enumerate((23, 11, 5, 2))
    ]
    conversation, prompts = [], []
    for piece in pieces:
        conversation = conversation + piece
        prompts.append(conversation + GENERATION_PROMPT)
    return prompts


def _serve(model, ids, lease=None, cancel_after=None):
    """One request through upstream's real BatchGenerator, as the server's GPU thread runs it: its tokens and their logprobs, and how many prompt tokens it restored. `cancel_after` removes it after that many of the generator's steps, as a caller that disconnects has it removed."""
    generator = ar.BatchGenerator(
        model,
        _Tokenizer(),
        prefill_step_size=4,
        manage_wired_limit=False,
        compute_logprobs=True,
    )
    turn = None
    if lease is not None:
        turn = held_turns.Turn(lease)
        turn.generation_tokens = GENERATION_PROMPT
        turn.image_keys = []
    held = held_turns._held
    if held is not None and (turn is None or held.lease != lease):
        held_turns._drop("another request")
    held_turns._current = turn
    embeds = _table()[mx.array(ids)][None]
    (uid,) = generator.insert(
        [ids],
        max_tokens=6,
        prompt_kwargs=[
            {"inputs_embeds": embeds, "position_ids": mx.arange(len(ids))[None]}
        ],
    )
    tokens, logprobs, restored, steps = [], [], 0, 0
    while True:
        progress, responses = generator.next()
        steps += 1
        restored = max([restored, *(p.cached_tokens for p in progress)])
        for r in responses:
            tokens.append(r.token)
            logprobs.append(r.token_logprob)
        if any(r.finish_reason is not None for r in responses):
            break
        if steps == cancel_after:
            generator.remove(uid)
            break
    held_turns.finished(turn, ok=True)
    return tokens, logprobs, restored


@pytest.fixture
def installed(monkeypatch):
    """install_held_turns over upstream's own classes, undone after the test."""
    from mlx_vlm.server import generation
    from mlx_vlm.server import openai as server_openai

    for owner, name in [
        (server_openai, "apply_chat_template"),
        (generation.ResponseGenerator, "generate"),
        (generation, "QueuedGenerationRequest"),
        (generation.ResponseGenerator, "_start_batch_request"),
        (ar.BatchGenerator, "_build_mixed_prompt_batch"),
        (ar.PromptProcessingBatch, "__init__"),
        (ar.PromptProcessingBatch, "_next_apc_checkpoint_column"),
        (ar.PromptProcessingBatch, "prompt_step"),
    ]:
        monkeypatch.setattr(owner, name, getattr(owner, name))
    for name in ("_held", "_current", "_min_suffix"):
        monkeypatch.setattr(held_turns, name, getattr(held_turns, name))

    def install(min_suffix):
        held_turns.install_held_turns(min_suffix)
        held_turns._held = None

    return install


class TestRestoredTurns:
    @pytest.mark.parametrize(
        ("sliding", "min_suffix"), [(False, 0), (True, 0), (True, 4)]
    )
    def test_each_later_turn_restores_and_answers_as_a_cold_prefill_does(
        self, installed, sliding, min_suffix
    ):
        model = _Toy(sliding)
        conversations = _conversations()
        installed(min_suffix)
        cold = [_serve(model, ids) for ids in conversations]
        held = [_serve(model, ids, lease="L") for ids in conversations]
        for i, ((tokens, logprobs, _), (got, got_logprobs, restored)) in enumerate(
            zip(cold, held)
        ):
            assert got == tokens, f"turn {i + 1}"
            assert max(abs(a - b) for a, b in zip(logprobs, got_logprobs)) < 1e-5
            if i:
                assert restored > 0, f"turn {i + 1} restored nothing"

    @pytest.mark.parametrize("layer", [0, 1, 2])
    def test_a_wrong_restore_of_any_layer_is_what_the_comparison_catches(
        self, installed, monkeypatch, layer
    ):
        model = _Toy()
        first, second = _conversations()[:2]
        installed(0)
        cold = _serve(model, second)
        restore = held_turns._restore

        def corrupted(held, at, model):
            caches = restore(held, at, model)
            c = caches[layer]
            if isinstance(c, ArraysCache):
                c[0] = c[0] * 0.5
            else:
                c.keys = c.keys * 0.5
            return caches

        monkeypatch.setattr(held_turns, "_restore", corrupted)
        _serve(model, first, lease="L")
        _, logprobs, restored = _serve(model, second, lease="L")
        assert restored > 0
        assert max(abs(a - b) for a, b in zip(cold[1], logprobs)) > 1e-3

    @pytest.mark.parametrize("cancel_after", [1, 3, 7, 9])
    def test_a_cancelled_turn_leaves_the_next_answering_as_cold(
        self, installed, cancel_after
    ):
        """Cancelled in its first prefill step, mid-prefill, in its last chunk and mid-decode: whatever the server holds after it, the turn after answers as a cold prefill does."""
        model = _Toy()
        first, second, third = _conversations()[:3]
        installed(4)
        cold = _serve(model, third)
        _serve(model, first, lease="L")
        _serve(model, second, lease="L", cancel_after=cancel_after)
        tokens, logprobs, _ = _serve(model, third, lease="L")
        assert tokens == cold[0]
        assert max(abs(a - b) for a, b in zip(cold[1], logprobs)) < 1e-5
