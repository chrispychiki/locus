import re

import mlx.core as mx
import numpy as np
import pytest
from locus.analysis.mlx import gemma4
from locus.analysis.mlx.image_features import KeptFeatures
from mlx_vlm.models.gemma4 import language, processing_gemma4

PATCH, POOL = 16, 3
CELL = PATCH * POOL


def _counts(record):
    return {"images": record["images"], "encoded": record["encoded"]}


class TestEncodedSize:
    @pytest.mark.parametrize(
        "height,width", [(2160, 1152), (3000, 3000), (900 * 4, 1440 * 4), (14080, 750)]
    )
    def test_an_image_over_the_largest_budget_is_sized_as_upstream_sizes_it_at_that_budget(
        self, height, width
    ):
        upstream = processing_gemma4.get_aspect_ratio_preserving_size(
            height, width, PATCH, gemma4.MAX_SOFT_TOKENS * POOL**2, POOL
        )
        assert gemma4.encoded_size(height, width, PATCH, POOL) == upstream

    @pytest.mark.parametrize("height,width", [(1536, 816), (704, 375), (96, 1968)])
    def test_an_image_within_the_budget_is_never_scaled_up(self, height, width):
        h, w = gemma4.encoded_size(height, width, PATCH, POOL)
        assert (h, w) == (height // CELL * CELL, width // CELL * CELL)

    def test_an_image_on_the_grid_within_the_budget_is_returned_as_sent(self):
        from transformers.image_utils import ChannelDimension

        image = np.zeros((1536, 816, 3), dtype=np.uint8)
        out = gemma4.aspect_ratio_preserving_resize(
            None, image, PATCH, 280 * POOL**2, POOL, ChannelDimension.LAST
        )
        assert out is image

    def test_its_cost_never_exceeds_the_largest_budget(self):
        for height in range(48, 20000, 997):
            for width in range(48, 20000, 1013):
                h, w = gemma4.encoded_size(height, width, PATCH, POOL)
                assert (h // CELL) * (w // CELL) <= gemma4.MAX_SOFT_TOKENS


@pytest.mark.parametrize(
    ("heads", "default", "step"),
    [
        (16, 2048, 2048),
        (8, 2048, 4096),
        (12, 2048, 2752),
        (32, 2048, 2048),
        (16, 4096, 4096),
    ],
)
def test_the_prefill_step_clears_both_of_mlxs_table_free_routes(
    tmp_path, heads, default, step
):
    """A model directory's config gives its query heads; the step is the default raised to the blocked pass's 1,024 queries and to the fused kernel's heads × ⌈queries / 32⌉ ≥ 1,024."""
    import json

    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"num_attention_heads": heads}})
    )
    got = gemma4.prefill_step(str(tmp_path), default)
    assert got == step
    assert got >= 1024 and heads * -(-got // 32) >= 1024


class TestChunkAlignment:
    # Text, a 4-token image, text, a 3-token image, text.
    VISION = np.array([[0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0]], dtype=bool)

    def test_a_boundary_inside_an_image_cuts_it(self):
        assert gemma4.cuts_an_image(self.VISION, 3)
        assert not gemma4.cuts_an_image(self.VISION, 1)
        assert not gemma4.cuts_an_image(self.VISION, 5)

    def test_a_chunk_ending_inside_an_image_moves_forward_to_its_end(self):
        assert gemma4.chunk_end(self.VISION, 3, 10) == 5
        assert gemma4.chunk_end(self.VISION[:, :-1], 2, 9) == 5

    def test_a_remainder_shorter_than_the_step_joins_the_chunk_before_it(self):
        assert gemma4.chunk_end(None, 4, 7) == 7
        assert gemma4.chunk_end(None, 4, 8) == 4
        assert gemma4.chunk_end(self.VISION, 6, 10) == 10

    def test_a_prompt_shorter_than_the_step_is_one_chunk(self):
        assert gemma4.chunk_end(None, 2048, 900) == 900

    def test_no_chunk_but_a_prompts_only_one_is_shorter_than_the_step(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            step = int(rng.integers(2, 12))
            pieces = []
            while sum(len(p) for p in pieces) < 60:
                pieces.append([False] * int(rng.integers(1, 6)))
                pieces.append([True] * int(rng.integers(1, 15)))
            pieces.append([False] * int(rng.integers(1, 4)))
            vision = np.array([[token for piece in pieces for token in piece]])
            chunks = []
            while vision.shape[1] > 1:
                k = gemma4.chunk_end(vision, step, vision.shape[1] - 1)
                assert not gemma4.cuts_an_image(vision, k)
                chunks.append(k)
                vision = vision[:, k:]
            assert len(chunks) == 1 or min(chunks) >= step, (step, chunks)

    def test_an_image_running_past_the_limit_raises(self):
        vision = np.array([[1, 1, 1, 1]], dtype=bool)
        with pytest.raises(RuntimeError, match="no chunk boundary outside it"):
            gemma4.chunk_end(vision, 2, 3)


class _Masks:
    _block_sequence_ids_for_mask = language.Gemma4TextModel._block_sequence_ids_for_mask


def _reference(queries, keys, types, window):
    """Google's sliding mask for a chunk of `queries` new tokens after keys - queries cached ones: the window AND (causal OR same image)."""
    offset = keys - queries
    image = [None] * offset + [None] * queries
    group, previous = -1, False
    for i, t in enumerate(types):
        vision = t in (1, 2)
        if vision and not previous:
            group += 1
        image[offset + i] = group if vision else None
        previous = vision
    out = np.zeros((queries, keys), dtype=bool)
    for qi in range(queries):
        q = offset + qi
        for k in range(keys):
            same = image[q] is not None and image[q] == image[k]
            out[qi, k] = abs(q - k) < window and (k <= q or same)
    return out


class TestSlidingOverlay:
    @pytest.mark.parametrize("cached", [0, 5])
    def test_the_overlay_on_a_windowed_causal_mask_is_googles_composition(self, cached):
        types = [0, 1, 1, 1, 1, 1, 1, 0, 2, 2, 0]
        queries, window = len(types), 4
        keys = cached + queries
        q_pos = np.arange(cached, keys)[:, None]
        k_pos = np.arange(keys)[None, :]
        base = mx.array((k_pos <= q_pos) & (q_pos - k_pos < window))[None, None]
        mask = gemma4._apply_blockwise_bidirectional_overlay(
            _Masks(), base, mx.array([types]), window_size=window
        )
        assert np.array_equal(
            np.array(mask[0, 0]), _reference(queries, keys, types, window)
        )

    def test_token_types_that_do_not_match_the_chunk_raise(self):
        base = mx.ones((1, 1, 4, 4), dtype=mx.bool_)
        with pytest.raises(RuntimeError, match="attend causally"):
            gemma4._apply_blockwise_bidirectional_overlay(
                _Masks(), base, mx.array([[0, 1, 1, 1, 0, 0]]), window_size=4
            )


class TestReasoningMarkers:
    def test_a_pair_another_pair_refines_is_dropped(self):
        markers = (
            ("<|channel>", "<channel|>"),
            ("<|channel>thought", "<channel|>"),
            ("<think>", "</think>"),
        )
        assert gemma4.refined(markers) == (
            ("<|channel>thought", "<channel|>"),
            ("<think>", "</think>"),
        )

    def test_the_cleanup_keeps_a_thought_that_begins_with_the_word_thought(self):
        assert (
            gemma4.clean_reasoning("thought about it", "<|channel>thought")
            == "thought about it"
        )


START, END = "<|channel>", "<channel|>"
CALL = "<|tool_call>call:request_screenshots{timestamps:[12000]}<tool_call|>"
# (generated text, whether the prompt opened the channel, reasoning, content), in the shapes
# Gemma 4 generates under the canonical template: the channel opened by the model with its
# header, or by the prompt after a tool reply; closed, or cut by max_tokens.
SPLITS = [
    (
        "<|channel>thought\nI reason.<channel|>The answer.",
        False,
        "I reason.",
        "The answer.",
    ),
    (
        "<|channel>thought\nthought experiments.<channel|>A.",
        False,
        "thought experiments.",
        "A.",
    ),
    ("<|channel>thought\n<channel|>The answer.", False, None, "The answer."),
    ("I reason.<channel|>The answer.", True, "I reason.", "The answer."),
    ("thought experiments.<channel|>A.", True, "thought experiments.", "A."),
    ("<|channel>thought\nI reason and", False, "I reason and", ""),
    (
        "<|channel>thought\nthought experiments and",
        False,
        "thought experiments and",
        "",
    ),
    ("I reason and", True, "I reason and", ""),
    ("thought experiments and", True, "thought experiments and", ""),
    ("<|channel>thought\nI need one.<channel|>" + CALL, False, "I need one.", CALL),
    (
        '<|channel>thought\nPlan.<channel|>{"product": 391}',
        False,
        "Plan.",
        '{"product": 391}',
    ),
    ("Just an answer.", False, None, "Just an answer."),
]


def _pieces(text):
    """The text cut where Gemma 4's tokens fall around the markers: each marker, `thought`, and a newline are tokens of their own."""
    return [p for p in re.split(r"(<\|channel>|<channel\|>|thought|\n)", text) if p]


@pytest.fixture
def installed(monkeypatch):
    from mlx_vlm.server import responses_state
    from mlx_vlm.server.responses_state import ThinkingStreamState

    monkeypatch.setattr(
        ThinkingStreamState,
        "_build_open_close_markers",
        ThinkingStreamState.__dict__["_build_open_close_markers"],
    )
    monkeypatch.setattr(
        responses_state, "_clean_reasoning", responses_state._clean_reasoning
    )
    gemma4.install_reasoning_markers()
    return responses_state


class TestInstalledSplit:
    @pytest.mark.parametrize("text,opened,reasoning,content", SPLITS)
    def test_the_whole_text_split(self, installed, text, opened, reasoning, content):
        assert installed._split_thinking(text, START, END, opened) == (
            reasoning,
            content,
        )

    @pytest.mark.parametrize("text,opened,reasoning,content", SPLITS)
    @pytest.mark.parametrize("chunking", ["tokens", "characters"])
    def test_the_streamed_split_reassembled_as_the_client_does(
        self, installed, text, opened, reasoning, content, chunking
    ):
        state = installed.ThinkingStreamState(opened, START, END)
        chunks = _pieces(text) if chunking == "tokens" else list(text)
        streamed_reasoning, streamed_content = [], []
        for i, chunk in enumerate(chunks):
            delta = state.feed(chunk, last=i == len(chunks) - 1)
            streamed_reasoning.append(delta.reasoning or "")
            streamed_content.append(delta.content or "")
        assert ("".join(streamed_reasoning).strip() or None) == reasoning
        assert "".join(streamed_content).strip() == content

    def test_a_prompt_that_opens_the_channel_is_seen_open(self, installed):
        prompt = "<tool_response|><|channel>thought\n"
        assert installed.prompt_has_open_thinking(prompt, True, START, END)
        assert not installed.prompt_has_open_thinking(
            "<|turn>model\n", True, START, END
        )


def test_the_largest_budget_is_the_largest_gemma4_was_trained_at():
    assert gemma4.MAX_SOFT_TOKENS == max(processing_gemma4._SUPPORTED_SOFT_TOKENS)


def _tiny_language_model():
    """A Gemma 4 language model small enough to run here: sliding and full-attention layers alternating, a sliding window of 8, and the bidirectional image attention of the real one."""
    from mlx_vlm.models.gemma4.config import TextConfig

    config = TextConfig(
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=2,
        head_dim=16,
        global_head_dim=32,
        num_key_value_heads=1,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        vocab_size=300,
        vocab_size_per_layer_input=300,
        sliding_window=8,
        sliding_window_pattern=2,
        use_bidirectional_attention="vision",
        use_double_wide_mlp=False,
    )
    mx.random.seed(0)
    model = language.LanguageModel(config)
    mx.eval(model.parameters())
    return model


# Text, a 6-token image, text, an 11-token image longer than the chunk, text, a 4-token image, text.
PROMPT_TYPES = [0] * 3 + [1] * 6 + [0] * 4 + [1] * 11 + [0] * 5 + [1] * 4 + [0] * 3
STEP = 5


class _NeverStop:
    def add_eos_token_ids(self, *args, **kwargs):
        pass

    def reset(self, *args, **kwargs):
        pass

    def __call__(self, token):
        return False


def _kv(cache):
    """The keys and values a layer's cache holds, oldest first."""
    from mlx_vlm.models import cache as cache_module

    if isinstance(cache, cache_module.RotatingKVCache):
        held = min(cache.offset, cache.keys.shape[2])
        keys = cache._temporal_order(cache.keys)[..., -held:, :]
        values = cache._temporal_order(cache.values)[..., -held:, :]
        return keys, values
    return cache.keys[..., : cache.offset, :], cache.values[..., : cache.offset, :]


@pytest.fixture
def aligned_prefill(monkeypatch):
    from mlx_vlm.generate import ar

    for owner, name in [
        (language.LanguageModel, "chunked_prefill_policy"),
        (language.Gemma4TextModel, "_apply_blockwise_bidirectional_overlay"),
        (language.Gemma4TextModel, "_make_masks"),
        (ar.PromptProcessingBatch, "__init__"),
        (ar.PromptProcessingBatch, "prompt_step"),
    ]:
        monkeypatch.setattr(owner, name, owner.__dict__[name])
    gemma4.install_image_aligned_prefill()
    return ar


def _prefill(ar, model, embeds, prompt_kwargs, chunks=None):
    """Prefill one row through the batch the server builds, at STEP, and the log-probabilities of its first token. Each chunk's length is appended to `chunks`."""
    rows = embeds.shape[0]
    batch = ar.PromptProcessingBatch(
        model,
        list(range(rows)),
        [list(range(1, embeds.shape[1] + 1))] * rows,
        [1] * rows,
        embeds,
        prompt_kwargs,
        prefill_step_size=STEP,
    )
    while batch.needs_processing():
        taken = batch.prompt_step()
        assert batch.prefill_step_size == STEP, "the chunk length is restored"
        if chunks is not None:
            chunks.append(taken)
    seen = {}

    def sampler(logprobs):
        seen["logprobs"] = logprobs
        return mx.argmax(logprobs, axis=-1)

    generation = batch.generate(sampler, _NeverStop(), compute_logprobs=False)
    return seen["logprobs"], generation.prompt_cache


class TestImageAlignedPrefill:
    def test_chunked_prefill_is_the_one_pass_under_googles_masks(self, aligned_prefill):
        model = _tiny_language_model()
        types = mx.array([PROMPT_TYPES])
        length = len(PROMPT_TYPES)
        embeds = mx.random.normal((1, length, 64))
        cache = model.make_cache()
        logits = model(
            mx.array([list(range(1, length + 1))]),
            inputs_embeds=embeds,
            cache=cache,
            mm_token_type_ids=types,
        ).logits[:, -1]
        one_pass = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        chunks = []
        logprobs, chunked_cache = _prefill(
            aligned_prefill, model, embeds, {"mm_token_type_ids": types}, chunks
        )

        boundaries = np.cumsum(chunks)[:-1]
        vision = np.array(PROMPT_TYPES) == 1
        assert len(chunks) > 3, "the prompt prefilled in chunks"
        assert not any(vision[b - 1] and vision[b] for b in boundaries), (
            f"a chunk ended inside an image: {chunks}"
        )
        assert min(chunks) >= STEP, f"a chunk shorter than the step: {chunks}"
        assert mx.allclose(logprobs, one_pass, atol=1e-4)
        for chunked, whole in zip(chunked_cache, cache):
            for got, ref in zip(_kv(chunked), _kv(whole)):
                ref = ref[..., -got.shape[2] :, :]
                assert mx.allclose(got, ref, atol=1e-4)

    def test_a_prompt_without_images_folds_its_short_tail_and_stays_exact(
        self, aligned_prefill
    ):
        model = _tiny_language_model()
        length = 4 * STEP - 2
        embeds = mx.random.normal((1, length, 64))
        cache = model.make_cache()
        logits = model(
            mx.array([list(range(1, length + 1))]), inputs_embeds=embeds, cache=cache
        ).logits[:, -1]
        one_pass = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        chunks = []
        logprobs, _ = _prefill(aligned_prefill, model, embeds, {}, chunks)
        assert chunks == [STEP, STEP, 2 * STEP - 3], chunks
        assert mx.allclose(logprobs, one_pass, atol=1e-4)

    def test_a_chunk_cut_inside_an_image_is_what_the_comparison_catches(
        self, aligned_prefill, monkeypatch
    ):
        model = _tiny_language_model()
        types = mx.array([PROMPT_TYPES])
        embeds = mx.random.normal((1, len(PROMPT_TYPES), 64))
        aligned, _ = _prefill(
            aligned_prefill, model, embeds, {"mm_token_type_ids": types}
        )
        monkeypatch.setattr(gemma4, "cuts_an_image", lambda vision, k: False)
        cut, _ = _prefill(aligned_prefill, model, embeds, {"mm_token_type_ids": types})
        assert not mx.allclose(cut, aligned, atol=1e-4)

    def test_chunking_stays_on_for_an_image_prompt_only_while_the_batch_is_built(
        self, aligned_prefill
    ):
        model = _tiny_language_model()
        kwargs = {"mm_token_type_ids": mx.array([PROMPT_TYPES])}
        assert not gemma4.chunked_prefill_policy(model, prefill_kwargs=kwargs)
        gemma4._building.batch = True
        try:
            assert gemma4.chunked_prefill_policy(model, prefill_kwargs=kwargs)
        finally:
            gemma4._building.batch = False
        _prefill(
            aligned_prefill,
            model,
            mx.random.normal((1, len(PROMPT_TYPES), 64)),
            kwargs,
        )
        assert not getattr(gemma4._building, "batch", False), (
            "the flag ends with the build"
        )

    def test_two_rows_with_images_raise(self, aligned_prefill):
        types = mx.array([PROMPT_TYPES, PROMPT_TYPES])
        with pytest.raises(RuntimeError, match="2 rows with images"):
            _prefill(
                aligned_prefill,
                _tiny_language_model(),
                mx.random.normal((2, len(PROMPT_TYPES), 64)),
                {"mm_token_type_ids": types},
            )

    def test_token_types_the_batch_cannot_slice_raise(self, aligned_prefill):
        types = mx.array([PROMPT_TYPES[:-1]])
        with pytest.raises(RuntimeError, match="cannot slice"):
            _prefill(
                aligned_prefill,
                _tiny_language_model(),
                mx.random.normal((1, len(PROMPT_TYPES), 64)),
                {"mm_token_type_ids": types},
            )

    def test_a_checkpoint_inside_an_image_raises(self, aligned_prefill, monkeypatch):
        monkeypatch.setattr(
            aligned_prefill.PromptProcessingBatch,
            "_next_apc_checkpoint_column",
            lambda self: 6,
        )
        with pytest.raises(RuntimeError, match="no chunk boundary outside it"):
            _prefill(
                aligned_prefill,
                _tiny_language_model(),
                mx.random.normal((1, len(PROMPT_TYPES), 64)),
                {"mm_token_type_ids": mx.array([PROMPT_TYPES])},
            )


def _tiny_vision_model():
    from mlx_vlm.models.gemma4.config import VisionConfig
    from mlx_vlm.models.gemma4.vision import VisionModel

    config = VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        default_output_length=12,
    )
    mx.random.seed(0)
    model = VisionModel(config)
    mx.eval(model.parameters())
    return model


@pytest.fixture
def per_image_encode(monkeypatch):
    """Installs the per-image encode at a bound, each install over upstream's own call, and returns that call."""
    from mlx_vlm.models.gemma4.vision import VisionModel

    original = VisionModel.__dict__["__call__"]
    monkeypatch.setattr(VisionModel, "__call__", original)

    def install(bound):
        monkeypatch.setattr(VisionModel, "__call__", original)
        gemma4.install_image_features(KeptFeatures(bound))
        return original

    return install


SIZES = [(96, 144), (144, 96), (48, 96), (96, 96)]


class TestPerImageEncode:
    def _images(self):
        mx.random.seed(1)
        return [mx.random.uniform(shape=(3, h, w)) for h, w in SIZES]

    def test_images_of_different_sizes_encode_as_one_call_would(self, per_image_encode):
        model = _tiny_vision_model()
        images = self._images()
        original = per_image_encode(10_000)
        whole = original(model, images)
        assert mx.array_equal(model(images), whole)

    def test_a_stacked_batch_encodes_as_one_call_would(self, per_image_encode):
        model = _tiny_vision_model()
        stack = mx.random.uniform(shape=(3, 3, 96, 144))
        original = per_image_encode(10_000)
        whole = original(model, stack)
        alone = model(stack)
        assert alone.shape == whole.shape
        assert mx.allclose(alone, whole, atol=1e-5)

    def test_an_image_already_encoded_is_not_encoded_again(self, per_image_encode):
        from locus.analysis.mlx import image_features

        model = _tiny_vision_model()
        images = self._images()
        per_image_encode(10_000)
        first = model(images[:3])
        assert _counts(image_features.last_encode) == {"images": 3, "encoded": 3}
        again = model([images[2], images[0], images[3]])
        assert _counts(image_features.last_encode) == {"images": 3, "encoded": 1}
        assert first.shape[1] == 6 + 6 + 2

        per_image_encode(0)
        assert mx.array_equal(again, model([images[2], images[0], images[3]]))

    def test_an_image_kept_from_a_stacked_batch_serves_a_list(self, per_image_encode):
        """The processor stacks same-sized images and lists mixed ones, so a first turn's screenshots arrive stacked and come back listed beside a pulled one of another size."""
        from locus.analysis.mlx import image_features

        model = _tiny_vision_model()
        stack = mx.random.uniform(shape=(2, 3, 96, 144))
        other = mx.random.uniform(shape=(3, 48, 96))
        mixed = [stack[0], stack[1], other]

        per_image_encode(0)
        fresh = model(mixed)
        per_image_encode(10_000)
        model(stack)
        assert _counts(image_features.last_encode) == {"images": 2, "encoded": 2}
        assert mx.array_equal(model(mixed), fresh)
        assert _counts(image_features.last_encode) == {"images": 3, "encoded": 1}

    @pytest.mark.parametrize(
        ("bound", "requests"),
        [
            (10_000, [[0, 1], [0, 1, 2, 3], [0, 1, 2, 3]]),
            (10_000, [[3], [2, 1, 0], [1, 1, 3, 1]]),
            (8, [[3], [0, 1, 2], [0, 1, 2], [3, 0], [2, 1, 0, 3]]),
        ],
    )
    def test_what_was_kept_never_changes_what_a_request_is_handed(
        self, per_image_encode, bound, requests
    ):
        """Each request is answered by an encode that keeps nothing and by one whose kept set holds what the requests before it left; the two agree bit for bit. Tokens per image are 6, 6, 2, 4, so the bound of 8 evicts a request's own earliest images while its later ones encode."""
        model = _tiny_vision_model()
        images = self._images()

        def serve(at):
            per_image_encode(at)
            out = [model([images[i] for i in order]) for order in requests]
            mx.eval(*out)
            return out

        for got, ref in zip(serve(bound), serve(0)):
            assert mx.array_equal(got, ref)

    def test_any_other_input_goes_to_upstream_as_it_came(self, per_image_encode):
        model = _tiny_vision_model()
        per_image_encode(10_000)
        from locus.analysis.mlx import image_features

        before = dict(image_features.last_encode)
        positions = mx.zeros((1, 24, 2), dtype=mx.int32)
        patches = mx.random.uniform(shape=(1, 24, 3 * 16 * 16))
        model(patches, positions)
        assert image_features.last_encode == before, "an input with position ids"


TEMPLATE_MESSAGES = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "You read "},
            {"type": "text", "text": "screenshots."},
        ],
    },
    {"role": "user", "content": "What changed?"},
    {
        "role": "assistant",
        "content": "Let me look.",
        "reasoning_content": "I should look.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "request_screenshots", "arguments": {}},
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "c1",
        "content": [
            {"type": "text", "text": "at [00:01.000]:\n"},
            {"type": "image_url", "image_url": {"url": "one.png"}},
            {"type": "text", "text": "\nat [00:02.000]:\n"},
            {"type": "image_url", "image_url": {"url": "two.png"}},
            {"type": "text", "text": "\nNow answer."},
        ],
    },
]


class TestTemplateRepairs:
    """Each change to Google's template, in the template the server renders: the three repairs against the format Google's own formatter writes, and a tool reply's parts in the order sent."""

    @staticmethod
    def _render(template):
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered, _ = render_jinja_template(
            conversations=[TEMPLATE_MESSAGES],
            chat_template=template,
            add_generation_prompt=True,
            enable_thinking=True,
            preserve_thinking=True,
        )
        return rendered[0]

    def test_a_system_messages_parts_render_as_the_string_they_concatenate_to(self):
        rendered = self._render(gemma4.canonical_template())
        assert "<|think|>\nYou read screenshots.<turn|>" in rendered

    def test_a_replayed_thought_closes_right_after_its_last_character(self):
        rendered = self._render(gemma4.canonical_template())
        assert "<|channel>thought\nI should look.<channel|>" in rendered

    def test_a_tool_replys_parts_render_in_the_order_sent_inside_the_replys_string(
        self,
    ):
        rendered = self._render(gemma4.canonical_template())
        assert (
            '{value:<|"|>at [00:01.000]:\n<|image|>\nat [00:02.000]:\n<|image|>\nNow answer.<|"|>}<tool_response|><|channel>thought'
            in rendered
        )
        assert rendered.count("<|image|>") == 2

    def test_a_turns_text_renders_before_its_calls_and_the_turn_stays_open(self):
        rendered = self._render(gemma4.canonical_template())
        assert (
            "I should look.<channel|>Let me look.<|tool_call>call:request_screenshots{}<tool_call|><|tool_response>"
            in rendered
        )
        assert rendered.endswith('Now answer.<|"|>}<tool_response|><|channel>thought\n')

    def test_googles_template_unchanged_renders_each_differently(self):
        from pathlib import Path

        from huggingface_hub import hf_hub_download

        raw = Path(
            hf_hub_download(
                gemma4.CANONICAL_TEMPLATE_REPO,
                "chat_template.jinja",
                revision=gemma4.CANONICAL_TEMPLATE_REVISION,
            )
        ).read_text()
        rendered = self._render(raw)
        assert "You read screenshots. <turn|>" in rendered
        assert "I should look.\n<channel|>" in rendered
        assert (
            '\nNow answer.<|"|>}<tool_response|><|image|><|image|>Let me look.<turn|>\n<|channel>thought'
            in rendered
        )


class TestImageScatter:
    def test_gemma3s_scatter_places_the_features_where_gemma4s_does(self):
        from mlx_vlm.models.gemma3.gemma3 import masked_scatter as gemma3_scatter
        from mlx_vlm.models.gemma4.gemma4 import masked_scatter as gemma4_scatter

        ids = mx.array([[1, 9, 9, 2, 9, 3, 9, 9, 9]])
        embeds = mx.random.normal((1, 9, 4)).astype(mx.bfloat16)
        features = mx.random.normal((1, 6, 4)).astype(mx.bfloat16)
        mask = mx.broadcast_to(mx.expand_dims(ids == 9, -1), embeds.shape)
        placed = gemma3_scatter(embeds, mask, features)
        assert mx.array_equal(placed, gemma4_scatter(embeds, mask, features)).item()
        assert mx.array_equal(placed[0, 1:3], features[0, :2]).item()
        assert mx.array_equal(placed[0, 3], embeds[0, 3]).item()

    def test_the_install_rebinds_the_name_get_input_embeddings_reaches(
        self, monkeypatch
    ):
        from mlx_vlm.models.gemma3 import gemma3 as gemma3_module
        from mlx_vlm.models.gemma4 import gemma4 as gemma4_module

        monkeypatch.setattr(
            gemma4_module, "masked_scatter", gemma4_module.masked_scatter
        )
        gemma4.install_image_scatter()
        assert gemma4_module.masked_scatter is gemma3_module.masked_scatter
