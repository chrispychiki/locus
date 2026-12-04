"""Unit tests for the shared-KV attention patch — no model checkpoint, no server.

The patch's claims are that its kernels give mlx's own output bit for bit on the calls it takes, that the check before a load decides from that equality and notices when it fails, and that every call out of scope reaches upstream's helper; each is asserted against real mlx calls.
"""

import locus.analysis.mlx.shared_kv_attention as sk
import mlx.core as mx
import pytest
from locus.evidence.refusal import Refused
from mlx_vlm.models import base
from mlx_vlm.models.gemma4 import language

HQ, HKV, D = 16, 2, sk.HEAD_DIM
SCALE = D**-0.5
GPU = sk.gpu_class()
LEAST = sk.two_pass_min_keys(GPU)
# Past the last switch of every GPU class's block count.
CONTEXT = 70000


@pytest.fixture(autouse=True)
def restore_binding():
    original = language.scaled_dot_product_attention
    yield
    language.scaled_dot_product_attention = original


def qkv(k_len, dtype=mx.bfloat16, heads=HQ, kv_heads=HKV, dim=D, q_len=1):
    """Keys and values as a prefix of a longer buffer, and queries along the last key, which then holds a large share of every head's attention."""
    mx.random.seed(k_len)
    k = mx.random.normal((1, kv_heads, k_len + 37, dim)).astype(dtype)[:, :, :k_len]
    v = mx.random.normal((1, kv_heads, k_len + 37, dim)).astype(dtype)[:, :, :k_len]
    q = mx.random.normal((1, heads, q_len, dim)) + mx.repeat(
        k[:, :, -1:].astype(mx.float32), heads // kv_heads, axis=1
    ) * (mx.log(mx.array(float(k_len))) * dim**-0.5)
    return q.astype(dtype), k, v


def stock(q, k, v):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask=None)


class TestBitEquality:
    @pytest.mark.parametrize(
        "k_len", [LEAST, LEAST + 1, 4099, 8193, 27001, 32769, 65537, 130001]
    )
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
    def test_output_is_mlx_s_bit_for_bit(self, k_len, dtype):
        q, k, v = qkv(k_len, dtype)
        got = sk.shared_kv_attention(q, k, v, SCALE, GPU)
        assert sk.differing_bits(got, stock(q, k, v)) == 0

    def test_a_missed_key_changes_the_output(self):
        q, k, v = qkv(27001)
        got = sk.shared_kv_attention(q, k[:, :, :-1], v[:, :, :-1], SCALE, GPU)
        assert sk.differing_bits(got, stock(q, k, v)) > got.size // 2

    @pytest.mark.parametrize("blocks", ["32", "100", "2048"])
    def test_follows_mlx_s_block_override(self, monkeypatch, blocks):
        monkeypatch.setenv("MLX_SDPA_BLOCKS", blocks)
        q, k, v = qkv(27001)
        got = sk.shared_kv_attention(q, k, v, SCALE, GPU)
        assert sk.differing_bits(got, stock(q, k, v)) == 0

    def test_reads_views_through_their_strides(self):
        q, k, v = qkv(2 * 8193)
        k, v = k[:, :, ::2], v[:, :, ::2]
        # Gemma 4's attention hands its queries over as a transposed view.
        q = q.transpose(0, 2, 1, 3).transpose(0, 2, 1, 3)
        got = sk.shared_kv_attention(q, k, v, SCALE, GPU)
        assert sk.differing_bits(got, stock(q, k, v)) == 0

    def test_reads_rows_whose_elements_are_not_adjacent(self):
        q, k, v = qkv(8193, dim=2 * D)
        q, k, v = q[..., ::2], k[..., ::2], v[..., ::2]
        got = sk.shared_kv_attention(q, k, v, SCALE, GPU)
        assert sk.differing_bits(got, stock(q, k, v)) == 0

    def test_more_kv_heads(self):
        q, k, v = qkv(8193, heads=32, kv_heads=4)
        got = sk.shared_kv_attention(q, k, v, SCALE, GPU)
        assert sk.differing_bits(got, stock(q, k, v)) == 0


class TestCheckKeyCounts:
    @pytest.mark.parametrize("gpu", ["s", "d", "g"])
    @pytest.mark.parametrize("context", [5000, 70000, 262144])
    def test_stands_on_both_sides_of_every_switch_up_to_the_context(self, gpu, context):
        counts = set(sk.check_key_counts(gpu, 8, context))
        least = sk.two_pass_min_keys(gpu)
        assert {least, context} <= counts
        assert all(least <= n <= context for n in counts)
        for n in range(least + 1, context + 1):
            if sk.two_pass_blocks(gpu, n, 8) != sk.two_pass_blocks(gpu, n - 1, 8):
                assert {n - 1, n} <= counts

    @pytest.mark.parametrize("gpu", ["s", "d", "g"])
    def test_leaves_every_count_of_rows_over_in_each_stretch(self, gpu):
        counts = sk.check_key_counts(gpu, 8, 262144)
        left_over = {}
        for n in counts:
            blocks = sk.two_pass_blocks(gpu, n, 8)
            for block in (0, blocks - 1):
                rows = len(range(block, n, blocks))
                left_over.setdefault(blocks, set()).add(rows % sk.ROWS_PER_STEP)
        wide = {
            blocks
            for blocks in left_over
            if sum(sk.two_pass_blocks(gpu, n, 8) == blocks for n in counts) >= 4
        }
        assert wide and all(left_over[blocks] == {0, 1, 2, 3} for blocks in wide)

    def test_follows_the_block_override(self, monkeypatch):
        monkeypatch.setenv("MLX_SDPA_BLOCKS", "96")
        counts = sk.check_key_counts("s", 8, 50000)
        assert counts[0] == 1024 and counts[-1] == 50000 and len(counts) == 4

    def test_a_context_below_the_fewest_keys_taken_has_nothing_to_run(self):
        assert sk.check_key_counts("s", 8, 1000) == []
        assert sk.differs_from_mlx(1000) is None


class TestBootCheck:
    def test_finds_no_difference_on_this_gpu(self):
        assert sk.differs_from_mlx(CONTEXT) is None

    def test_names_the_difference_under_another_class_s_block_counts(self):
        other = "d" if GPU != "d" else "s"
        assert "differ from mlx's" in sk.differs_from_mlx(CONTEXT, other)

    def test_names_a_kernel_that_does_not_run(self, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("threadgroup too large")

        monkeypatch.setattr(sk, "shared_kv_attention", broken)
        assert "did not run" in sk.differs_from_mlx(CONTEXT)


class TestInstall:
    @pytest.mark.parametrize(
        "pin", ["EXPECTED_HELPER_SHA256", "EXPECTED_ATTENTION_CALL_SHA256"]
    )
    def test_refuses_the_load_on_upstream_source_drift(self, monkeypatch, pin):
        monkeypatch.setattr(sk, pin, "0" * 64)
        before = language.scaled_dot_product_attention
        with pytest.raises(Refused, match="upstream drift"):
            sk.install_shared_kv_attention(CONTEXT)
        assert language.scaled_dot_product_attention is before

    def test_a_difference_leaves_upstream_s_helper_bound(self, monkeypatch):
        monkeypatch.setattr(
            sk, "differs_from_mlx", lambda context, gpu: "3 values differ"
        )
        # What an earlier model's check, up to its own context, left bound.
        monkeypatch.setattr(language, "scaled_dot_product_attention", object())
        assert sk.install_shared_kv_attention(CONTEXT) == "3 values differ"
        assert (
            language.scaled_dot_product_attention is base.scaled_dot_product_attention
        )

    def test_rebinds_gemma_s_helper_and_nothing_else(self):
        assert sk.install_shared_kv_attention(CONTEXT) is None
        assert (
            language.scaled_dot_product_attention
            is not base.scaled_dot_product_attention
        )

    def test_a_call_in_scope_is_mlx_s_bit_for_bit(self):
        q, k, v = qkv(27001)
        sk.install_shared_kv_attention(CONTEXT)
        got = language.scaled_dot_product_attention(
            q, k, v, cache=None, scale=SCALE, mask=None
        )
        assert sk.differing_bits(got, stock(q, k, v)) == 0


class TestScope:
    @pytest.fixture
    def kernel_calls(self, monkeypatch):
        calls = []
        real = sk.shared_kv_attention

        def spy(*args):
            calls.append(args)
            return real(*args)

        sk.install_shared_kv_attention(CONTEXT)
        monkeypatch.setattr(sk, "shared_kv_attention", spy)
        return calls

    def call(self, q, k, v, cache=None, mask=None, sinks=None):
        return language.scaled_dot_product_attention(
            q, k, v, cache=cache, scale=SCALE, mask=mask, sinks=sinks
        )

    def test_takes_the_full_attention_decode_step(self, kernel_calls):
        self.call(*qkv(LEAST))
        assert len(kernel_calls) == 1

    @pytest.mark.parametrize(
        "case",
        [
            "fewer keys than mlx's two-pass kernel takes",
            "several query tokens",
            "a mask",
            "head size 256",
            "four query heads to a KV head",
            "sinks",
        ],
    )
    def test_everything_else_goes_to_upstream(self, kernel_calls, case):
        mask = sinks = None
        if case == "fewer keys than mlx's two-pass kernel takes":
            q, k, v = qkv(LEAST - 1)
        elif case == "several query tokens":
            q, k, v = qkv(LEAST, q_len=2)
            mask = "causal"
        elif case == "a mask":
            q, k, v = qkv(LEAST)
            mask = mx.ones((1, 1, 1, LEAST), dtype=mx.bool_)
        elif case == "head size 256":
            q, k, v = qkv(LEAST, dim=256)
        elif case == "four query heads to a KV head":
            q, k, v = qkv(LEAST, heads=8)
        else:
            q, k, v = qkv(LEAST)
            sinks = mx.zeros((HQ,), dtype=q.dtype)
        expected = base.scaled_dot_product_attention(
            q, k, v, cache=None, scale=SCALE, mask=mask, sinks=sinks
        )
        got = self.call(q, k, v, mask=mask, sinks=sinks)
        assert kernel_calls == []
        assert sk.differing_bits(got, expected) == 0

    @pytest.mark.parametrize("which", ["keys", "values"])
    def test_a_key_or_value_head_size_other_than_512_is_not_taken(self, which):
        q, k, v = qkv(LEAST)
        other = mx.zeros((*k.shape[:3], 256), dtype=k.dtype)
        k, v = (other, v) if which == "keys" else (k, other)
        assert not sk.taken(q, k, v, None, None, GPU)

    def test_quantized_caches_keep_upstream_s_path(self, monkeypatch):
        calls = []

        def spy(*args):
            calls.append(args)
            return "upstream"

        monkeypatch.setattr(base, "scaled_dot_product_attention", spy)
        monkeypatch.setattr(
            "locus.analysis.mlx.patching.expect_source", lambda *a, **kw: None
        )

        class QuantizedCache:
            bits = 8

        sk.install_shared_kv_attention(CONTEXT)
        q, k, v = qkv(LEAST)
        assert self.call(q, k, v, cache=QuantizedCache()) == "upstream"
        assert len(calls) == 1
