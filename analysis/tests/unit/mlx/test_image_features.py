"""Unit tests for the per-image vision encode and its kept features — no model checkpoint, no server.

The identity tests run a tiny randomly-initialized VisionModel through the real upstream tower code. The patch rests on two claims, each asserted against the actual math: the tower processes images independently, so each image alone is what the whole batch gives for it, to float rounding; and an image encoded alone is a fixed fact about that image, so whatever the kept set held before a request, the request is handed the same bits, exactly.
"""

import locus.analysis.mlx.image_features as features
import mlx.core as mx
import pytest
from locus.analysis.mlx.image_features import (
    KeptFeatures,
    image_key,
    install_image_features,
)
from locus.evidence.refusal import Refused
from mlx_vlm.models.qwen3_vl.config import VisionConfig
from mlx_vlm.models.qwen3_vl.vision import VisionModel


def _counts(record):
    return {"images": record["images"], "encoded": record["encoded"]}


@pytest.fixture(autouse=True)
def restore_call():
    original = VisionModel.__call__
    yield
    VisionModel.__call__ = original


def tokens(seed: int, count: int = 4) -> tuple:
    return (mx.random.uniform(shape=(count, 8), key=mx.random.key(seed)),)


class Encoder:
    """Stands in for one request's encode: image i's features are tokens(seeds[i]), and every call is recorded."""

    def __init__(self, seeds, count=4):
        self.seeds, self.count, self.calls = seeds, count, []

    def __call__(self, index):
        self.calls.append(index)
        return tokens(self.seeds[index], self.count)


def keys(seeds):
    return [bytes([seed]) for seed in seeds]


class TestImageKey:
    def test_the_same_inputs_give_the_same_key(self):
        pixels = mx.random.uniform(shape=(6, 4), key=mx.random.key(0))
        grid = mx.array([1, 2, 3], dtype=mx.int32)
        assert image_key(pixels, grid) == image_key(
            pixels + 0, mx.array([1, 2, 3], dtype=mx.int32)
        )

    def test_any_difference_the_encode_reads_changes_the_key(self):
        pixels = mx.random.uniform(shape=(6, 4), key=mx.random.key(0))
        grid = mx.array([1, 2, 3], dtype=mx.int32)
        base = image_key(pixels, grid)
        nudged = mx.array(pixels)
        nudged[5, 3] = nudged[5, 3] + 1e-3
        assert image_key(nudged, grid) != base, "one value"
        assert image_key(pixels.reshape(4, 6), grid) != base, "the shape"
        assert image_key(pixels.astype(mx.float16), grid) != base, "the dtype"
        assert image_key(pixels, mx.array([1, 3, 2], dtype=mx.int32)) != base, (
            "the layout"
        )
        assert image_key(pixels, None) != base, "an input left out"

    def test_bfloat16_is_hashed_by_its_exact_values(self):
        pixels = mx.random.uniform(shape=(6, 4), key=mx.random.key(0)).astype(
            mx.bfloat16
        )
        nudged = mx.array(pixels)
        nudged[0, 0] = nudged[0, 0] * 1.01
        assert image_key(pixels) == image_key(pixels + 0)
        assert image_key(nudged) != image_key(pixels)


class TestKeptFeatures:
    def test_a_kept_image_is_handed_back_as_it_was_stored_and_not_encoded_again(self):
        kept = KeptFeatures(bound=100)
        first = Encoder([1, 2])
        stored = kept.of(keys([1, 2]), first)
        second = Encoder([1, 2, 3])
        got = kept.of(keys([1, 2, 3]), second)
        assert second.calls == [2]
        assert got[0] is stored[0] and got[1] is stored[1]
        assert mx.array_equal(got[2][0], tokens(3)[0])

    def test_features_come_back_in_request_order_whatever_was_kept(self):
        kept = KeptFeatures(bound=100)
        kept.of(keys([3, 1]), Encoder([3, 1]))
        got = kept.of(keys([1, 2, 3, 1]), Encoder([1, 2, 3, 1]))
        for part, seed in zip(got, [1, 2, 3, 1]):
            assert mx.array_equal(part[0], tokens(seed)[0])

    def test_an_image_a_request_carries_twice_is_encoded_once(self):
        kept = KeptFeatures(bound=100)
        encoder = Encoder([5, 6, 5])
        got = kept.of(keys([5, 6, 5]), encoder)
        assert encoder.calls == [0, 1]
        assert got[2] is got[0]

    def test_the_least_recently_used_image_leaves_first(self):
        kept = KeptFeatures(bound=12)
        kept.of(keys([1, 2, 3]), Encoder([1, 2, 3]))
        kept.of(keys([1]), Encoder([1]))
        kept.of(keys([4]), Encoder([4]))
        assert kept.tokens == 12
        again = Encoder([1, 2, 3, 4])
        kept.of(keys([1, 3, 4]), again)
        assert again.calls == [], "1 was used after 2, so 2 left when 4 arrived"
        last = Encoder([2])
        kept.of(keys([2]), last)
        assert last.calls == [0]

    def test_a_request_over_the_bound_still_gets_every_image(self):
        """The bound limits what is kept, never what a request is handed: its earliest images leave the set while its later ones encode, and the call still returns them all."""
        kept = KeptFeatures(bound=8)
        seeds = [1, 2, 3, 4, 5]
        got = kept.of(keys(seeds), Encoder(seeds))
        assert kept.tokens == 8
        for part, seed in zip(got, seeds):
            assert mx.array_equal(part[0], tokens(seed)[0])
        again = Encoder(seeds)
        kept.of(keys(seeds), again)
        assert again.calls == [0, 1, 2, 3, 4], (
            "each lookup finds its image evicted by the ones encoded just before it"
        )

    def test_a_bound_of_nothing_keeps_nothing(self):
        kept = KeptFeatures(bound=0)
        kept.of(keys([1, 2]), Encoder([1, 2]))
        again = Encoder([1, 2])
        kept.of(keys([1, 2]), again)
        assert kept.tokens == 0
        assert again.calls == [0, 1]

    def test_tokens_are_counted_along_the_second_to_last_axis(self):
        kept = KeptFeatures(bound=100)
        kept.of([b"a"], lambda i: (mx.zeros((1, 7, 8)),))
        kept.of([b"b"], lambda i: (mx.zeros((5, 8)), mx.zeros((5, 8))))
        assert kept.tokens == 12

    def test_the_call_reports_what_it_encoded(self, monkeypatch):
        monkeypatch.setattr(features, "last_encode", {"images": 0, "encoded": 0})
        kept = KeptFeatures(bound=100)
        kept.of(keys([1, 2]), Encoder([1, 2]))
        assert _counts(features.last_encode) == {"images": 2, "encoded": 2}
        kept.of(keys([1, 2, 3]), Encoder([1, 2, 3]))
        assert _counts(features.last_encode) == {"images": 3, "encoded": 1}


class TestInstall:
    def test_refuses_boot_on_upstream_source_drift(self, monkeypatch):
        monkeypatch.setattr(features, "EXPECTED_CALL_SHA256", "0" * 64)
        before = VisionModel.__call__
        with pytest.raises(Refused, match="upstream drift"):
            install_image_features(KeptFeatures(1000))
        assert VisionModel.__call__ is before

    def test_installs_against_the_pinned_upstream(self):
        before = VisionModel.__call__
        install_image_features(KeptFeatures(1000))
        assert VisionModel.__call__ is not before


def tiny_vision_model(deepstack=(0,)):
    config = VisionConfig(
        model_type="qwen3_vl",
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        out_hidden_size=32,
        num_heads=4,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_channels=3,
        num_position_embeddings=64,
        deepstack_visual_indexes=list(deepstack),
    )
    return VisionModel(config)


def patch_rows(rows, seed=0):
    """Each image's own patch rows, one array per (t, h, w) grid row, seeded by its position in `rows`."""
    patch_dim = 3 * 2 * 16 * 16
    return [
        mx.random.normal((t * h * w, patch_dim), key=mx.random.key(seed + i))
        for i, (t, h, w) in enumerate(rows)
    ]


def batch(images, rows, order):
    """The tower's inputs for the images at `order`: their patch rows concatenated, and their grid rows."""
    return (
        mx.concatenate([images[i] for i in order], axis=0),
        mx.array([list(rows[i]) for i in order], dtype=mx.int32),
    )


def same(got, ref) -> bool:
    merged, deep = got
    merged_ref, deep_ref = ref
    return (
        bool(mx.array_equal(merged, merged_ref))
        and len(deep) == len(deep_ref)
        and all(bool(mx.array_equal(a, b)) for a, b in zip(deep, deep_ref))
    )


ROWS = [(1, 4, 4), (1, 8, 4), (1, 6, 6), (1, 4, 8), (1, 4, 4)]


class TestOutputIdentity:
    def test_each_image_alone_is_what_the_whole_batch_gives(self):
        model = tiny_vision_model()
        images = patch_rows(ROWS)
        pixels, grid = batch(images, ROWS, range(len(ROWS)))
        reference = VisionModel.__call__(model, pixels, grid)
        mx.eval(reference[0], *reference[1])

        install_image_features(KeptFeatures(10_000))
        merged, deep = model(pixels, grid)
        assert merged.shape == reference[0].shape
        assert mx.allclose(merged, reference[0], atol=1e-5, rtol=1e-5)
        assert len(deep) == len(reference[1])
        for got, ref in zip(deep, reference[1]):
            assert got.shape == ref.shape
            assert mx.allclose(got, ref, atol=1e-5, rtol=1e-5)

    def test_one_image_and_a_model_without_deepstack(self):
        model = tiny_vision_model(deepstack=())
        images = patch_rows(ROWS[:1], seed=3)
        pixels, grid = batch(images, ROWS, [0])
        reference = VisionModel.__call__(model, pixels, grid)

        install_image_features(KeptFeatures(10_000))
        merged, deep = model(pixels, grid)
        assert mx.array_equal(merged, reference[0])
        assert deep == []

    def test_a_call_without_a_grid_goes_to_upstream_as_it_came(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            VisionModel, "__call__", lambda self, *a, **k: seen.append(a) or "upstream"
        )
        from locus.analysis.mlx import patching

        # The stand-in has its own source, so the pin is lifted for it.
        monkeypatch.setattr(patching, "expect_source", lambda *a, **k: None)
        install_image_features(KeptFeatures(10_000))
        assert VisionModel.__call__(object(), "pixels", None) == "upstream"
        assert seen == [("pixels", None)]


class TestHistoryNeverChangesWhatARequestIsHanded:
    """Every request below is answered twice: by a tower that keeps nothing, and by one whose kept set holds whatever the requests before it left. The two must agree bit for bit."""

    def serve(self, model, images, bound, requests):
        install_image_features(KeptFeatures(bound))
        try:
            out = []
            for order in requests:
                merged, deep = model(*batch(images, ROWS, order))
                mx.eval(merged, *deep)
                out.append((merged, deep))
            return out
        finally:
            VisionModel.__call__ = self.upstream

    @pytest.fixture(autouse=True)
    def upstream_call(self):
        self.upstream = VisionModel.__dict__["__call__"]

    def check(self, bound, requests):
        model = tiny_vision_model()
        images = patch_rows(ROWS)
        fresh = self.serve(model, images, 0, requests)
        kept = self.serve(model, images, bound, requests)
        for i, (got, ref) in enumerate(zip(kept, fresh)):
            assert same(got, ref), f"request {i + 1} of {requests}"

    def test_a_later_turn_of_the_same_conversation(self):
        self.check(10_000, [[0, 1, 2], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])

    def test_other_images_already_kept(self):
        self.check(10_000, [[3, 4], [0, 1, 2], [0, 1, 2, 3]])

    def test_the_same_images_in_another_order(self):
        self.check(10_000, [[0, 1, 2, 3], [3, 1, 0, 2], [2, 3]])

    def test_an_image_twice_in_one_request(self):
        self.check(10_000, [[0, 1, 0, 2, 0], [1, 1]])

    def test_eviction_in_the_middle_of_a_request_and_a_request_after_its_images_left(
        self,
    ):
        """Merged tokens per image are 4, 8, 9, 8, 4: under a bound of 16 the second request's own earliest images leave while its later ones encode, and the third arrives to find only some of its images kept."""
        self.check(16, [[4], [0, 1, 2, 3], [0, 1, 2, 3], [4, 0], [3, 2, 1, 0, 4]])

    def test_the_kept_run_did_skip_encodes(self):
        """Guards the checks above against passing because nothing was ever kept."""
        model = tiny_vision_model()
        images = patch_rows(ROWS)
        install_image_features(KeptFeatures(10_000))
        model(*batch(images, ROWS, [0, 1, 2]))
        assert _counts(features.last_encode) == {"images": 3, "encoded": 3}
        model(*batch(images, ROWS, [2, 0, 3]))
        assert _counts(features.last_encode) == {"images": 3, "encoded": 1}
