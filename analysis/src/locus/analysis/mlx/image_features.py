"""Each image of a request is encoded alone, and an image the server has already encoded is not encoded again.

Upstream encodes a request's entire vision batch as one graph: qwen3_vl's get_input_embeddings hands every image's patches to VisionModel.__call__ in a single call, so the encode's command buffer grows with the request's total pixels, and past the machine's wired headroom Metal fails it, and the request with it. Its feature cache keys a request's whole image set, so a conversation's next turn, which sends the same images and a few more, encodes every one of them again.

Here an image is encoded by itself: upstream's own __call__ over that image's patch rows and grid row, materialized, the allocator's cache released, before the next image starts. One image is the smallest encode there is, so its transient is the floor of the peak. Encoded alone, an image's features are a fixed fact about that image — the same input through the same computation, whatever else the request carries — so they are kept (KeptFeatures) under a hash of everything its encode read (image_key), and a request takes each of its images from the kept set or encodes it, in order, through one loop (KeptFeatures.of). What the server served before decides only whether a lookup hits, never what a hit returns, so every conversation on the loaded model shares the one set, which starts empty with each model's load: a conversation's next turn encodes only the images it adds, and another analysis running between its turns changes nothing it is handed.

The kept set holds at most one context of image tokens, the least recently used image leaving first. The bound follows the model and not a fixed size, because a fixed size is a lot on one machine and little for another model: a machine that serves this model at this context already holds that context's KV, beside which one context of image features is small. It is also the floor: no request carries more image tokens than the context, so an analysis's own images always fit and its next turn finds them. More would matter only to analyses running at once whose images together overflow one context, and would hold their features live beside the weights and the KV cache while the requests are at their largest and memory at its tightest (4 KiB per image token for Qwen3.6-35B-A3B, 1 GiB for a full 262,144-token context; 2.25 KiB and 0.6 GiB for Gemma 4 26B-A4B). Past the bound those analyses encode an evicted image again, which costs time and changes nothing they are handed.

An image alone encodes to what upstream's batch gives for it, to float rounding, because the pinned upstream source encodes every image independently: patch embedding, position-embedding interpolation, and the mergers are per-image (or per-token) operations concatenated across the batch; attention splits q/k/v at cu_seqlens and runs SDPA per image segment, so no information crosses image boundaries; and the rotary frequency table's rows are position-indexed values independent of the batch-max table height. An image's patch rows are sliced at offsets computed from grid_thw: mlx-vlm's own image processor (Qwen3VLImageProcessor) emits both, t*h*w rows per image in grid order, and upstream's encoder splits the rows by that same grid.

That independence is a property of the exact upstream source, so the patch is keyed to it: when the installed mlx-vlm's VisionModel.__call__ no longer hashes to the pinned version, the server refuses to boot (patching.py owns that policy). qwen3_5 and qwen3_5_moe inherit __call__ from qwen3_vl's VisionModel, so the one patch point covers the dense and MoE models alike. Gemma 4's encoder has its own patch (gemma4.py), over the same kept set. Upstream's whole-set cache is kept out of the embed step (serve.install_embed_step), so this is the one place a request's image features come from.
"""

import hashlib
from collections import OrderedDict

EXPECTED_CALL_SHA256 = (
    "31a29bbfcf8c415894dd66b137f9f71e4d4de210d9617753491d20e5dbebc8d4"
)

# What the last KeptFeatures.of call did, for the request's serve-log line (serve.install_embed_step),
# and the key of each of the request's images in order, which a held conversation matches on
# (held_turns.py): an image's token ids are its placeholder repeated, whatever it shows.
last_encode = {"images": 0, "encoded": 0, "keys": []}


def image_key(*inputs) -> bytes:
    """A hash of everything one image's encode reads: each input array's dtype, shape and bytes, in order; None for an input the encode is called without."""
    import mlx.core as mx
    import numpy as np

    digest = hashlib.sha256()
    for array in inputs:
        if array is None:
            digest.update(b"none")
            continue
        digest.update(f"{array.dtype}{tuple(array.shape)}".encode())
        # numpy has no bfloat16, and float32 holds every bfloat16 value exactly.
        exact = array.astype(mx.float32) if array.dtype == mx.bfloat16 else array
        digest.update(np.ascontiguousarray(np.asarray(exact)))
    return digest.digest()


class KeptFeatures:
    """Encoded images by image_key, least recently used first, holding at most `bound` image tokens. They are the loaded model's: a key says nothing of the model that encoded the image, so a model's load empties the set (reset)."""

    def __init__(self, bound: int):
        self.reset(bound)

    def reset(self, bound: int) -> None:
        self.bound = bound
        self.tokens = 0
        self._kept: OrderedDict[bytes, tuple] = OrderedDict()

    def of(self, keys: list[bytes], encode) -> list[tuple]:
        """Each image's features, in order: the kept ones, else `encode(index)`, a tuple of arrays whose first holds the image's tokens along its second-to-last axis, materialized with the allocator's cache released so each image's encode transient exists alone, then kept. Keeping one evicts the least recently used until the set is within its bound; what this call has already returned is the caller's whatever leaves the set."""
        import mlx.core as mx

        out, encoded = [], 0
        for index, key in enumerate(keys):
            value = self._kept.get(key)
            if value is None:
                value = tuple(encode(index))
                mx.eval(*value)
                mx.clear_cache()
                encoded += 1
                self._kept[key] = value
                self.tokens += value[0].shape[-2]
                while self.tokens > self.bound:
                    _, evicted = self._kept.popitem(last=False)
                    self.tokens -= evicted[0].shape[-2]
            else:
                self._kept.move_to_end(key)
            out.append(value)
        last_encode.update(images=len(keys), encoded=encoded, keys=list(keys))
        return out


def install_image_features(kept: KeptFeatures) -> None:
    """Replace qwen3_vl VisionModel.__call__ with the equivalent that encodes each image alone and keeps what it encodes in `kept`. On upstream source drift it refuses to boot (patching.py owns that policy)."""
    from mlx_vlm.models.qwen3_vl.vision import VisionModel

    from .patching import expect_source

    expect_source(
        "per-image vision encode",
        "VisionModel.__call__",
        VisionModel.__call__,
        EXPECTED_CALL_SHA256,
        "An image encoded alone is what the batch gives for it, and can be kept under a hash "
        "of its patch rows and grid row, only because the pinned source processes images "
        "independently and reads nothing else — re-verify both against the installed version, "
        "then re-pin.",
    )

    import mlx.core as mx

    original = VisionModel.__call__

    def per_image(self, hidden_states, grid_thw, **kwargs):
        if grid_thw is None:
            return original(self, hidden_states, grid_thw, **kwargs)
        rows = [tuple(int(v) for v in row) for row in grid_thw.tolist()]
        offsets = [0]
        for count in (t * h * w for t, h, w in rows):
            offsets.append(offsets[-1] + count)

        def patches(i):
            return hidden_states[offsets[i] : offsets[i + 1]]

        def alone(i):
            merged, deepstacks = original(
                self, patches(i), grid_thw[i : i + 1], **kwargs
            )
            return (merged, *deepstacks)

        parts = kept.of(
            [image_key(patches(i), grid_thw[i]) for i in range(len(rows))], alone
        )
        return (
            mx.concatenate([part[0] for part in parts], axis=0),
            [
                mx.concatenate(layer, axis=0)
                for layer in zip(*(part[1:] for part in parts))
            ],
        )

    VisionModel.__call__ = per_image
