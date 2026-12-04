"""Decode Gemma 4's full-attention layers with each KV head's keys and values loaded once for the query heads that share it.

Gemma 4's full-attention layers have a head size of 512 and, in every size but E4B (which has four), eight query heads to each KV head. A decode step reads such a layer through mlx's two-pass single-query kernel, whose first pass gives every query head its own group of GPU threads, and each group loads the keys and values it reads from device memory itself: the eight groups of one KV head load the same bytes eight times. At this shape those loads are the cost of the layer's step, and they grow with the keys, while the rest of a decode step does not grow with the context (the weights it reads are fixed, and the sliding layers read a window): the longer the context, the more of each token's time the full-attention layers take.

The kernels here are mlx's own two (mlx/backend/metal/kernels/sdpa_vector.h, `sdpa_vector_2pass_1` and `sdpa_vector_2pass_2`, at mlx 0.32.5, for a call with no window) with one change to the first: the threads of one KV head's groups load each step's four key rows and four value rows into threadgroup memory once, and every query head's group reads them from there. Everything that decides the result is mlx's: which keys each block walks and in what order, the block count mlx picks for the GPU's class and the key count, the float32 score summed across a group's 32 threads, the running softmax through `fast::exp`, the block's partial output rounded to the model's dtype, and the second pass that combines the blocks. The output is therefore mlx's bit for bit, from an eighth of the loads.

Bit equality rests on three things mlx does not promise: its kernel's source, its block-count rule, and a row of 32 threads being one SIMD group. None can be read from the installed mlx, whose kernels ship compiled. So before each load of a Gemma 4 model the server runs these kernels beside mlx's own call, up to that model's context (`differs_from_mlx`), and serves through them only when every output is the same bits. On a difference, or where the GPU cannot run them, the server serves through mlx's call, which is the behavior being reproduced, and its log says so.

A call is taken only where all of this holds, and every other call goes to upstream's helper unchanged: one query token in one row, no mask and no sinks, a plain cache, a head size of 512 with eight query heads to a KV head, and a key count at which mlx itself takes the two-pass kernel (`two_pass_min_keys`).

The patch point is gemma4.language's binding of base.scaled_dot_product_attention, the name Gemma 4's attention calls. It is keyed to the helper's exact source and to the attention call that reaches it by that name, so on drift in either the model is refused (patching.py owns that policy).
"""

EXPECTED_HELPER_SHA256 = (
    "9b12ea1ee54be83003091a88dd8657b1448e1a68681dd791e69fbe971cd27cb5"
)
EXPECTED_ATTENTION_CALL_SHA256 = (
    "0eed7a3059e39eb7c2fabc4f63031d12895c7e12f8370bdd1ffa0fff06efe63b"
)

# The shape whose query-head groups make the stock kernel's repeated loads the cost of the step.
HEAD_DIM = 512
QUERY_HEADS_PER_KV_HEAD = 8

# Key rows staged per step: the four mlx's first pass loads before it scores any of them.
ROWS_PER_STEP = 4

_FIRST_PASS = """
    constexpr int BD = 32;
    constexpr int per_thread = D / BD;
    constexpr int THREADS = BD * G;
    constexpr int LOADS = ROWS * D / THREADS;
    typedef float U;

    uint simd_lid = thread_index_in_simdgroup;
    uint3 tidtg = thread_position_in_threadgroup;
    uint3 tid = threadgroup_position_in_grid;
    uint3 tpg = threadgroups_per_grid;

    const int N = k_shape[2];
    const int blocks = tpg.z;
    const int kv_head_idx = tid.x;
    const int block_idx = tid.z;
    const int q_head_idx = G * kv_head_idx + tidtg.y;

    const device T* queries = q + q_head_idx * q_strides[1] + simd_lid * per_thread * q_strides[3];
    const device T* keys = k + kv_head_idx * k_strides[1];
    const device T* values = v + kv_head_idx * v_strides[1];

    thread U qr[per_thread];
    thread U o[per_thread] = {0};
    for (int i = 0; i < per_thread; i++) {
      qr[i] = static_cast<U>(scale[0]) * queries[i * q_strides[3]];
    }

    U max_score = Limits<U>::finite_min;
    U sum_exp_score = 0;

    threadgroup T k_rows[ROWS * D];
    threadgroup T v_rows[ROWS * D];
    const int first = (tidtg.y * BD + simd_lid) * LOADS;
    const int row = first / D;
    const int column = first % D;
    // A row whose elements are adjacent in memory, as a cache's are, loads as one run rather than an element at a time through the stride.
    const bool dense_rows = k_strides[3] == 1 && v_strides[3] == 1;

    for (int i = block_idx; i < N; i += blocks * ROWS) {
      const int rows = min(ROWS, (N - i + blocks - 1) / blocks);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (row < rows) {
        const device T* kp = keys + (size_t)(i + row * blocks) * k_strides[2];
        const device T* vp = values + (size_t)(i + row * blocks) * v_strides[2];
        if (dense_rows) {
          kp += column;
          vp += column;
          for (int c = 0; c < LOADS; c++) {
            k_rows[first + c] = kp[c];
          }
          for (int c = 0; c < LOADS; c++) {
            v_rows[first + c] = vp[c];
          }
        } else {
          for (int c = 0; c < LOADS; c++) {
            k_rows[first + c] = kp[(column + c) * k_strides[3]];
          }
          for (int c = 0; c < LOADS; c++) {
            v_rows[first + c] = vp[(column + c) * v_strides[3]];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int t = 0; t < rows; t++) {
        const threadgroup T* kt = k_rows + t * D + simd_lid * per_thread;
        const threadgroup T* vt = v_rows + t * D + simd_lid * per_thread;
        U score = 0;
        for (int j = 0; j < per_thread; j++) {
          score += qr[j] * static_cast<U>(kt[j]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < per_thread; j++) {
          o[j] = o[j] * factor + exp_score * static_cast<U>(vt[j]);
        }
      }
    }

    if (simd_lid == 0) {
      sums[q_head_idx * blocks + block_idx] = sum_exp_score;
      maxs[q_head_idx * blocks + block_idx] = max_score;
    }
    device T* out = partials + (q_head_idx * blocks + block_idx) * D + simd_lid * per_thread;
    for (int i = 0; i < per_thread; i++) {
      out[i] = static_cast<T>(o[i]);
    }
"""

_SECOND_PASS = """
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;
    const int blocks = maxs_shape[1];
    const int head_idx = threadgroup_position_in_grid.x;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const device T* part = partials + head_idx * blocks * D + simd_gid * D + simd_lid * elem_per_thread;
    const device float* sum = sums + head_idx * blocks;
    const device float* mxs = maxs + head_idx * blocks;
    device T* outp = out + head_idx * D + simd_gid * elem_per_thread;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < blocks / BN; ++b) {
      max_score = max(max_score, mxs[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < blocks / BN; ++b) {
      U factor = fast::exp(mxs[simd_lid + BN * b] - max_score);
      sum_exp_score += factor * sum[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < blocks / BN; ++b) {
      U factor = fast::exp(mxs[simd_gid] - max_score);
      for (int i = 0; i < elem_per_thread; i++) {
        o[i] += factor * static_cast<U>(part[i]);
      }
      mxs += BN;
      part += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
      outputs[simd_lid * BD + simd_gid] = o[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
      o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
      for (int i = 0; i < elem_per_thread; i++) {
        outp[i] = static_cast<T>(o[i]);
      }
    }
"""

_HEADER = "#include <metal_simdgroup>\nusing namespace metal;\n"

_kernels = None


def _compiled():
    global _kernels
    if _kernels is None:
        import mlx.core as mx

        _kernels = (
            mx.fast.metal_kernel(
                name="locus_shared_kv_first_pass",
                input_names=["q", "k", "v", "scale"],
                output_names=["partials", "sums", "maxs"],
                source=_FIRST_PASS,
                header=_HEADER,
                ensure_row_contiguous=False,
            ),
            mx.fast.metal_kernel(
                name="locus_shared_kv_second_pass",
                input_names=["partials", "sums", "maxs"],
                output_names=["out"],
                source=_SECOND_PASS,
                header=_HEADER,
            ),
        )
    return _kernels


def _dtypes() -> tuple:
    """The dtypes mlx builds its two-pass kernel for."""
    import mlx.core as mx

    return (mx.bfloat16, mx.float16, mx.float32)


def gpu_class() -> str:
    """The last letter of the GPU's architecture name, which mlx's single-query dispatch and its block count branch on."""
    import mlx.core as mx

    return mx.device_info()["architecture"][-1]


def two_pass_min_keys(gpu: str) -> int:
    """The fewest keys at which mlx reads a single query token with fewer KV heads than query heads through its two-pass kernel, on a GPU of this class (ScaledDotProductAttention::eval_gpu); below it mlx takes its one-pass kernel."""
    return 1024 if gpu in ("d", "s") else 4096


def two_pass_blocks(gpu: str, keys: int, simdgroups: int) -> int:
    """mlx's block count for its two-pass kernel (sdpa_vector_2pass in mlx/backend/metal/scaled_dot_product_attention.cpp): by GPU class, key count, and the SIMD groups in a threadgroup, which for one query token is the query heads to a KV head. Its MLX_SDPA_BLOCKS configuration overrides it, rounded up to a multiple of 32, read where mlx reads it (mlx.core.config)."""
    if gpu == "s":
        blocks = 64
        if keys > 1024 and simdgroups > 4:
            if keys <= 8192:
                blocks = 128
            elif keys <= 32768:
                blocks = 256
            elif keys <= 65536:
                blocks = 512
            else:
                blocks = 1024
    elif gpu == "d":
        blocks = 128
        if simdgroups <= 2 and keys > 8192:
            blocks = 256
        elif simdgroups >= 6:
            if 16384 <= keys < 65536:
                blocks = 512
            elif keys >= 65536:
                blocks = 1024
    else:
        blocks = 64 if simdgroups >= 4 else 32
    import mlx.core as mx

    override = mx.config.get("MLX_SDPA_BLOCKS", 0)
    if override > 0:
        blocks = (override + 31) // 32 * 32
    return blocks


def taken(queries, keys, values, mask, sinks, gpu: str) -> bool:
    """Whether a call is one this module reads: the module docstring's scope."""
    if mask is not None or sinks is not None:
        return False
    if queries.ndim != 4 or queries.shape[0] != 1 or queries.shape[2] != 1:
        return False
    return (
        queries.dtype in _dtypes()
        and keys.dtype == queries.dtype
        and values.dtype == queries.dtype
        and queries.shape[3] == HEAD_DIM
        and keys.shape[3] == HEAD_DIM
        and values.shape[3] == HEAD_DIM
        and queries.shape[1] == QUERY_HEADS_PER_KV_HEAD * keys.shape[1]
        and keys.shape[2] >= two_pass_min_keys(gpu)
    )


def shared_kv_attention(queries, keys, values, scale: float, gpu: str):
    """One query token's attention over `keys` and `values`, (1, KV heads, keys, head size), for queries (1, query heads, 1, head size): mlx's two-pass computation with each KV head's rows loaded once."""
    import mlx.core as mx

    first_pass, second_pass = _compiled()
    _, heads, _, dim = queries.shape
    kv_heads, n = keys.shape[1], keys.shape[2]
    group = heads // kv_heads
    blocks = two_pass_blocks(gpu, n, group)
    partials, sums, maxs = first_pass(
        inputs=[queries, keys, values, mx.array([scale], dtype=mx.float32)],
        template=[
            ("T", queries.dtype),
            ("D", dim),
            ("G", group),
            ("ROWS", ROWS_PER_STEP),
        ],
        grid=(32 * kv_heads, group, blocks),
        threadgroup=(32, group, 1),
        output_shapes=[(heads, blocks, dim), (heads, blocks), (heads, blocks)],
        output_dtypes=[queries.dtype, mx.float32, mx.float32],
    )
    (out,) = second_pass(
        inputs=[partials, sums, maxs],
        template=[("T", queries.dtype), ("D", dim)],
        grid=(1024 * heads, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, heads, 1, dim)],
        output_dtypes=[queries.dtype],
    )
    return out


def differing_bits(a, b) -> int:
    """How many elements of two same-shaped arrays of one dtype differ in any bit."""
    import mlx.core as mx

    raw = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return int(mx.sum(a.view(raw) != b.view(raw)).item())


def check_key_counts(gpu: str, group: int, context_tokens: int) -> list[int]:
    """The key counts differs_from_mlx runs, derived from this module's copy of mlx's rules for one GPU class and one count of query heads to a KV head, over every count a call can be taken at: from two_pass_min_keys to the card's context.

    two_pass_blocks is constant over stretches of key counts. For each stretch: its first and last count, which put a run on both sides of every switch of the block count and at the fewest and the most keys taken; and its last two counts that leave the walk partway through a step, one where a block ends one or two rows into a step and one where it ends three rows in or on a full step, so the rows left over at a block's end take every value they can."""
    counts = set()
    start = two_pass_min_keys(gpu)
    while start <= context_tokens:
        blocks = two_pass_blocks(gpu, start, group)
        end = start
        while end < context_tokens and two_pass_blocks(gpu, end + 1, group) == blocks:
            end += 1
        counts |= {start, end}
        step = ROWS_PER_STEP * blocks
        for left_over in (blocks + 1, 3 * blocks + 1):
            n = end - (end - left_over) % step
            if n >= start:
                counts.add(n)
        start = end + 1
    return sorted(counts)


def differs_from_mlx(context_tokens: int, gpu: str | None = None) -> str | None:
    """Run the kernels beside mlx's own call and say where their outputs first differ in any bit, or None when none does.

    What this module copies from mlx is a choice at each of four points, and a run here stands on each side of every one. Whether mlx takes its two-pass kernel: the fewest keys taken is run. The block count: every stretch of key counts over which the copied rule is constant is run at its first and last count, up to `context_tokens`, the most keys a decode step can hold. The walk: a block's keys are read four rows to a step, and within a stretch a run differs from another only in how many whole steps each block takes and how many rows its last step holds, so check_key_counts picks counts that leave one, two, three and no rows over, at the stretch's long end, where the walk also reaches the highest addresses. The arithmetic: each dtype mlx builds its kernel for is run, with the last key drawing about a third of every head's attention, so a key the walk missed, read twice, or read from the wrong row changes the output. The inputs come as a decode step's do: the queries a transposed view, the keys and values a prefix of a longer buffer. The KV head count only repeats the same threadgroups across the grid, and two are run.

    A switch in mlx's own rule that this copy lacks is found where it changes the block count at one of those key counts.

    The buffers are the cost: a key and a value buffer of the context for two KV heads, 1 GiB each in float32 at a 262,144-token context, plus each run's working set, all released before it returns, ahead of the model's load."""
    import mlx.core as mx

    gpu = gpu or gpu_class()
    kv_heads = 2
    heads = QUERY_HEADS_PER_KV_HEAD * kv_heads
    counts = check_key_counts(gpu, QUERY_HEADS_PER_KV_HEAD, context_tokens)
    if not counts:
        return None
    try:
        return _first_difference(mx, gpu, heads, kv_heads, counts)
    finally:
        # A buffer returns to mlx's cache only once the GPU work reading it has completed.
        mx.synchronize()
        mx.clear_cache()


def _first_difference(mx, gpu: str, heads: int, kv_heads: int, counts) -> str | None:
    scale = HEAD_DIM**-0.5
    k_key, v_key, q_key = mx.random.split(mx.random.key(0), 3)
    rows = counts[-1] + 256
    noise = mx.random.normal((1, 1, heads, HEAD_DIM), key=q_key)
    for dtype in _dtypes():
        key_buffer = mx.random.normal(
            (1, kv_heads, rows, HEAD_DIM), dtype=dtype, key=k_key
        )
        value_buffer = mx.random.normal(
            (1, kv_heads, rows, HEAD_DIM), dtype=dtype, key=v_key
        )
        for n in counts:
            keys = key_buffer[:, :, :n]
            values = value_buffer[:, :, :n]
            # A query along the last key scores log(keys) above the rest, whose scores have unit spread, so that key holds a share of the attention that does not shrink with the count.
            last = mx.repeat(
                key_buffer[:, :, n - 1].astype(mx.float32),
                QUERY_HEADS_PER_KV_HEAD,
                axis=1,
            )[:, None]
            queries = (
                (noise + last * (mx.log(mx.array(float(n))) * scale))
                .astype(dtype)
                .transpose(0, 2, 1, 3)
            )
            what = f"{dtype} at {n} keys on a class-{gpu!r} GPU"
            if not taken(queries, keys, values, None, None, gpu):
                raise RuntimeError(
                    f"shared-KV check built a call outside the scope it checks: {what}"
                )
            expected = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=scale, mask=None
            )
            try:
                got = shared_kv_attention(queries, keys, values, scale, gpu)
                mx.eval(got)
            except (RuntimeError, ValueError) as error:
                return f"the kernels did not run for {what} ({type(error).__name__}: {error})"
            differing = differing_bits(got, expected)
            if differing:
                return f"{differing} of {got.size} output values differ from mlx's for {what}"
        del key_buffer, value_buffer, keys, values, expected, got
        mx.synchronize()
        mx.clear_cache()
    return None


def install_shared_kv_attention(context_tokens: int) -> str | None:
    """Rebind Gemma 4's attention helper to one that reads the calls in scope through the shared-load kernels, when differs_from_mlx finds no difference up to `context_tokens` keys; return what it found otherwise, with the binding on upstream's helper, whatever an earlier model's check left there. On source drift, refuse (patching.py)."""
    from mlx_vlm.models import base
    from mlx_vlm.models.gemma4 import language

    from .patching import expect_source

    expect_source(
        "shared-KV attention",
        "base.scaled_dot_product_attention",
        base.scaled_dot_product_attention,
        EXPECTED_HELPER_SHA256,
        "The wrapper hands every call it does not take to this helper and takes plain-cache "
        "calls from it — re-verify the helper's plain-cache branch and its quantized and "
        "TurboQuant routing against the installed version, then re-pin.",
    )
    expect_source(
        "shared-KV attention",
        "gemma4 Attention.__call__",
        language.Attention.__call__,
        EXPECTED_ATTENTION_CALL_SHA256,
        "The patch reaches Gemma 4's attention only through the module-level "
        "scaled_dot_product_attention name this call uses, with the cache's keys and values "
        "as fetched — re-verify the call still reads every attention through that name, then "
        "re-pin.",
    )
    original = base.scaled_dot_product_attention
    language.scaled_dot_product_attention = original
    gpu = gpu_class()
    difference = differs_from_mlx(context_tokens, gpu)
    if difference is not None:
        return difference
    quantized = (base.TurboQuantKVCache, base.BatchTurboQuantKVCache)

    def shared(queries, keys, values, cache, scale, mask, sinks=None):
        if (
            isinstance(cache, quantized)
            or hasattr(cache, "bits")
            or not taken(queries, keys, values, mask, sinks, gpu)
        ):
            return original(queries, keys, values, cache, scale, mask, sinks)
        return shared_kv_attention(queries, keys, values, scale, gpu)

    language.scaled_dot_product_attention = shared
    return None
