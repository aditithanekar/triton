# ============================================================
# CUDA mental model mapping:
#   T.Kernel(m, b)         → gridDim = (m, b)   (one CTA per query position per batch)
#   threads=256            → blockDim = 256
#   T.alloc_shared(...)    → __shared__ memory   (fast SRAM, shared by all threads in a CTA)
#   T.alloc_fragment(...)  → registers           (private per-thread accumulator state)
#   T.Parallel(a, b)       → parallel for loop   (all iterations run simultaneously across threads)
#   T.Pipelined(n, ...)    → software-pipelined for loop (like a CUDA stream-pipelined loop)
#   T.gemm(a, b, c)        → c += a @ b          (warp-cooperative matrix multiply, like wmma/mma)
#   T.copy(src, dst)       → async memcpy        (global→shared or shared→global)
#   T.reduce_max/sum       → warp/block reduction (like __reduce_max_sync across the CTA)
# ============================================================

@tilelang.jit(pass_configs=pass_configs)
def sparse_attn_kernel(h: int, d: int, scale=None):
    """Sparse multi-head attention via index gathering + online softmax (FlashAttention-style).
    For each (batch, seq_pos), gathers top-k KV positions by index, computes attention
    with numerically stable running max/sum, and includes a learnable attn_sink bias."""

    # These are symbolic (runtime) dimension sizes — like template parameters that get
    # filled in from the actual tensor shapes at launch time.
    # In CUDA terms: you'd pass these as kernel arguments (int b, int m, int n, int topk).
    b = T.symbolic("b")      # batch size
    m = T.symbolic("m")      # query sequence length (number of query positions)
    n = T.symbolic("n")      # full KV sequence length (pool of tokens to select from)
    topk = T.symbolic("topk") # how many KV positions each query actually attends to (the sparse count)

    # softmax temperature: scale dot products by 1/sqrt(d) to prevent large magnitudes
    # same as in every transformer — keeps gradients stable
    if scale is None:
        scale = (1.0 / d) ** 0.5

    # pipeline depth — like having 2 in-flight async copies at once (double buffering)
    num_stages = 2
    # total threads per CTA (blockDim in CUDA terms)
    threads = 256
    # how many KV rows each CTA processes per loop iteration — the tile size along topk
    # think of it as: we process topk indices in chunks of 64 at a time
    block = 64
    # number of loop iterations = ceil(topk / block)
    # e.g. topk=256, block=64 → 4 iterations
    num_blocks = tilelang.cdiv(topk, block)

    @T.prim_func
    def sparse_attn_kernel_(
        # q: query tensor — shape [b, m, h, d]
        #   b=batch, m=query seq len, h=num heads, d=head dim
        q: T.Tensor[(b, m, h, d), BF16],
        # kv: combined key+value tensor — shape [b, n, d]
        #   NOTE: no head dimension — kv is shared across all heads (MLA-style)
        #   n = full KV sequence length (before sparse selection)
        kv: T.Tensor[(b, n, d), BF16],
        # o: output tensor — same shape as q
        o: T.Tensor[(b, m, h, d), BF16],
        # attn_sink: one learnable scalar bias per head — shape [h]
        #   added to the softmax denominator to prevent attention collapse on sparse inputs
        attn_sink: T.Tensor[(h,), FP32],
        # topk_idxs: for each (batch, query_pos), the indices of the topk KV tokens to attend to
        #   shape [b, m, topk] — these are indices into the n dimension of kv
        topk_idxs: T.Tensor[(b, m, topk), INT32],
    ):
        # Launch one CTA per (query_position, batch_element).
        # bx = query position index (0..m-1)
        # by = batch index (0..b-1)
        # Each CTA handles ALL h heads for its assigned (batch, query_pos) pair.
        # In CUDA: blockIdx.x = bx (query pos), blockIdx.y = by (batch)
        with T.Kernel(m, b, threads=threads) as (bx, by):

            # ----------------------------------------------------------------
            # SHARED MEMORY ALLOCATIONS (like __shared__ in CUDA)
            # Shared memory is fast SRAM shared by all 256 threads in this CTA.
            # ----------------------------------------------------------------

            # q tile for this CTA: all h heads, full head dim d
            # shape [h, d] — loaded once from global memory before the loop
            q_shared = T.alloc_shared((h, d), BF16)

            # one tile of KV rows: block=64 rows, each of size d
            # shape [block, d] — reloaded each loop iteration with new KV rows
            kv_shared = T.alloc_shared((block, d), BF16)

            # staging buffer to write output back to global memory
            # shape [h, d]
            o_shared = T.alloc_shared((h, d), BF16)

            # acc_s cast to BF16 for the second GEMM (value aggregation)
            # the GEMM units require BF16 inputs; acc_s is computed in FP32
            # shape [h, block]
            acc_s_cast = T.alloc_shared((h, block), BF16)

            # ----------------------------------------------------------------
            # REGISTER (FRAGMENT) ALLOCATIONS — private per-thread state
            # Like local variables in a CUDA kernel that map to registers.
            # ----------------------------------------------------------------

            # the actual token indices for this tile (loaded from topk_idxs)
            # shape [block] — entries are -1 if this tile goes past topk boundary
            idxs = T.alloc_fragment(block, INT32)

            # raw attention scores: q · kv^T
            # shape [h, block] — h heads each dotted against block KV rows
            # initialized to 0 for valid positions, -inf for padding positions
            acc_s = T.alloc_fragment((h, block), FP32)

            # running output accumulator: weighted sum of values so far
            # shape [h, d] — the final result before normalization
            # equivalent to the 'O' accumulator in FlashAttention
            acc_o = T.alloc_fragment((h, d), FP32)

            # running max score per head — used for numerically stable softmax
            # shape [h] — updated every tile iteration
            # initialized to -inf so the first tile's max always wins
            scores_max = T.alloc_fragment(h, FP32)

            # scores_max from the previous iteration
            # shape [h] — needed to compute the rescale correction factor
            scores_max_prev = T.alloc_fragment(h, FP32)

            # rescale factor: exp(old_max - new_max) per head
            # shape [h] — when max increases, old contributions need to be scaled down
            # this is the core of the online softmax numerical stability trick
            scores_scale = T.alloc_fragment(h, FP32)

            # sum of softmax numerators for the current tile only
            # shape [h] — scratch variable, not accumulated across tiles directly
            scores_sum = T.alloc_fragment(h, FP32)

            # running total softmax denominator across all tiles
            # shape [h] — this is the 'L' (logsumexp denominator) in FlashAttention
            # we divide acc_o by this at the end to normalize
            sum_exp = T.alloc_fragment(h, FP32)

            # ----------------------------------------------------------------
            # INITIALIZATION
            # ----------------------------------------------------------------

            # acc_o = 0.0  (memset to zero — no output accumulated yet)
            T.clear(acc_o)
            # sum_exp = 0.0  (denominator starts at zero)
            T.clear(sum_exp)
            # scores_max = -inf  (so first real score always beats it)
            T.fill(scores_max, -T.infinity(FP32))

            # Load this CTA's query tile from global memory into shared memory.
            # q[by, bx, :, :] means: batch=by, query_pos=bx, all heads, all head dims
            # This is a [h, d] load — done once, reused every loop iteration.
            # In CUDA: cooperative memcpy from global to __shared__
            T.copy(q[by, bx, :, :], q_shared)

            # ----------------------------------------------------------------
            # MAIN LOOP over topk KV tiles
            # Each iteration processes `block` KV positions.
            # T.Pipelined = software pipeline with double-buffering:
            #   while iteration t is computing, iteration t+1 is prefetching KV from global mem
            # In CUDA terms: this is like using cp.async with a barrier to overlap IO and compute
            # ----------------------------------------------------------------
            for t in T.Pipelined(num_blocks, num_stages=num_stages):

                # --- Step 1: load the token indices for this tile ---
                # topk_idxs[by, bx, t*block .. (t+1)*block] gives the actual KV token indices
                # If t*block+i >= topk (past the end), set index to -1 (padding sentinel)
                # T.Parallel(block) = execute this for all i in [0, block) simultaneously
                # In CUDA: each thread handles one i
                for i in T.Parallel(block):
                    idxs[i] = T.if_then_else(t * block + i < topk, topk_idxs[by, bx, t * block + i], -1)

                # --- Step 2: gather KV rows from global memory ---
                # For each of the `block` indices, load that token's KV vector (size d).
                # kv[by, idxs[i], j] = batch by, token idxs[i], dimension j
                # If idxs[i] == -1 (padding), load 0 instead — won't contribute to output.
                # This is an indirect/gather load: addresses are not contiguous.
                # In CUDA: equivalent to scatter-gather with predicated ldg
                for i, j in T.Parallel(block, d):
                    kv_shared[i, j] = T.if_then_else(idxs[i] != -1, kv[by, idxs[i], j], 0)

                # --- Step 3: pre-initialize acc_s for masking ---
                # Set acc_s to 0 for valid positions, -inf for padding positions.
                # -inf ensures padding positions contribute 0 after exp() in softmax.
                # This is done BEFORE the GEMM because the GEMM accumulates INTO acc_s.
                for i, j in T.Parallel(h, block):
                    acc_s[i, j] = T.if_then_else(idxs[j] != -1, 0, -T.infinity(FP32))

                # --- Step 4: compute attention scores ---
                # acc_s += q_shared @ kv_shared^T
                # q_shared is [h, d], kv_shared is [block, d], so kv_shared^T is [d, block]
                # result shape: [h, d] @ [d, block] = [h, block]
                # each entry acc_s[i, j] = dot(q[head_i], kv[token_j])
                # GemmWarpPolicy.FullRow = all warps in the CTA cooperate on full output rows
                # NOTE: accumulates INTO acc_s (which was pre-initialized above)
                T.gemm(q_shared, kv_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                # --- Step 5: apply softmax temperature scale ---
                # multiply every score by 1/sqrt(d)
                # equivalent to: acc_s *= scale  (elementwise over [h, block])
                for i, j in T.Parallel(h, block):
                    acc_s[i, j] *= scale

                # --- Step 6: online softmax — update running max ---
                # Save old max before updating (needed to compute correction factor)
                T.copy(scores_max, scores_max_prev)
                # Update running max: scores_max[i] = max(scores_max[i], max over j of acc_s[i,j])
                # clear=False means take max against the EXISTING scores_max (running max across tiles)
                # In CUDA: warp reduction then compare with register holding previous max
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)

                # --- Step 7: compute rescale factor ---
                # When the max increases, all previously accumulated values are wrong by a factor of
                # exp(old_max - new_max). Multiply acc_o by this to correct it later.
                # scores_scale[i] = exp(scores_max_prev[i] - scores_max[i])
                # If max didn't change: scores_scale = exp(0) = 1.0  (no correction needed)
                # If max increased:     scores_scale < 1.0           (shrink old contributions)
                for i in T.Parallel(h):
                    scores_scale[i] = T.exp(scores_max_prev[i] - scores_max[i])

                # --- Step 8: compute softmax numerators ---
                # acc_s[i, j] = exp(acc_s[i, j] - scores_max[i])
                # Subtracting scores_max is the numerical stability trick (log-sum-exp trick)
                # Without it, exp() of large scores overflows to inf
                for i, j in T.Parallel(h, block):
                    acc_s[i, j] = T.exp(acc_s[i, j] - scores_max[i])

                # --- Step 9: sum softmax numerators for this tile ---
                # scores_sum[i] = sum over j of acc_s[i, j]
                # This is the partial denominator contribution from this tile
                T.reduce_sum(acc_s, scores_sum, dim=1)

                # --- Step 10: update running denominator ---
                # Rescale the old running sum to account for the new max, then add this tile's sum.
                # sum_exp[i] = sum_exp[i] * scores_scale[i] + scores_sum[i]
                # This is the FlashAttention online softmax denominator update.
                for i in T.Parallel(h):
                    sum_exp[i] = sum_exp[i] * scores_scale[i] + scores_sum[i]

                # --- Step 11: cast acc_s to BF16 for value GEMM ---
                # The second GEMM needs BF16 inputs (hardware requirement for tensor cores).
                # acc_s was computed in FP32 for precision; cast down to BF16 here.
                T.copy(acc_s, acc_s_cast)

                # --- Step 12: rescale output accumulator ---
                # Correct acc_o for the new max — same logic as sum_exp rescaling.
                # acc_o[i, j] *= scores_scale[i]  (per-head scale broadcast over d)
                for i, j in T.Parallel(h, d):
                    acc_o[i, j] *= scores_scale[i]

                # --- Step 13: accumulate weighted values ---
                # acc_o += acc_s_cast @ kv_shared
                # acc_s_cast is [h, block] (softmax weights), kv_shared is [block, d]
                # result: [h, block] @ [block, d] = [h, d]
                # This is the weighted sum of value vectors — the V part of attention.
                # NOTE: kv stores both keys and values in the same tensor (MLA-style).
                #       The same kv rows are used for both the score GEMM (as keys) and
                #       this GEMM (as values).
                T.gemm(acc_s_cast, kv_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            # ----------------------------------------------------------------
            # POST-LOOP: finalize output
            # ----------------------------------------------------------------

            # Add the attn_sink contribution to the denominator.
            # attn_sink[i] is a learnable per-head bias — treated as a virtual token
            # that always gets exp(attn_sink[i] - scores_max[i]) added to the denominator.
            # This prevents the softmax from becoming degenerate when sparse attention
            # has very few attended tokens (avoids sum_exp collapsing to near-zero).
            for i in T.Parallel(h):
                sum_exp[i] += T.exp(attn_sink[i] - scores_max[i])

            # Normalize: divide each output vector by its softmax denominator.
            # acc_o[i, j] /= sum_exp[i]  (per-head normalization broadcast over d)
            for i, j in T.Parallel(h, d):
                acc_o[i, j] /= sum_exp[i]

            # Write output from registers → shared memory → global memory.
            # Two-step copy is needed because you can't write directly from registers
            # to global memory efficiently — must stage through shared memory first.
            # In CUDA: store to __shared__, then cooperative store to global
            T.copy(acc_o, o_shared)
            T.copy(o_shared, o[by, bx, :, :])

    return sparse_attn_kernel_


def sparse_attn(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    b, s, h, d = q.size()
    # Pad heads to 16 for kernel efficiency (stripped after)
    if h < 16:
        q = torch.cat([q, q.new_zeros(b, s, 16 - h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(16 - h)])
    o = torch.empty_like(q)
    kernel = sparse_attn_kernel(q.size(2), d, softmax_scale)
    kernel(q, kv, o, attn_sink, topk_idxs)
    if h < 16:
        o = o.narrow(2, 0, h).contiguous()
    return o
