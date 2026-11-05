// #4119 adapted to wave32/dot4: power-of-two int8 screening, exact serial
// FP32 FMA refinement. Included inside qsa_select.cu's anonymous namespace.
#if defined(__HIPCC__)
struct alignas(16) TpVec {
    int q[32];
    float scale, norm, qnorm, err;
};

__global__ void tp_quant(const float* x, int64_t rows, TpVec* out) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v[4]; float am = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = x[r*128+4*lane+j]; am = fmaxf(am, fabsf(v[j])); }
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    int ex = 0; frexpf(am, &ex);
    // All products and integer->float conversions of the approximation are
    // exact in this exponent range. Outside it, infinite intervals refine all.
    const bool normal = isfinite(am) && (am == 0 || (ex >= -24 && ex <= 24));
    const float d = normal && am > 0 ? ldexpf(1.0f, ex-7) : 1.0f;
    unsigned pack = 0; double n2 = 0, qn2 = 0, er2 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = normal && isfinite(v[j]) ? max(-127, min(127, (int) rintf(v[j]/d))) : 0;
        pack |= ((unsigned) q & 255u) << (8*j);
        const double x = v[j], qx = (double) q*d, er = x-qx;
        n2 += x*x; qn2 += qx*qx; er2 += er*er;
        if (!isfinite(v[j])) er2 = INFINITY;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        n2 += __shfl_xor_sync(0xffffffffu, n2, o);
        qn2 += __shfl_xor_sync(0xffffffffu, qn2, o);
        er2 += __shfl_xor_sync(0xffffffffu, er2, o);
    }
    out[r].q[lane] = (int) pack;
    if (!lane) {
        out[r].scale = d;
        // Upward margins dominate FP64 norm/reduction/sqrt and float conversion.
        out[r].norm = (float) (sqrt(n2)*1.001 + 1e-30);
        out[r].qnorm = (float) (sqrt(qn2)*1.001 + 1e-30);
        out[r].err = normal ? (float) (sqrt(er2)*1.001 + 1e-30) : INFINITY;
    }
}

__global__ void tp_scores(const TpVec* keys, const TpVec* queries, const int32_t* steps,
                           int64_t stride, float* scores, float* eps) {
    const int64_t qi = blockIdx.y, b = (int64_t) blockIdx.x*256+threadIdx.x;
    const int nb = steps[qi*kStepCount+kStepNBid];
    if (b >= nb || b >= stride) return;
    const TpVec& k = keys[b]; float sc = 0; double er = 0;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const TpVec& q = queries[4*qi+h]; int dot = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) dot = STRATA_DP4A(q.q[j], k.q[j], dot);
        const float d = (q.scale*k.scale)*(float) dot;
        sc += d > 0 ? d : 0;
        // |q.k - q~.k~| <= ||q-q~||_2 ||k||_2 + ||k-k~||_2 ||q~||_2.
        // 2^-14 is > gamma_128 for the reference FMA chain plus both
        // four-head sums. ReLU is 1-Lipschitz. Tiny floor covers FTZ.
        er += (double) q.err*k.norm + (double) k.err*q.qnorm +
              0x1p-14*(double) q.norm*k.norm + 1e-25;
    }
    scores[qi*stride+b] = sc;
    eps[qi*stride+b] = isfinite(er) ? (float) (er*1.001+1e-25) : INFINITY;
}

__global__ void tp_cutoff(const float* scores, const float* eps, const int32_t* steps,
                          int64_t stride, float2* cuts) {
    __shared__ int hist[256]; __shared__ float mx[256];
    __shared__ int digit, above;
    const int t = threadIdx.x; const int64_t qi = blockIdx.x;
    const int* st = steps+qi*kStepCount;
    const int nb = st[kStepNBid], nkv = st[kStepNKv], width = st[kStepWidth];
    const float* sc = scores+qi*stride; const float* ep = eps+qi*stride;
    float em = 0;
    for (int b = t; b < nb; b += 256) em = fmaxf(em, ep[b]);
    mx[t] = em; __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (t < o) mx[t] = fmaxf(mx[t], mx[t+o]);
        __syncthreads();
    }
    if (nkv <= width) { if (!t) cuts[qi] = make_float2(INFINITY, 0); return; }
    if (!isfinite(mx[0])) { if (!t) cuts[qi] = make_float2(0, INFINITY); return; }
    unsigned prefix = 0; int gt = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0; __syncthreads();
        const unsigned mask = shift == 24 ? 0u : (0xffffffffu << (shift+8));
        for (int b = t; b <= nb; b += 256) {
            const int weight = b < nb ? 4 : nkv-4*nb;
            const unsigned key = order_key(sc[b]);
            if (weight && (key & mask) == (prefix & mask)) atomicAdd(hist+((key>>shift)&255), weight);
        }
        __syncthreads();
        if (!t) { int a = gt, d = 255; for (; d > 0 && a+hist[d] < width; --d) a += hist[d]; digit = d; above = a; }
        __syncthreads(); prefix |= (unsigned) digit << shift; gt = above; __syncthreads();
    }
    if (!t) {
        const unsigned bits = prefix & 0x80000000u ? prefix & 0x7fffffffu : ~prefix;
        cuts[qi] = make_float2(__uint_as_float(bits), mx[0]);
    }
}

__global__ void tp_refine(const float* pooled, const float* qidx, const int32_t* steps,
                          int64_t stride, float* scores, const float* eps, const float2* cuts) {
    const int64_t qi = blockIdx.y, b = (int64_t) blockIdx.x*256+threadIdx.x;
    if (b >= steps[qi*kStepCount+kStepNBid] || b >= stride) return;
    const float2 cut = cuts[qi];
    const float sc = scores[qi*stride+b], er = eps[qi*stride+b];
    if (isfinite(cut.y) && ((double) sc-er > (double) cut.x+cut.y ||
                            (double) sc+er < (double) cut.x-cut.y)) return;
    float score = 0;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d = 0;
        // Exactly block_scores_simt_kernel's order and expression, not a
        // shuffle reduction (which would change the baseline's near ties).
        for (int j = 0; j < 128; ++j) d = fmaf(qidx[qi*512+h*128+j], pooled[b*128+j], d);
        score += d > 0 ? d : 0;
    }
    scores[qi*stride+b] = score;
}
#endif
