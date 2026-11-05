// Adapted from ggml's MIT mmq-load-tiles.cuh. #21698's load/use staging,
// preserving the wave32 lane mapping: each lane reads words tx and 32+tx.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q8_0(
        const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, fallback)/warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int* x_qs = x_tile; float* x_df = (float*) (x_tile+2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I);
    int* x_qs = x_tile; float* x_df = (float*) (x_qs+txs.qs);
#endif
    constexpr int threads_per_row = 32, nrows = warp_size/threads_per_row;
    const int tx = threadIdx.x%threads_per_row;
    const int kbx = tx/QI8_0, kqs = tx%QI8_0;
    constexpr int nr = (I+nrows*nwarps-1)/(nrows*nwarps);
    int lo[nr], hi[nr];
#pragma unroll
    for (int r=0; r<nr; ++r) {
        int i=r*nrows*nwarps+threadIdx.y*nrows+threadIdx.x/threads_per_row;
        if (fallback) i=min(i,i_max);
        const block_q8_0* b=(const block_q8_0*)x+kbx0+i*stride+kbx;
        lo[r]=get_int_b2(b[0].qs,kqs); hi[r]=get_int_b2(b[MMQ_TILE_NE_K/QI8_0].qs,kqs);
    }
#pragma unroll
    for (int r=0; r<nr; ++r) {
        int i=r*nrows*nwarps+threadIdx.y*nrows+threadIdx.x/threads_per_row;
        if (fallback) i=min(i,i_max);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride+tx]=lo[r]; x_qs[i*sram_stride+MMQ_TILE_NE_K+tx]=hi[r];
#else
        x_qs[i*(2*MMQ_TILE_NE_K+1)+tx]=lo[r]; x_qs[i*(2*MMQ_TILE_NE_K+1)+MMQ_TILE_NE_K+tx]=hi[r];
#endif
    }
    constexpr int blocks=2*MMQ_TILE_NE_K/QI8_0, rows_per_warp=warp_size/blocks;
    const int kbxd=threadIdx.x%blocks;
#pragma unroll
    for (int i0=0; i0<I; i0+=nwarps*rows_per_warp) {
        int i=i0+threadIdx.y*rows_per_warp+threadIdx.x/blocks;
        if (fallback) i=min(i,i_max);
        const block_q8_0* b=(const block_q8_0*)x+kbx0+i*stride+kbxd;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride+kbxd]=b->d;
#else
        x_df[i*blocks+i/(QI8_0/2)+kbxd]=b->d;
#endif
    }
}
