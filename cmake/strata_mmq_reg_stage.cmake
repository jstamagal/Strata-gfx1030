# Build-tree-only loader overlay. Never edits the selected ggml checkout.
function(strata_mmq_reg_stage GGML_CUDA OUT)
  file(READ "${GGML_CUDA}/mmq-load-tiles.cuh" _load)
  set(_start "template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q8_0(")
  set(_next "template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q2_K(")
  string(FIND "${_load}" "${_start}" _a)
  string(FIND "${_load}" "${_next}" _b)
  if(_a LESS 0 OR _b LESS _a)
    message(FATAL_ERROR "prport3: pinned Q8 loader anchors changed; refresh the register-stage overlay")
  endif()
  file(READ "${CMAKE_SOURCE_DIR}/src/prefill/mmq_q8_reg_load.cuh" _new)
  string(SUBSTRING "${_load}" 0 ${_a} _head)
  string(SUBSTRING "${_load}" ${_b} -1 _tail)
  file(MAKE_DIRECTORY "${OUT}")
  file(WRITE "${OUT}/mmq-load-tiles.cuh" "${_head}${_new}\n${_tail}")
  configure_file("${GGML_CUDA}/mmq.cuh" "${OUT}/mmq.cuh" COPYONLY)
  # mmq-vec-dot includes mmq.cuh itself: keep that include in this overlay.
  configure_file("${GGML_CUDA}/mmq-vec-dot.cuh" "${OUT}/mmq-vec-dot.cuh" COPYONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${GGML_CUDA}/mmq.cuh" "${GGML_CUDA}/mmq-load-tiles.cuh"
    "${CMAKE_SOURCE_DIR}/src/prefill/mmq_q8_reg_load.cuh")
endfunction()
