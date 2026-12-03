# cmake/backends/hip.cmake - the AMD (HIP) parts of the root project: the gfx906 compat toolchain and sources, Strata's prompt kernels on HIP.
#
# Every block below is a macro: it runs in the scope of the caller (CMakeLists.txt calls it where the block used to be), so variables, targets and
# their order are those of the single-file CMakeLists.txt it was cut from (cleanup 5.4; the build graph is identical).

# HIP for gfx906 through the CUDA compat layer: the toolchain and the CUDA:: stand-in targets
macro(strata_hip_gfx906_toolchain)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures" FORCE)
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  target_compile_definitions(CUDA::cudart INTERFACE STRATA_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1)
  target_include_directories(CUDA::cudart BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
  add_compile_definitions(STRATA_HIP_GFX906=1)
  message(STATUS "Strata: HIP (gfx906 compat) enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endmacro()


# HIP: Strata's own prompt kernels (strata_pf_own, with mmq_absent.cpp for the MMQ half of moe_mmq.hpp; llama.cpp's MMQ left the tree in 0.2.16).  No ggml: the type ids are Strata's table
# (strata/quant/types.hpp), the block layouts the quant header in third_party/ggml
macro(strata_hip_pf_own)
    set(_strata_gg "${_strata_ggml_root}/ggml")   # (the tests' include path)
    set(_strata_pf_own_sources
      src/prefill/moe_fused.cu
      src/prefill/moe_fused_iq.cu
      src/prefill/moe_fused_iq_q36.cu
      src/prefill/moe_f16_kq.cu
      src/prefill/moe_p1a.cu
      src/prefill/moe_helpers.cu)
    set_source_files_properties(${_strata_pf_own_sources} PROPERTIES LANGUAGE HIP INCLUDE_DIRECTORIES "${STRATA_HIP_COMPAT_INCLUDE_DIR}")
    if(STRATA_PREFILL_MMQ)
      set(_strata_mmq_absent_src)
    else()
      set(_strata_mmq_absent_src src/prefill/mmq_absent.cpp)
    endif()
    add_library(strata_pf_own STATIC ${_strata_pf_own_sources} ${_strata_mmq_absent_src} src/prefill/moe_fp4_tc_absent.cpp src/prefill/dense_fp4_tc_absent.cpp src/prefill/moe_fp8_mxf_tc_absent.cpp)
    target_include_directories(strata_pf_own PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml" PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(strata_pf_own PRIVATE GGML_USE_HIP=1)
    target_link_libraries(strata_pf_own PUBLIC strata_quant hip::host roc::hipblas)
    target_link_libraries(strata_prefill PUBLIC strata_pf_own)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_FUSED=1)
    set(_strata_pf_tests_lib strata_pf_own)
    if(STRATA_PREFILL_MMQ)
      strata_hip_mmq_fork()
      target_link_libraries(strata_pf_own PUBLIC strata_mmq)
    else()
      message(STATUS "Strata: no llama.cpp MMQ prompt kernels (HIP): Strata's own prompt kernels and the FP16 path")
    endif()
endmacro()

# the prompt kernels' tests on HIP: the fused experts' (linked to ${_strata_pf_tests_lib})
macro(strata_hip_prompt_tests)
    # P4-SPLIT: the engine and Strata's prompt library hold none of llama.cpp's MMQ (names in the bytes, nm; tools/check_no_mmq.py)
    # No tool is named here: an nm found on PATH is used, and when it does not run the line says NOT RUN without failing (no exit 3)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND AND NOT STRATA_PREFILL_MMQ)
      add_test(NAME no_mmq_symbols COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_no_mmq.py $<TARGET_FILE:strata> $<TARGET_FILE:strata_pf_own>)
      set_tests_properties(no_mmq_symbols PROPERTIES TIMEOUT 900)
      # the same binaries hold no ggml / llama.cpp runtime or API names (tools/check_no_ggml.py)
      add_test(NAME no_ggml_symbols COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_no_ggml.py $<TARGET_FILE:strata> $<TARGET_FILE:strata_pf_own>)
      set_tests_properties(no_ggml_symbols PROPERTIES TIMEOUT 900)
    endif()
    # Aurora: the gfx11 fused experts against the FP64 reference and MMQ (tests/cuda's test; exit 77 off gfx11)
    add_executable(hip_prefill_fused_moe tests/cuda/prefill_fused_moe_test.cpp)
    target_include_directories(hip_prefill_fused_moe PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_fused_moe PRIVATE ${_strata_pf_tests_lib} ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_fused_moe COMMAND hip_prefill_fused_moe)
    set_tests_properties(hip_prefill_fused_moe PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _strata_hip_tests hip_prefill_fused_moe)
    add_executable(hip_prefill_fused_iq tests/cuda/prefill_fused_iq_test.cpp)
    target_include_directories(hip_prefill_fused_iq PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_fused_iq PRIVATE ${_strata_pf_tests_lib} ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_fused_iq COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    # the same binary on F16 weights (gfx11: the covered formats take moe_f16_kq.cu / native_f16_kernel; elsewhere it is the default run again)
    add_test(NAME hip_prefill_fused_iq_f16 COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq_f16 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "STRATA_PF_F16=1;STRATA_PF_F16_KQ=1")
    list(APPEND _strata_hip_tests hip_prefill_fused_iq)
    # the same kernels at Qwen3.6's expert shape (n_embd 2048, n_ff 512: the copy moe_fused_iq_q36.cu compiles, gfx12): UD-Q4_K_XL's pairs (Q4_K / Q5_K and Q5_K gate/up
    # with Q5_K / Q6_K downs), UD-Q6_K_XL's Q6_K + Q8_0 and the Q8_0 file's Q8_0 / Q8_0 against the reference and the int8 model (77 off gfx12 and without a card)
    add_executable(hip_prefill_fused_q36 tests/cuda/prefill_fused_q36_test.cpp)
    target_include_directories(hip_prefill_fused_q36 PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_fused_q36 PRIVATE ${_strata_pf_tests_lib} ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_fused_q36 COMMAND hip_prefill_fused_q36)
    set_tests_properties(hip_prefill_fused_q36 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    list(APPEND _strata_hip_tests hip_prefill_fused_q36)
    # one prompt layer of experts timed on every path the engine can take (see tests/cuda/prefill_expert_paths_bench.cpp); any AMD card, a small smoke run here
    add_executable(hip_prefill_expert_paths_bench tests/cuda/prefill_expert_paths_bench.cpp)
    target_include_directories(hip_prefill_expert_paths_bench PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_expert_paths_bench PRIVATE strata_prefill ${_strata_pf_tests_lib} $<TARGET_NAME_IF_EXISTS:strata_quant> ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_expert_paths_bench COMMAND hip_prefill_expert_paths_bench --quick)
    set_tests_properties(hip_prefill_expert_paths_bench PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    list(APPEND _strata_hip_tests hip_prefill_expert_paths_bench)
    # the hyper-connection read's fused up projection + mix (gr_upmix, STRATA_HC_UPMIX) on gfx11: BF16 images against the default pair, and the FP16 prompt
    # path's FP16 images (STRATA_HIP_PROMPT_F16=1) against the FP64 reference; exit 77 off gfx11 / without a card
    set_source_files_properties(src/prefill/gr_upmix_parity.cu PROPERTIES LANGUAGE HIP INCLUDE_DIRECTORIES "${STRATA_HIP_COMPAT_INCLUDE_DIR}")
    add_executable(hip_gr_upmix_parity src/prefill/gr_upmix_parity.cu)
    target_link_libraries(hip_gr_upmix_parity PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_gr_upmix_parity COMMAND hip_gr_upmix_parity --max-t 8192)
    set_tests_properties(hip_gr_upmix_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _strata_hip_tests hip_gr_upmix_parity)
    # STRATA_PF_FUSED_Q8D=1 (gfx12, opt-in): the pinned UD-IQ4_XS's i-quant / Q8_0 pairs on the fused kernels without the K-quant switch (--no-kq);
    # off gfx12 the pairs are not covered without STRATA_PF_FUSED_KQ and the test skips (77, as without a card)
    add_test(NAME hip_prefill_fused_iq_q8d COMMAND hip_prefill_fused_iq "--only=S / Q8_0" --edge --no-timing --no-kq)
    set_tests_properties(hip_prefill_fused_iq_q8d PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "STRATA_PF_FUSED_Q8D=1")
    # STRATA_PF_FUSED_Q8GU=1 (gfx12, opt-in): the Q8_0 set's Q8_0 / Q8_0 pair (UD-Q6_K_XL's one Q8_0 layer), as CUDA's _q8gu; --no-kq: the K-quant switch stays unset
    add_test(NAME hip_prefill_fused_iq_q8gu COMMAND hip_prefill_fused_iq "--only=Q8_0 / Q8_0" --edge --no-timing --no-kq)
    set_tests_properties(hip_prefill_fused_iq_q8gu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "STRATA_PF_FUSED_Q8GU=1")
    # STRATA_PF_FUSED_Q6K=1 (gfx12, opt-in): UD-Q6_K_XL's Q6_K gate/up + Q8_0 down, as CUDA's _q6k; MMQ for Q6_K on HIP is the K-quant library (STRATA_MMQ_KQ=1)
    add_test(NAME hip_prefill_fused_iq_q6k COMMAND hip_prefill_fused_iq "--only=Q6_K + Q8_0" --edge --no-timing)
    set_tests_properties(hip_prefill_fused_iq_q6k PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "STRATA_PF_FUSED_Q6K=1;STRATA_MMQ_KQ=1")
    # STRATA_PF_FUSED_TQ=1 (gfx12, opt-in): the Gyro trellis pairs (TQK6 + TQK7, TQ2_T + TQ2_T), plain and Hadamard-folded (--folded), as CUDA's _tq / _tqh
    add_test(NAME hip_prefill_fused_iq_tq COMMAND hip_prefill_fused_iq "--only=+ T" --edge --no-timing)
    set_tests_properties(hip_prefill_fused_iq_tq PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900 ENVIRONMENT "STRATA_PF_FUSED_TQ=1")
    add_test(NAME hip_prefill_fused_iq_tqh COMMAND hip_prefill_fused_iq "--only=+ T" --folded --edge --no-timing)
    set_tests_properties(hip_prefill_fused_iq_tqh PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900 ENVIRONMENT "STRATA_PF_FUSED_TQ=1")
    # the fused prompt kernels' weight decode against the digests CUDA wrote (tests/cuda/prefill_decode_golden.cu): the same file on every vendor
    # (moe_fused_iq.cu's decode compiled as strata_pf_own compiles it: its include directories, definitions and options; exit 77 without a card)
    set_source_files_properties(tests/cuda/prefill_decode_golden.cu PROPERTIES LANGUAGE HIP INCLUDE_DIRECTORIES "${STRATA_HIP_COMPAT_INCLUDE_DIR}")
    add_executable(hip_prefill_decode_golden tests/cuda/prefill_decode_golden.cu)
    target_include_directories(hip_prefill_decode_golden PRIVATE $<TARGET_PROPERTY:strata_pf_own,INCLUDE_DIRECTORIES>)
    target_compile_definitions(hip_prefill_decode_golden PRIVATE $<TARGET_PROPERTY:strata_pf_own,COMPILE_DEFINITIONS>)
    target_compile_options(hip_prefill_decode_golden PRIVATE $<TARGET_PROPERTY:strata_pf_own,COMPILE_OPTIONS>)
    target_link_libraries(hip_prefill_decode_golden PRIVATE ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_decode_golden COMMAND hip_prefill_decode_golden ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/prefill_decode_golden.txt)
    set_tests_properties(hip_prefill_decode_golden PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    list(APPEND _strata_hip_tests hip_prefill_decode_golden)
    if(STRATA_PREFILL_MMQ)
      strata_hip_mmq_fork_tests()
    endif()
endmacro()

# FORK (gfx1030): llama.cpp's MMQ prompt kernels kept on HIP (upstream removed them in 0.2.16, own-stack step 10).  The fork's RDNA2
# prompt kernels (moe_mmq.cu: Q5_1 / IQ2_S / IQ3 / Q2_0 / IQ4_NL tiles, moe_q4.cu, the K-quant wide-LDS / J-tile / Q8_K patches in
# third_party/strata-ggml/ggml/src/ggml-cuda, see third_party/llama.cpp-patches) live here.  -DSTRATA_PREFILL_MMQ=ON builds them and
# replaces mmq_absent.cpp; OFF is upstream's own-stack build.
macro(strata_hip_mmq_fork)
    set(_strata_gg "${_strata_ggml_root}/ggml")
    set(_strata_mmq "${_strata_gg}/src/ggml-cuda")
    set(_strata_quantize_cu "${_strata_mmq}/quantize.cu")
    if(NOT EXISTS "${_strata_mmq}/common.cuh" OR NOT EXISTS "${_strata_mmq}/quantize.cu")
      message(FATAL_ERROR "STRATA_PREFILL_MMQ: the vendored ggml-cuda MMQ sources are missing: ${_strata_mmq}")
    endif()
    set(_strata_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_q4.cu
      src/prefill/ggml_cuda_host.cu
      "${_strata_quantize_cu}")
    # the base MMQ types (the fork's strata_ggml_mmq_types: the i-quant / Q2_0 / Q8_0 experts), Q5_0 for OrcaRouter Q4_K_S
    set(_strata_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
    if(STRATA_ORCA_Q4KS_MMQ)
      list(APPEND _strata_mmq_types q5_0)
    endif()
    if(STRATA_MMQ_KQUANTS)
      list(APPEND _strata_mmq_types q4_k q5_k q5_1 q6_k)
    endif()
    # Unsloth's UD-Q3_K_XL MoE files mix Q3_K downs and IQ1_S experts into a few layers
    list(APPEND _strata_mmq_types q3_k iq1_s)
    foreach(_t IN LISTS _strata_mmq_types)
      list(APPEND _strata_mmq_sources "${_strata_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    set_source_files_properties(${_strata_mmq_sources} PROPERTIES LANGUAGE HIP)
    set_source_files_properties(src/prefill/moe_q4.cu PROPERTIES INCLUDE_DIRECTORIES "${STRATA_HIP_COMPAT_INCLUDE_DIR}")
    if(STRATA_MMQ_KQUANTS AND STRATA_MMQ_WIDE_LDS)
      # The wide-LDS activation windows of the K-quant MMQ kernels (llama.cpp-rdna2's, third_party/llama.cpp-patches)
      # are compiled only into a template instance whose source file carries the macro of its type; ggml's own HIP
      # CMake sets them, Strata's build does not use that file.  Only the RDNA2 macros: mmq.cuh reads them in the
      # gfx103x device code alone, so another architecture of the same build keeps the stock loads.
      file(STRINGS "${_strata_mmq}/mmq.cuh" _strata_wide_lds REGEX "GGML_HIP_RDNA2_Q4_K_MMQ_WIDE_LDS")
      if(_strata_wide_lds)
        foreach(_t q4_k q5_k q6_k)
          string(TOUPPER "${_t}" _tu)
          set_source_files_properties("${_strata_mmq}/template-instances/mmq-instance-${_t}.cu"
                                      PROPERTIES COMPILE_DEFINITIONS "GGML_HIP_RDNA2_${_tu}_MMQ_WIDE_LDS=1")
        endforeach()
        message(STATUS "Strata: K-quant MMQ wide-LDS activation windows on for gfx103x (STRATA_MMQ_WIDE_LDS)")
      else()
        message(STATUS "Strata: K-quant MMQ wide-LDS activation windows off: ${_strata_mmq}/mmq.cuh has no such path")
      endif()
    endif()
    add_library(strata_mmq STATIC ${_strata_mmq_sources})
    target_include_directories(strata_mmq
      PRIVATE "${_strata_gg}/include" "${_strata_gg}/src" "${_strata_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(_strata_mmq_tq_overlay)
      target_include_directories(strata_mmq BEFORE PRIVATE ${_strata_tq_overlay_dir} ${_strata_tq_overlay_dir}/include)
    endif()
    target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP=1 STRATA_MMQ_Q3K_IQ1S=1)
    if(STRATA_MMQ_VEC_COPY)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_VEC_COPY=1)
    endif()
    if(NOT STRATA_MMQ_RDNA2_TILES)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_RDNA2_TILES_OFF=1)
    endif()
    if(NOT STRATA_MMQ_RDNA2_DOT_Z)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_RDNA2_DOT_Z_OFF=1)
    endif()
    file(STRINGS "${_strata_mmq}/mmq.cuh" _strata_q8k_path REGEX "mmq_use_q8_K_activations")
    file(STRINGS "${_strata_mmq}/quantize.cu" _strata_iq_q8k_bridge REGEX "strata_quantize_mmq_iq_q8k_cuda")
    if(STRATA_MMQ_RDNA2_Q8K AND STRATA_MMQ_KQUANTS AND _strata_q8k_path AND _strata_iq_q8k_bridge)
      target_compile_definitions(strata_mmq PRIVATE GGML_CUDA_MMQ_Q8K=1 STRATA_MMQ_Q8K_BUILT=1)
      message(STATUS "Strata: owner RDNA2 Q8_K MMQ experiment built; runtime STRATA_MMQ_Q8K=1 (not bit-exact)")
    endif()
    if(STRATA_MMQ_KQUANTS)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_KQUANTS=1)
    endif()
    if(STRATA_ORCA_Q4KS_MMQ)
      target_compile_definitions(strata_mmq PRIVATE STRATA_ORCA_Q4KS_MMQ=1)
    endif()
    if(_strata_mmq_tq)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TQ=1)
    endif()
    if(_strata_mmq_tqp)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TQP=1)
    endif()
    target_link_libraries(strata_mmq PUBLIC ggml-base strata_pf_own hip::host roc::hipblas)   # (moe_helpers.cu: the gathers, swiglu, sizes)
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1 STRATA_PREFILL_FUSED=1)
    message(STATUS "Strata (fork): llama.cpp MMQ prompt kernels + the RDNA2 prompt kernels built (STRATA_PREFILL_MMQ)")
endmacro()

# FORK: the MMQ prompt tests (with strata_hip_mmq_fork)
macro(strata_hip_mmq_fork_tests)
    # the RDNA2 Q4_0 / Q4_1 prompt-expert kernel (moe_q4.cu) against an FP64 reference of the same arithmetic, and
    # its timing on the two real shapes (exit 77 off gfx103x)
    add_executable(hip_prefill_q4_parity tests/hip/prefill_q4_parity.cpp)
    target_include_directories(hip_prefill_q4_parity PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_q4_parity PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_q4_parity COMMAND hip_prefill_q4_parity)
    set_tests_properties(hip_prefill_q4_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _strata_hip_tests hip_prefill_q4_parity)
    # the experts' two products for every weight type of the gfx103x packs: an FP64 check, an output hash and a
    # timing in G MAC/s (a tool for an A/B of an expert kernel; not a ctest)
    add_executable(hip_prefill_expert_bench tests/hip/prefill_expert_bench.cpp)
    target_include_directories(hip_prefill_expert_bench PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_expert_bench PRIVATE strata_mmq ggml-base strata_hip_runtime)
    # Fresh MMQ outputs, then an all-output comparison on the same q8_1 inputs.
    # Fixtures order the processes: each environment switch is cached.
    foreach(_iq_type IN ITEMS 22 18 21)
        add_test(NAME hip_prefill_iq${_iq_type}_reference COMMAND ${CMAKE_COMMAND} -E env
            STRATA_PF_IQ2S=0 STRATA_PF_IQ3=0 STRATA_PF_DIRECT=1 $<TARGET_FILE:hip_prefill_expert_bench>
            --type ${_iq_type} --rows 40 --write-reference ${CMAKE_CURRENT_BINARY_DIR}/iq${_iq_type}-reference)
        add_test(NAME hip_prefill_iq${_iq_type}_parity COMMAND ${CMAKE_COMMAND} -E env
            STRATA_PF_IQ2S=1 STRATA_PF_IQ3=1 STRATA_PF_DIRECT=1 $<TARGET_FILE:hip_prefill_expert_bench>
            --type ${_iq_type} --rows 40 --check-reference ${CMAKE_CURRENT_BINARY_DIR}/iq${_iq_type}-reference)
        set_tests_properties(hip_prefill_iq${_iq_type}_reference PROPERTIES
            FIXTURES_SETUP iq${_iq_type}_reference TIMEOUT 300 SKIP_RETURN_CODE 77)
        set_tests_properties(hip_prefill_iq${_iq_type}_parity PROPERTIES
            FIXTURES_REQUIRED iq${_iq_type}_reference TIMEOUT 300 SKIP_RETURN_CODE 77)
        list(APPEND _strata_hip_tests hip_prefill_iq${_iq_type}_reference hip_prefill_iq${_iq_type}_parity)
    endforeach()

    if(STRATA_MMQ_KQUANTS)
      # llama.cpp's Q4_K / Q5_K / Q6_K MMQ kernels through mmq::quantize / mmq::Context::run (the experts' gate+up
      # shape, a dense projection, uneven experts) against an FP64 reference of the same arithmetic; prints a hash
      # of every output, so two builds compare bit for bit, and times each product
      add_executable(hip_prefill_kquant_parity tests/hip/prefill_kquant_parity.cpp)
      target_include_directories(hip_prefill_kquant_parity PRIVATE "${_strata_gg}/include")
      target_link_libraries(hip_prefill_kquant_parity PRIVATE strata_mmq ggml-base strata_hip_runtime)
      add_test(NAME hip_prefill_kquant_parity COMMAND hip_prefill_kquant_parity)
      set_tests_properties(hip_prefill_kquant_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      list(APPEND _strata_hip_tests hip_prefill_kquant_parity)
    endif()
    # PR #1368: the MoE input quantized per token and scattered (STRATA_QUANT_GATHER=0) against the per-row gather:
    # the same q8_1 bytes for every MMQ layout (tests/cuda's test; --bench: both at 2K, 8K and 32K tokens)
    add_executable(hip_prefill_mmq_scatter tests/cuda/prefill_mmq_scatter_test.cpp)
    target_include_directories(hip_prefill_mmq_scatter PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_mmq_scatter PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_mmq_scatter COMMAND hip_prefill_mmq_scatter)
    set_tests_properties(hip_prefill_mmq_scatter PROPERTIES TIMEOUT 120)
    list(APPEND _strata_hip_tests hip_prefill_mmq_scatter)
    # PR #1525: swiglu + the down product's q8_1 rows in one kernel (STRATA_PREFILL_SWIGLU_QUANT=1) against the two,
    # byte for byte (tests/cuda's test)
    add_executable(hip_prefill_swiglu_quant tests/cuda/prefill_swiglu_quant_test.cpp)
    target_include_directories(hip_prefill_swiglu_quant PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_swiglu_quant PRIVATE strata_mmq ggml-base strata_hip_runtime)
    add_test(NAME hip_prefill_swiglu_quant COMMAND hip_prefill_swiglu_quant)
    set_tests_properties(hip_prefill_swiglu_quant PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    list(APPEND _strata_hip_tests hip_prefill_swiglu_quant)
    # PR #1525: the MoE combine fused with the hyper-connection write (STRATA_PREFILL_COMBINE_WRITE=1) against the two
    # kernels, bit for bit (tests/cuda's test)
    add_executable(hip_prefill_combine_write tests/cuda/prefill_combine_write_test.cpp)
    target_link_libraries(hip_prefill_combine_write PRIVATE strata_prefill strata_hip_runtime)
    add_test(NAME hip_prefill_combine_write COMMAND hip_prefill_combine_write)
    set_tests_properties(hip_prefill_combine_write PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    list(APPEND _strata_hip_tests hip_prefill_combine_write)

    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE strata_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _strata_hip_tests hip_prefill_mmq_parity)
endmacro()

# HIP gfx906: every CUDA source of the tree compiled as HIP
macro(strata_hip_gfx906_sources)
if(STRATA_HIP_GFX906)
  file(GLOB_RECURSE _strata_cu CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/*.cu
       ${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/vision/*.cu)
  set_source_files_properties(${_strata_cu} PROPERTIES LANGUAGE HIP)
endif()

if(STRATA_HIP_GFX906)
  add_executable(gfx906_qsa_query_swizzle_probe bench/gfx906_qsa_query_swizzle_probe.cpp)
  target_link_libraries(gfx906_qsa_query_swizzle_probe PRIVATE strata_kernels ${_strata_gpu_runtime_target})
endif()
endmacro()
