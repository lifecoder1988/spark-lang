cmake_minimum_required(VERSION 3.24)
option(SPARK_PURE_CPU_ONLY "Build pure-CPU Layer-1 targets and ASan/UBSan tests without CUDA Toolkit" OFF)

if(SPARK_PURE_CPU_ONLY)
    project(spark_infer LANGUAGES CXX)
else()
    project(spark_infer LANGUAGES CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT SPARK_PURE_CPU_ONLY)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # Default to NVIDIA Blackwell GB10 (DGX Spark = sm_121a) when not specified.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "121a-real")
    endif()

    find_package(CUDAToolkit REQUIRED)
endif()
find_package(Threads REQUIRED)
find_package(ZLIB)
if(ZLIB_FOUND)
    message(STATUS "spark-infer: zlib found -> PNG Vision image decoding ENABLED")
else()
    message(STATUS "spark-infer: zlib not found -> JPEG/BMP/PPM Vision image decoding only")
endif()

# Optional native libibverbs for ConnectX-7 RoCE v2 RDMA
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
find_library(IBVERBS_LIBRARY ibverbs)
if(IBVERBS_INCLUDE_DIR AND IBVERBS_LIBRARY)
    set(SPARK_HAS_IBVERBS ON)
    message(STATUS "spark-infer: libibverbs found -> RoCE v2 RDMA backend ENABLED")
else()
    set(SPARK_HAS_IBVERBS OFF)
    message(STATUS "spark-infer: libibverbs not found -> TCP fallback only")
endif()

set(SPARK_COMMON_CXX_FLAGS $<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -Wextra -Wno-unused-parameter)
option(SPARK_ENABLE_ASAN "Enable AddressSanitizer + UBSan for host C++ code" OFF)
option(SPARK_ENABLE_TSAN "Enable ThreadSanitizer for host C++ code" OFF)
option(SPARK_NATIVE_ARCH "Tune host code for native CPU ISA (-mcpu=native/-march=native)" ON)
option(SPARK_ENABLE_HOST_LTO "Enable Release LTO for host C++ code" ON)
if(SPARK_ENABLE_ASAN)
    list(APPEND SPARK_COMMON_CXX_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
elseif(SPARK_ENABLE_TSAN)
    list(APPEND SPARK_COMMON_CXX_FLAGS -fsanitize=thread -fno-omit-frame-pointer)
endif()
set(SPARK_NATIVE_HOST_FLAG "")
if(SPARK_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        set(SPARK_NATIVE_HOST_FLAG "-mcpu=native")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set(SPARK_NATIVE_HOST_FLAG "-march=native")
    endif()
    if(SPARK_NATIVE_HOST_FLAG)
        list(APPEND SPARK_COMMON_CXX_FLAGS ${SPARK_NATIVE_HOST_FLAG})
    endif()
endif()
set(SPARK_HOST_LTO_ACTIVE OFF)
if(SPARK_ENABLE_HOST_LTO AND NOT SPARK_ENABLE_ASAN AND NOT SPARK_ENABLE_TSAN)
    set(SPARK_HOST_LTO_ACTIVE ON)
    list(APPEND SPARK_COMMON_CXX_FLAGS $<$<CONFIG:Release>:-flto=auto> $<$<CONFIG:Release>:-ffat-lto-objects>)
endif()
set(SPARK_COMMON_CUDA_FLAGS
    -O3
    --expt-relaxed-constexpr
    --extra-device-vectorization
    -Xcompiler=-O3
    -Xcompiler=-fno-strict-aliasing
)
if(SPARK_NATIVE_HOST_FLAG)
    list(APPEND SPARK_COMMON_CUDA_FLAGS -Xcompiler=${SPARK_NATIVE_HOST_FLAG})
endif()

# Shared compile/link options (pure CPU, no CUDA headers or optional deps)
add_library(spark_build_opts INTERFACE)
target_include_directories(spark_build_opts INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(spark_build_opts INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:${SPARK_COMMON_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SPARK_COMMON_CUDA_FLAGS}>
)
target_link_libraries(spark_build_opts INTERFACE Threads::Threads)
if(SPARK_ENABLE_ASAN)
    target_link_options(spark_build_opts INTERFACE -fsanitize=address,undefined)
elseif(SPARK_ENABLE_TSAN)
    target_link_options(spark_build_opts INTERFACE -fsanitize=thread)
elseif(SPARK_HOST_LTO_ACTIVE)
    target_link_options(spark_build_opts INTERFACE $<$<AND:$<CONFIG:Release>,$<LINK_LANGUAGE:CXX>>:-flto=auto>)
endif()

# ============================================================================
# Layered Static Libraries (strictly acyclic DAG, linker-enforced)
#   Layer 1: spark_base (pure CPU, zero CUDA)
#   Layer 2: spark_storage, spark_kernels_elem, spark_comm, spark_kernels
#   Layer 3: spark_model
#   Layer 4: spark_server
# ============================================================================

# Layer 1: Pure CPU base (config, runtime_config, NVMe Engram, Radix Cache, Tokenizer, Tool/Schema)
add_library(spark_base STATIC
    src/config.cpp
    src/runtime_config.cpp
    src/engram/engram.cpp
    src/engram/engram_uring.cpp
    src/model/radix_cache.cpp
    src/model/suffix_cache.cpp
    src/server/tokenizer.cpp
    src/server/tokenizer_chat.cpp
    src/server/tool_parser.cpp
    src/server/constrained_decoder.cpp
    src/server/constrained_decoder_compile.cpp
    src/server/constrained_decoder_pda.cpp
)
target_link_libraries(spark_base PUBLIC spark_build_opts)

# Standalone EP=2 -> TP=2 zero-requantization .spkw repacker (pure CPU, shares spark/spkw_abi.hpp)
add_executable(spark-repack ${CMAKE_CURRENT_SOURCE_DIR}/../tools/quantizer/repack_ep_to_tp.cpp)
target_link_libraries(spark-repack PRIVATE spark_build_opts)

enable_testing()

# Gate 2 Pure-CPU Layer-1 + RFC 9112 HTTP Codec unit & ASan/UBSan test (runs on any host without GPU)
add_executable(test_pure_cpu_base
    tests/test_pure_cpu_base.cpp
    src/server/http_codec.cpp
)
target_include_directories(test_pure_cpu_base PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_pure_cpu_base PRIVATE spark_base)
add_test(NAME test_pure_cpu_base COMMAND test_pure_cpu_base)

if(NOT SPARK_PURE_CPU_ONLY)

# Layer 2a: Zero-copy .spkw / .spko weight store (CUDA unified memory mapping)
add_library(spark_storage STATIC
    src/spkw_format.cpp
    src/spkw_overlay.cpp
)
target_include_directories(spark_storage PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(spark_storage PUBLIC spark_base CUDA::cudart)

# Layer 2b: Lightweight elementwise CUDA kernels (shared by comm & full kernels; zero spkw/runtime_config deps)
add_library(spark_kernels_elem STATIC
    src/kernels/elem_kernels.cu
    src/kernels/elem_c2c_graph.cu
)
target_include_directories(spark_kernels_elem PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(spark_kernels_elem PUBLIC spark_build_opts CUDA::cudart)

# Layer 2c: Multi-rank collectives (RoCE v2 RDMA / TCP fallback)
add_library(spark_comm STATIC
    src/comm/comm_factory.cpp
    src/comm/tcp_comm.cpp
    src/comm/rdma_comm.cpp
    src/comm/rdma_control.cpp
    src/comm/rdma_collectives.cpp
    src/comm/rdma_c2c_proxy.cpp
    src/comm/rdma_k3_rsag.cpp
    src/comm/rdma_async_overlap.cpp
)
target_include_directories(spark_comm PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(spark_comm PUBLIC spark_base CUDA::cudart)
target_link_libraries(spark_comm PRIVATE spark_kernels_elem)
if(SPARK_HAS_IBVERBS)
    target_compile_definitions(spark_comm PRIVATE SPARK_HAS_IBVERBS=1)
    target_include_directories(spark_comm PRIVATE ${IBVERBS_INCLUDE_DIR})
    target_link_libraries(spark_comm PRIVATE ${IBVERBS_LIBRARY})
endif()

# Layer 2d: Full sm_121a CUDA kernel suite (Norm/RoPE, mHC, GEMV/TC-GEMM, MoE, CSA2, Vision)
add_library(spark_kernels STATIC
    src/kernels/norm_rope.cu
    src/kernels/norm_rope_fused.cu
    src/kernels/mhc_kernels.cu
    src/kernels/mhc_fused_kernels.cu
    src/kernels/quant_gemv.cu
    src/kernels/quant_gemv_exl3.cu
    src/kernels/tc_gemm.cu
    src/kernels/tc_gemm_tma.cu
    src/kernels/tc_shared_w13.cu
    src/kernels/tc_gemm_mxfp4.cu
    src/kernels/grouped_wo_a.cu
    src/kernels/moe_router.cu
    src/kernels/moe_decode_exl3.cu
    src/kernels/moe_decode_exl3_multi.cu
    src/kernels/moe_prefill_tc.cu
    src/kernels/moe_prefill_large_m.cu
    src/kernels/moe_prefill_ws.cu
    src/kernels/moe_prefill_mxf4_tc.cu
    src/kernels/moe_prefill_exl3_tc.cu
    src/kernels/moe_mxfp4.cu
    src/kernels/csa2_attn.cu
    src/kernels/csa2_prefill_tc.cu
    src/kernels/csa2_indexer.cu
    src/kernels/csa2_indexer_mxf4.cu
    src/kernels/csa2_tree.cu
    src/kernels/vision_kernels.cu
)
target_include_directories(spark_kernels PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(spark_kernels PUBLIC
    spark_base
    spark_storage
    spark_kernels_elem
    CUDA::cudart
)

# Layer 3: DeepSeek-V4.1-Flash-1214 model & Vision encoder runtime
add_library(spark_model STATIC
    src/model/vision_image_io.cpp
    src/model/vision_preprocess.cpp
    src/model/vision_encoder.cpp
    src/model/model_init.cpp
    src/model/model_decode_graph.cpp
    src/model/model_kv_snapshot.cpp
    src/model/model_forward.cpp
    src/model/model_layers.cpp
    src/model/model_attention.cpp
    src/model/model_attention_batch.cpp
    src/model/model_moe.cpp
    src/model/model_dspark.cpp
    src/model/model_dspark_batch.cpp
    src/model/model_generate.cpp
    src/model/model_tree_spec.cpp
    src/model/model_batch_forward.cpp
    src/model/model_batch.cpp
)
target_link_libraries(spark_model PUBLIC
    spark_base
    spark_storage
    spark_comm
    spark_kernels
)
if(ZLIB_FOUND)
    target_compile_definitions(spark_model PRIVATE SPARK_HAS_ZLIB=1)
    target_link_libraries(spark_model PRIVATE ZLIB::ZLIB)
endif()

# Layer 4: Multi-rank cluster control plane + HTTP/1.1 SSE OpenAI server
add_library(spark_server STATIC
    src/server/http_codec.cpp
    src/server/cluster_control.cpp
    src/server/http_server.cpp
    src/server/http_server_routes.cpp
)
target_link_libraries(spark_server PUBLIC
    spark_model
    spark_comm
    spark_base
)

# ============================================================================
# Executables & Shared Libraries (each links ONLY its minimal required layer)
# ============================================================================

add_executable(spark-infer src/main.cpp src/bench_runner.cpp)
target_link_libraries(spark-infer PRIVATE spark_server)

# Standalone CUDA 13 (sm_121a) EXL3/QTIP Viterbi Quantizer shared library (ctypes bridge for Python)
add_library(spark_quant SHARED src/quantizer/exl3_cuda_quant.cu)
target_include_directories(spark_quant PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(spark_quant PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${SPARK_COMMON_CUDA_FLAGS}>
)
target_link_libraries(spark_quant PUBLIC CUDA::cudart)

# Dual-Spark / Tri-Spark ConnectX-7 RoCE v2 RDMA microsecond latency & bandwidth benchmark
add_executable(spark-rdma-bench src/bench_rdma.cpp)
target_link_libraries(spark-rdma-bench PRIVATE spark_comm)

# Real-size DeepSeek-V4.1-Flash-1214 single-layer GB10 Decode + CUDA Graph microbenchmark
add_executable(spark-layer-bench src/bench_layer.cpp)
target_link_libraries(spark-layer-bench PRIVATE spark_kernels)

# ============================================================================
# GPU Unit & Parity Test Suite
# ============================================================================

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE spark_kernels)
add_test(NAME test_kernels COMMAND test_kernels)

add_executable(test_wave11_12_kernels tests/test_wave11_12_kernels.cu)
target_link_libraries(test_wave11_12_kernels PRIVATE spark_kernels)
add_test(NAME test_wave11_12_kernels COMMAND test_wave11_12_kernels)

add_executable(test_wave11_12_edge_cases tests/test_wave11_12_edge_cases.cu)
target_link_libraries(test_wave11_12_edge_cases PRIVATE spark_kernels)
add_test(NAME test_wave11_12_edge_cases COMMAND test_wave11_12_edge_cases)

add_executable(test_spkw_engram tests/test_spkw_engram.cpp)
target_link_libraries(test_spkw_engram PRIVATE spark_storage)
add_test(NAME test_spkw_engram COMMAND test_spkw_engram $<TARGET_FILE:spark-repack>)

add_executable(test_e2e_parity tests/test_e2e_parity.cpp)
target_link_libraries(test_e2e_parity PRIVATE spark_model)
add_test(NAME test_e2e_parity COMMAND test_e2e_parity)

add_executable(test_wave11_12_e2e tests/test_wave11_12_e2e.cpp)
target_link_libraries(test_wave11_12_e2e PRIVATE spark_model)
add_test(NAME test_wave11_12_e2e COMMAND test_wave11_12_e2e)

add_executable(test_cuda_viterbi tests/test_cuda_viterbi.cpp)
target_link_libraries(test_cuda_viterbi PRIVATE spark_quant)
add_test(NAME test_cuda_viterbi COMMAND test_cuda_viterbi)

add_executable(test_server_tokenizer tests/test_server_tokenizer.cpp)
target_link_libraries(test_server_tokenizer PRIVATE spark_server)
add_test(NAME test_server_tokenizer COMMAND test_server_tokenizer)

add_executable(test_tools_schema_vision tests/test_tools_schema_vision.cpp)
target_link_libraries(test_tools_schema_vision PRIVATE spark_server)
if(ZLIB_FOUND)
    target_compile_definitions(test_tools_schema_vision PRIVATE SPARK_HAS_ZLIB=1)
    target_link_libraries(test_tools_schema_vision PRIVATE ZLIB::ZLIB)
endif()
add_test(NAME test_tools_schema_vision COMMAND test_tools_schema_vision)

endif() # NOT SPARK_PURE_CPU_ONLY
