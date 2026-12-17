cmake_minimum_required(VERSION 3.28)
project(spark_infer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default to NVIDIA Blackwell GB10 (DGX Spark = sm_121a) when not specified.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "121a-real")
endif()

find_package(CUDAToolkit REQUIRED)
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

set(SPARK_COMMON_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter)
option(SPARK_ENABLE_ASAN "Enable AddressSanitizer + UBSan for host C++ code" OFF)
option(SPARK_ENABLE_TSAN "Enable ThreadSanitizer for host C++ code" OFF)
if(SPARK_ENABLE_ASAN)
    list(APPEND SPARK_COMMON_CXX_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
elseif(SPARK_ENABLE_TSAN)
    list(APPEND SPARK_COMMON_CXX_FLAGS -fsanitize=thread -fno-omit-frame-pointer)
endif()
set(SPARK_COMMON_CUDA_FLAGS
    -O3
    --expt-relaxed-constexpr
    -Xcompiler=-O3
    -Xcompiler=-fno-strict-aliasing
)

add_library(spark_core STATIC
    src/config.cpp
    src/runtime_config.cpp
    src/spkw_format.cpp
    src/comm/comm_factory.cpp
    src/comm/tcp_comm.cpp
    src/comm/rdma_comm.cpp
    src/engram/engram.cpp
    src/kernels/norm_rope.cu
    src/kernels/mhc_kernels.cu
    src/kernels/quant_gemv.cu
    src/kernels/tc_gemm.cu
    src/kernels/grouped_wo_a.cu
    src/kernels/moe_router.cu
    src/kernels/moe_decode_exl3.cu
    src/kernels/moe_prefill_tc.cu
    src/kernels/moe_mxfp4.cu
    src/kernels/csa2_attn.cu
    src/kernels/vision_kernels.cu
    src/model/radix_cache.cpp
    src/model/vision_encoder.cpp
    src/model/model_init.cpp
    src/model/model_layers.cpp
    src/model/model_dspark.cpp
    src/model/model_generate.cpp
    src/model/model_batch.cpp
    src/server/tokenizer.cpp
    src/server/tool_parser.cpp
    src/server/constrained_decoder.cpp
    src/server/http_codec.cpp
    src/server/http_server.cpp
)

target_include_directories(spark_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(spark_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${SPARK_COMMON_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${SPARK_COMMON_CUDA_FLAGS}>
)

target_link_libraries(spark_core PUBLIC
    CUDA::cudart
    Threads::Threads
)

if(SPARK_HAS_IBVERBS)
    target_compile_definitions(spark_core PUBLIC SPARK_HAS_IBVERBS=1)
    target_include_directories(spark_core PUBLIC ${IBVERBS_INCLUDE_DIR})
    target_link_libraries(spark_core PUBLIC ${IBVERBS_LIBRARY})
endif()

if(ZLIB_FOUND)
    target_compile_definitions(spark_core PUBLIC SPARK_HAS_ZLIB=1)
    target_link_libraries(spark_core PUBLIC ZLIB::ZLIB)
endif()

if(SPARK_ENABLE_ASAN)
    target_link_options(spark_core PUBLIC -fsanitize=address,undefined)
elseif(SPARK_ENABLE_TSAN)
    target_link_options(spark_core PUBLIC -fsanitize=thread)
endif()

add_executable(spark-infer src/main.cpp src/bench_runner.cpp)
target_link_libraries(spark-infer PRIVATE spark_core)

# Standalone EP=2 -> TP=2 zero-requantization .spkw repacker (unified CMake build target)
add_executable(spark-repack ${CMAKE_CURRENT_SOURCE_DIR}/../tools/quantizer/repack_ep_to_tp.cpp)
target_compile_options(spark-repack PRIVATE ${SPARK_COMMON_CXX_FLAGS})
target_link_libraries(spark-repack PRIVATE Threads::Threads)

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
target_link_libraries(spark-rdma-bench PRIVATE spark_core)

# Real-size DeepSeek-V4.1-Flash-1214 single-layer GB10 Decode + CUDA Graph microbenchmark
add_executable(spark-layer-bench src/bench_layer.cpp)
target_link_libraries(spark-layer-bench PRIVATE spark_core)

enable_testing()

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE spark_core)
add_test(NAME test_kernels COMMAND test_kernels)

add_executable(test_spkw_engram tests/test_spkw_engram.cpp)
target_link_libraries(test_spkw_engram PRIVATE spark_core)
add_test(NAME test_spkw_engram COMMAND test_spkw_engram)

add_executable(test_e2e_parity tests/test_e2e_parity.cpp)
target_link_libraries(test_e2e_parity PRIVATE spark_core)
add_test(NAME test_e2e_parity COMMAND test_e2e_parity)

add_executable(test_cuda_viterbi tests/test_cuda_viterbi.cpp)
target_link_libraries(test_cuda_viterbi PRIVATE spark_quant)
add_test(NAME test_cuda_viterbi COMMAND test_cuda_viterbi)

add_executable(test_server_tokenizer tests/test_server_tokenizer.cpp)
target_link_libraries(test_server_tokenizer PRIVATE spark_core)
add_test(NAME test_server_tokenizer COMMAND test_server_tokenizer)

add_executable(test_tools_schema_vision tests/test_tools_schema_vision.cpp)
target_link_libraries(test_tools_schema_vision PRIVATE spark_core)
add_test(NAME test_tools_schema_vision COMMAND test_tools_schema_vision)
