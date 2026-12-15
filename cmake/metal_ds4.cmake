# Strata's DS4 driver uses the CUDA compatibility headers over the shared Metal kernels.
set(_ds4_driver ${_qw_host}/dsv41)
set(_ds4_cuda_sources
  ${_ds4_driver}/ds4_model.cu
  ${_ds4_driver}/ds4_kernels.cu
  ${_ds4_driver}/ds4_gguf.cu
  ${_ds4_driver}/ds4_iq.cu
  ${_ds4_driver}/ds4_tq.cu
  ${_ds4_driver}/ds4_vision.cu
  ${_ds4_driver}/vendor/exl3.cu
  ${_ds4_driver}/vendor/moe_win.cu
  ${_ds4_driver}/vendor/sampler.cu)
set_source_files_properties(${_ds4_cuda_sources} PROPERTIES LANGUAGE CXX)
set_source_files_properties(${_ds4_driver}/ds4_gg_cpu.cpp PROPERTIES COMPILE_DEFINITIONS STRATA_DSV41_TQ_CPU=1)

# DS4 uses private queue, barrier and residency behavior. Link these objects directly
# so their symbols and weakly referenced hooks resolve before the shared archives.
add_library(maya_ds4_rt_mm OBJECT ${_qw_metal}/src/mtl_rt.mm)
target_include_directories(maya_ds4_rt_mm PRIVATE
  ${_qw_metal}/src ${_maya_qwen_root}/ggml-common ${_maya_qwen_root}/include)
target_compile_options(maya_ds4_rt_mm PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(maya_ds4_rt_mm PRIVATE STRATA_DS4_RUNTIME=1
  STRATA_GGML_COMMON_DEFAULT="${_qw_ggml_common}"
  STRATA_METAL_KERNELS_DEFAULT="${_qw_metal}/kernels")

add_library(maya_ds4_rt_gpu OBJECT ${_qw_metal}/src/gpu/runtime.cpp)
target_include_directories(maya_ds4_rt_gpu BEFORE PRIVATE
  ${_qw_metal}/include/metal_compat ${_qw_metal}/include ${_maya_qwen_root}/include)
target_include_directories(maya_ds4_rt_gpu SYSTEM PRIVATE ${_maya_qwen_root}/metal-cpp)
target_compile_definitions(maya_ds4_rt_gpu PRIVATE STRATA_DS4_RUNTIME=1 STRATA_GPU_METAL=1)

add_executable(maya-metal-ds4
  ${_ds4_cuda_sources}
  ${_ds4_driver}/ds4_main.cpp
  ${_ds4_driver}/ds4_gg_cpu.cpp
  ${_ds4_driver}/ds4_gguf_cpu.cpp
  ${_ds4_driver}/ds4_iq_cpu.cpp
  ${_ds4_driver}/ds4_tq_cpu.cpp
  ${_ds4_driver}/ds4_packinfo.cpp
  ${_ds4_driver}/vendor/exl3_cpu.cpp
  ${_qw_metal}/src/engine/ds4_finish.cpp
  ${_qw_metal}/src/engine/exl3_legacy_stub.cpp
  $<TARGET_OBJECTS:maya_ds4_rt_mm>
  $<TARGET_OBJECTS:maya_ds4_rt_gpu>)
target_include_directories(maya-metal-ds4 BEFORE PRIVATE ${_qw_metal}/include/metal_compat)
target_compile_definitions(maya-metal-ds4 PRIVATE STRATA_METAL=1)
# The root CMake option is for the CUDA implementation of the peer all-reduce.
target_compile_options(maya-metal-ds4 PRIVATE
  -UDS4_CUDA_PEER_AR -Wno-unused-parameter -Wno-deprecated-declarations)
target_link_libraries(maya-metal-ds4 PRIVATE qwen_kernels qwen_host)

execute_process(
  COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=9 HEAD
  OUTPUT_VARIABLE _ds4_build_id OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT _ds4_build_id)
  set(_ds4_build_id unknown)
endif()
set_source_files_properties(${_ds4_driver}/ds4_main.cpp PROPERTIES COMPILE_DEFINITIONS
  "DS4_BUILD_ID=\"${_ds4_build_id}\";DS4_VERSION=\"${_maya_version}\"")
