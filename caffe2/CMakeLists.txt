# CMake build instrumentation wraps all custom commands with ctest
# --instrument. ATen codegen custom_command in this directory generates
# a long command that causes ctest to fail with "Argument list too long".
# Setting RULE_LAUNCH_CUSTOM to empty prevents custom commands in this
# directory from being wrapped.
if(USE_CMAKE_INSTRUMENTATION)
  set_property(DIRECTORY PROPERTY RULE_LAUNCH_CUSTOM "")
endif()

# ---[ Generate and install header and cpp files
include(../cmake/Codegen.cmake)

# Debug messages - if you want to get a list of source files and examine
# target information, enable the following by -DPRINT_CMAKE_DEBUG_INFO=ON.
set(PRINT_CMAKE_DEBUG_INFO FALSE CACHE BOOL "print cmake debug information")
if(PRINT_CMAKE_DEBUG_INFO)
  include(../cmake/DebugHelper.cmake)
endif()

# ATen parallelism: OpenMP for intra-op, native thread pool for inter-op.
if(NOT USE_OPENMP)
  message(FATAL_ERROR "ATen requires OpenMP for intra-op parallelism")
endif()
set(AT_PARALLEL_OPENMP 1)

# ---[ Declare source file lists

# ---[ ATen build
if(INTERN_BUILD_ATEN_OPS)
  set(__torch_CMAKE_POSITION_INDEPENDENT_CODE ${CMAKE_POSITION_INDEPENDENT_CODE})
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  add_subdirectory(../aten aten)
  set(CMAKE_POSITION_INDEPENDENT_CODE ${__torch_CMAKE_POSITION_INDEPENDENT_CODE})

  # Generate the headers wrapped by our operator
  file(GLOB_RECURSE torchgen_python CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/torchgen/*.py")


  # Add source, includes, and libs to lists
  list(APPEND Caffe2_CPU_SRCS ${ATen_CPU_SRCS})
  list(APPEND Caffe2_GPU_SRCS ${ATen_CUDA_CPP_SRCS})
  list(APPEND Caffe2_XPU_SRCS ${ATen_XPU_SRCS})
  list(APPEND Caffe2_XPU_INCLUDE ${ATen_XPU_INCLUDE})
  list(APPEND Caffe2_XPU_DEPENDENCY_LIBS ${ATen_XPU_DEPENDENCY_LIBS})
  list(APPEND Caffe2_GPU_SRCS_W_SORT_BY_KEY ${ATen_CUDA_SRCS_W_SORT_BY_KEY})
  list(APPEND Caffe2_GPU_CU_SRCS ${ATen_CUDA_CU_SRCS})
  list(APPEND Caffe2_GPU_CU_SRCS_W_SORT_BY_KEY ${ATen_CUDA_CU_SRCS_W_SORT_BY_KEY})
  list(APPEND Caffe2_HIP_SRCS ${ATen_HIP_SRCS})
  list(APPEND Caffe2_MPS_SRCS ${ATen_MPS_SRCS})
  list(APPEND Caffe2_XPU_SRCS ${ATen_XPU_SRCS})
  list(APPEND Caffe2_CPU_TEST_SRCS ${ATen_CPU_TEST_SRCS})
  list(APPEND Caffe2_MPS_TEST_SRCS ${ATen_MPS_TEST_SRCS})
  list(APPEND Caffe2_GPU_TEST_SRCS ${ATen_CUDA_TEST_SRCS})
  list(APPEND Caffe2_HIP_TEST_SRCS ${ATen_HIP_TEST_SRCS})
  list(APPEND Caffe2_XPU_TEST_SRCS ${ATen_XPU_TEST_SRCS})
  list(APPEND Caffe2_CPU_TEST_SRCS ${ATen_CORE_TEST_SRCS})
  list(APPEND Caffe2_CPU_INCLUDE ${ATen_CPU_INCLUDE})
  list(APPEND Caffe2_GPU_INCLUDE ${ATen_CUDA_INCLUDE})
  list(APPEND Caffe2_HIP_INCLUDE ${ATen_HIP_INCLUDE})
  list(APPEND Caffe2_XPU_INCLUDE ${ATen_XPU_INCLUDE})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${ATen_CPU_DEPENDENCY_LIBS})
  list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS ${ATen_CUDA_DEPENDENCY_LIBS})
  list(APPEND Caffe2_HIP_DEPENDENCY_LIBS ${ATen_HIP_DEPENDENCY_LIBS})
  list(APPEND Caffe2_DEPENDENCY_INCLUDE ${ATen_THIRD_PARTY_INCLUDE})
  set(Caffe2_CUDA_DEPENDENCY_LIBS ${Caffe2_CUDA_DEPENDENCY_LIBS} PARENT_SCOPE)
endif()

# ---[ Caffe2 build
# Note: the folders that are being commented out have not been properly
# addressed yet.

add_subdirectory(serialize)

# Advanced: if we have allow list specified, we will do intersections for all
# main lib srcs.
if(CAFFE2_ALLOWLISTED_FILES)
  caffe2_do_allowlist(Caffe2_CPU_SRCS CAFFE2_ALLOWLISTED_FILES)
  caffe2_do_allowlist(Caffe2_GPU_SRCS CAFFE2_ALLOWLISTED_FILES)
  caffe2_do_allowlist(Caffe2_XPU_SRCS CAFFE2_ALLOWLISTED_FILES)
  caffe2_do_allowlist(Caffe2_GPU_SRCS_W_SORT_BY_KEY CAFFE2_ALLOWLISTED_FILES)
  caffe2_do_allowlist(Caffe2_GPU_CU_SRCS CAFFE2_ALLOWLISTED_FILES)
  caffe2_do_allowlist(Caffe2_GPU_CU_SRCS_W_SORT_BY_KEY CAFFE2_ALLOWLISTED_FILES)
  caffe2_do_allowlist(Caffe2_HIP_SRCS CAFFE2_ALLOWLISTED_FILES)
endif()

if(PRINT_CMAKE_DEBUG_INFO)
  message(STATUS "CPU sources: ")
  foreach(tmp ${Caffe2_CPU_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "GPU sources: (for torch_cuda_cpp)")
  foreach(tmp ${Caffe2_GPU_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "GPU sources: (for torch_cuda_cu)")
  foreach(tmp ${Caffe2_GPU_CU_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "torch_cuda_cu GPU sources (w/ sort by key): ")
  foreach(tmp ${Caffe2_GPU_CU_SRCS_W_SORT_BY_KEY})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "torch_cuda_cpp GPU sources (w/ sort by key): ")
  foreach(tmp ${Caffe2_GPU_SRCS_W_SORT_BY_KEY})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "CPU include: ")
  foreach(tmp ${Caffe2_CPU_INCLUDE})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "GPU include: ")
  foreach(tmp ${Caffe2_GPU_INCLUDE})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "CPU test sources: ")
  foreach(tmp ${Caffe2_CPU_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "GPU test sources: ")
  foreach(tmp ${Caffe2_GPU_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "HIP sources: ")
  foreach(tmp ${Caffe2_HIP_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "MPS sources: ")
  foreach(tmp ${Caffe2_MPS_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "XPU sources: ")
  foreach(tmp ${Caffe2_XPU_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "HIP test sources: ")
  foreach(tmp ${Caffe2_HIP_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "ATen CPU test sources: ")
  foreach(tmp ${ATen_CPU_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "ATen MPS test sources: ")
  foreach(tmp ${ATen_MPS_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "ATen CUDA test sources: ")
  foreach(tmp ${ATen_CUDA_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "ATen HIP test sources: ")
  foreach(tmp ${ATen_HIP_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

  message(STATUS "ATen XPU test sources: ")
  foreach(tmp ${ATen_XPU_TEST_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()

endif()

# ==========================================================
# formerly-libtorch
# ==========================================================

set(TORCH_SRC_DIR "${PROJECT_SOURCE_DIR}/torch")
set(TORCH_ROOT "${PROJECT_SOURCE_DIR}")
set(TORCH_GENERATED_SRC_DIR "${TORCH_SRC_DIR}")
set(TORCH_GEN_DIR "${TORCH_ROOT}")
set(TORCH_AUTOGRAD_DIR "${TORCH_ROOT}/tools/autograd")
if(USE_ROCM)
  set(TORCH_GENERATED_SRC_DIR "${PYTORCH_HIPIFY_TORCH_DIR}")
  set(TORCH_GEN_DIR "${PYTORCH_HIPIFY_DIR}")
  set(TORCH_AUTOGRAD_DIR "${PYTORCH_HIPIFY_DIR}/tools/autograd")
endif()

if(NOT TORCH_INSTALL_BIN_DIR)
  set(TORCH_INSTALL_BIN_DIR bin)
endif()

if(NOT TORCH_INSTALL_INCLUDE_DIR)
  set(TORCH_INSTALL_INCLUDE_DIR include)
endif()

if(NOT TORCH_INSTALL_LIB_DIR)
  set(TORCH_INSTALL_LIB_DIR lib)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

# Generate files
set(TOOLS_PATH "${TORCH_ROOT}/tools")

configure_file("${TORCH_SRC_DIR}/_utils_internal.py"
  "${TOOLS_PATH}/shared/_utils_internal.py"
  COPYONLY)

# Generate header with version info
configure_file("${TORCH_SRC_DIR}/headeronly/version.h.in"
  "${TORCH_GENERATED_SRC_DIR}/headeronly/version.h"
  @ONLY)

set(GENERATED_CXX_TORCH
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/Functions.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/ViewFuncs.cpp"
  )

append_filelist("libtorch_generated_sources('{}', only_type_vars=True)" GENERATED_CXX_TORCH)
if(USE_ROCM)
  pytorch_hipify_generated_source_list(
    GENERATED_CXX_TORCH ${GENERATED_CXX_TORCH})
endif()
list(APPEND GENERATED_CXX_TORCH
  "${TORCH_GENERATED_SRC_DIR}/csrc/inductor/aoti_torch/generated/c_shim_cpu.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/inductor/aoti_torch/generated/c_shim_aten.cpp"
)
if(USE_MPS)
  list(APPEND GENERATED_CXX_TORCH
    "${TORCH_GENERATED_SRC_DIR}/csrc/inductor/aoti_torch/generated/c_shim_mps.cpp"
  )
endif()

set(GENERATED_H_TORCH
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/Functions.h"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/variable_factories.h"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/ViewFuncs.h"
  )

list(APPEND GENERATED_H_TORCH
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/VariableType.h"
)

set(GENERATED_CXX_PYTHON
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_functions_0.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_functions_1.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_functions_2.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_functions_3.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_functions_4.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_variable_methods.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_torch_functions_0.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_torch_functions_1.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_torch_functions_2.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_nn_functions.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_fft_functions.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_linalg_functions.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_nested_functions.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_sparse_functions.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_special_functions.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_return_types.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_enum_tag.cpp"
  "${TORCH_GENERATED_SRC_DIR}/csrc/functionalization/generated/ViewMetaClassesPythonBinding.cpp"
  )

set(GENERATED_H_PYTHON
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_functions.h"
  "${TORCH_GENERATED_SRC_DIR}/csrc/autograd/generated/python_return_types.h"
  )

set(GENERATED_TESTING_PYTHON
  "${TORCH_GENERATED_SRC_DIR}/testing/_internal/generated/annotated_fn_args.py"
  )

set(GENERATED_CXX_TORCH_CUDA
  "${TORCH_GENERATED_SRC_DIR}/csrc/inductor/aoti_torch/generated/c_shim_cuda.cpp"
  )

set(GENERATED_CXX_TORCH_XPU
  "${TORCH_SRC_DIR}/csrc/inductor/aoti_torch/generated/c_shim_xpu.cpp"
  )

set(TORCH_GENERATED_CODE
  ${GENERATED_CXX_TORCH}
  ${GENERATED_H_TORCH}
  ${GENERATED_CXX_PYTHON}
  ${GENERATED_H_PYTHON}
  ${GENERATED_TESTING_PYTHON}
  )
if(USE_ROCM)
  list(REMOVE_ITEM TORCH_GENERATED_CODE
    "${TORCH_GENERATED_SRC_DIR}/csrc/inductor/aoti_torch/generated/c_shim_cpu.cpp"
    "${TORCH_GENERATED_SRC_DIR}/csrc/inductor/aoti_torch/generated/c_shim_aten.cpp")
else()
  list(APPEND TORCH_GENERATED_CODE ${GENERATED_CXX_TORCH_CUDA})
endif()

if(USE_XPU)
  list(APPEND TORCH_GENERATED_CODE ${GENERATED_CXX_TORCH_XPU})
endif()

file(GLOB_RECURSE autograd_python CONFIGURE_DEPENDS "${TOOLS_PATH}/autograd/*.py")
file(GLOB_RECURSE autograd_yaml CONFIGURE_DEPENDS "${TOOLS_PATH}/autograd/*.yaml")
file(GLOB_RECURSE autograd_templates CONFIGURE_DEPENDS "${TOOLS_PATH}/autograd/templates/*")
add_custom_command(
  OUTPUT
  ${TORCH_GENERATED_CODE}
  COMMAND
  Python::Interpreter tools/setup_helpers/generate_code.py
    --native-functions-path "aten/src/ATen/native/native_functions.yaml"
    --tags-path "aten/src/ATen/native/tags.yaml"
    --gen-dir "${TORCH_GEN_DIR}"
    --autograd-dir "${TORCH_AUTOGRAD_DIR}"
  DEPENDS
    "${TORCH_ROOT}/aten/src/ATen/native/native_functions.yaml"
    "${TORCH_ROOT}/aten/src/ATen/native/tags.yaml"
    "${TORCH_ROOT}/aten/src/ATen/templates/DispatchKeyNativeFunctions.h"
    "${TORCH_ROOT}/aten/src/ATen/templates/DispatchKeyNativeFunctions.cpp"
    "${TORCH_ROOT}/aten/src/ATen/templates/RegisterDispatchKey.cpp"
    "${TORCH_ROOT}/aten/src/ATen/templates/ViewMetaClasses.h"
    "${TORCH_ROOT}/aten/src/ATen/templates/ViewMetaClasses.cpp"
    "${TORCH_ROOT}/aten/src/ATen/templates/ViewMetaClassesPythonBinding.cpp"
    ${autograd_python}
    ${autograd_yaml}
    ${autograd_templates}
    ${torchgen_python}
  WORKING_DIRECTORY "${TORCH_ROOT}")


# Required workaround for libtorch_python.so build
# see https://samthursfield.wordpress.com/2015/11/21/cmake-dependencies-between-targets-and-files-and-custom-commands/#custom-commands-in-different-directories
add_custom_target(
  generate-torch-sources
  DEPENDS ${TORCH_GENERATED_CODE}
  )

# Generate torch/profiler/_cuspy/_cupti_stubs.py (the CUPTI CUpti_Activity*FieldIds and
# CUpti_ActivityAttribute enums) from the CUPTI ABI header shipped by nvidia-cuda-cupti.
# gen_cupti_stubs.py resolves the header itself (tools.setup_helpers.cupti.find_cupti_header,
# which applies the version floor) and writes the module only when a sufficiently-new header
# is present -- otherwise it skips and clears any stale output. It parses the header with the
# clang python bindings from the libclang wheel (a build dep; bundles libclang.so, loaded
# automatically). We run it at configure time and gate on whether the stub file was produced.
# CUPTI_STUBS_GENERATED records that success so the native .pftrace encoder's build deps
# (perfetto SDK + zlib, below) are only pulled in when Cuspy is actually usable --
# without the stubs it is unavailable at runtime, so the encoder would be dead weight.
set(CUPTI_STUBS_GENERATED FALSE)
if(USE_CUDA AND BUILD_PYTHON)
  set(CUPTI_STUBS_PY "${TORCH_SRC_DIR}/profiler/_cuspy/_cupti_stubs.py")
  # Re-run configure (which re-runs codegen below) when the codegen or the header resolver
  # changes. The resolved CUPTI header is added as a dependency too, once the script reports it.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${TORCH_ROOT}/tools/gen_cupti_stubs.py"
    "${TORCH_ROOT}/tools/setup_helpers/cupti.py")
  execute_process(
    COMMAND "${Python_EXECUTABLE}" tools/gen_cupti_stubs.py --output "${CUPTI_STUBS_PY}"
    WORKING_DIRECTORY "${TORCH_ROOT}"
    RESULT_VARIABLE CUPTI_STUBS_RC
    OUTPUT_VARIABLE CUPTI_STUBS_OUT
    ERROR_VARIABLE CUPTI_STUBS_ERR)
  if(NOT CUPTI_STUBS_RC EQUAL 0)
    # A real codegen failure (e.g. header present but libclang broken); Cuspy will
    # be unavailable, but it degrades gracefully at runtime so this is not fatal to the build.
    message(WARNING "CUPTI stub codegen failed; Cuspy will be unavailable:\n${CUPTI_STUBS_OUT}${CUPTI_STUBS_ERR}")
  elseif(EXISTS "${CUPTI_STUBS_PY}")
    message(STATUS "Generated CUPTI stub module: ${CUPTI_STUBS_PY}")
    set(CUPTI_STUBS_GENERATED TRUE)
    # The generated module is gitignored, so scikit-build-core's package walk
    # drops it from the wheel (gitignore semantics; torch/version.py has an
    # explicit install rule in torch/CMakeLists.txt for the same reason).
    # Without this the wheel ships torch/profiler/_cuspy/ WITHOUT the stubs
    # and importing Cuspy dies with ModuleNotFoundError; editable
    # installs mask it (redirect mode reads the source tree). DESTINATION is
    # relative to the install prefix, which the wheel maps to torch/.
    install(FILES "${CUPTI_STUBS_PY}" DESTINATION "profiler/_cuspy")
    # Regenerate when the resolved header (or its version header) changes: adding them to
    # CMAKE_CONFIGURE_DEPENDS makes a later build auto-reconfigure and re-run the codegen.
    string(REGEX MATCH "CUSPY_STUBS_HEADER=([^\r\n]+)" _ "${CUPTI_STUBS_OUT}")
    if(CMAKE_MATCH_1)
      get_filename_component(CUPTI_INCLUDE_DIR "${CMAKE_MATCH_1}" DIRECTORY)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_MATCH_1}" "${CUPTI_INCLUDE_DIR}/cupti_version.h")
    endif()
  else()
    message(STATUS "No sufficiently-new CUPTI header; skipping CUPTI stub codegen")
  endif()
endif()

set(TORCH_SRCS ${GENERATED_CXX_TORCH})
list(APPEND TORCH_SRCS ${GENERATED_H_TORCH})
list(APPEND LIBTORCH_CMAKE_SRCS "")

append_filelist("libtorch_cmake_sources" LIBTORCH_CMAKE_SRCS)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # TODO: Delete this when https://github.com/pytorch/pytorch/issues/35026 is fixed
  set(_record_function_ops
      "${TORCH_SRC_DIR}/csrc/autograd/record_function_ops.cpp")
  if(USE_ROCM)
    pytorch_hipify_source_list(_record_function_ops ${_record_function_ops})
  endif()
  set_source_files_properties(${_record_function_ops}
    PROPERTIES COMPILE_FLAGS -Wno-deprecated-declarations)
endif()
list(APPEND TORCH_SRCS ${LIBTORCH_CMAKE_SRCS})

if(PRINT_CMAKE_DEBUG_INFO)
  message(STATUS "Interpreter sources: ")
  foreach(tmp ${LIBTORCH_CMAKE_SRCS})
    message(STATUS "  " ${tmp})
  endforeach()
endif()

# Enable conditional FP16 arithmetic intrinsics
if(CPU_AARCH64 AND LINUX)
set_source_files_properties(${TORCH_ROOT}/aten/src/ATen/native/BlasKernel.cpp PROPERTIES COMPILE_OPTIONS -march=armv8.2-a+fp16)
endif()


# This one needs to be unconditionally added as Functions.cpp is also unconditionally added
list(APPEND TORCH_SRCS
  ${TORCH_SRC_DIR}/csrc/autograd/FunctionsManual.cpp
  ${TORCH_SRC_DIR}/csrc/utils/out_types.cpp
)

list(APPEND TORCH_SRCS
  ${TORCH_SRC_DIR}/csrc/autograd/VariableTypeManual.cpp
)

list(APPEND TORCH_SRCS
  ${TORCH_SRC_DIR}/csrc/utils/byte_order.cpp
)

if(USE_DISTRIBUTED)
  append_filelist("libtorch_distributed_sources" TORCH_SRCS)
endif()

if(USE_CUDA OR USE_ROCM)
  append_filelist("libtorch_cuda_core_sources" Caffe2_GPU_HIP_JIT_FUSERS_SRCS)
endif()


if(USE_CUDA)
  list(APPEND Caffe2_GPU_CU_SRCS ${Caffe2_GPU_HIP_JIT_FUSERS_SRCS})
  add_library(caffe2_nvrtc SHARED ${ATen_NVRTC_STUB_SRCS})
  target_compile_definitions(caffe2_nvrtc PRIVATE TORCH_CUDA_BUILD_MAIN_LIB)
  target_link_libraries(caffe2_nvrtc PRIVATE caffe2::nvrtc)
  install(TARGETS caffe2_nvrtc DESTINATION "${TORCH_INSTALL_LIB_DIR}")
  if(USE_NCCL)
    list(APPEND Caffe2_GPU_SRCS
      ${TORCH_SRC_DIR}/csrc/cuda/nccl.cpp)
  endif()
  if(USE_DISTRIBUTED)
    append_filelist("libtorch_cuda_distributed_sources" Caffe2_GPU_SRCS)
    set_source_files_properties(
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/ProcessGroupNCCL.cpp
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/cuda/utils.cpp
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/intra_node_comm.cpp
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/CudaDMAConnectivity.cpp
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory.cu
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryOps.cu
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.cpp
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/GroupStreamGuard.cpp
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.cu
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/nccl_extension.cu
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/ops/nccl_reduce_scatter_offset.cu
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/ops/nccl_all_to_all_nd.cu
      ${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/cuda_mem_pool.cpp
      PROPERTIES COMPILE_DEFINITIONS "PYTORCH_C10_DRIVER_API_SUPPORTED=1"
    )

    set(ASYNC_MM_FILE "${TORCH_SRC_DIR}/csrc/distributed/c10d/cuda/AsyncMM.cu")
    # Disable the warning to make cutlass warp-specialized cooperative kernel build for gcc-9
    if(CMAKE_COMPILER_IS_GNUCXX)
      set_property(SOURCE ${ASYNC_MM_FILE} APPEND PROPERTY COMPILE_OPTIONS "-Wno-unused-but-set-variable")
    endif()
    if(CUDA_NVCC_FLAGS MATCHES ".*compute_90.*")
      set_property(SOURCE ${ASYNC_MM_FILE} APPEND PROPERTY COMPILE_OPTIONS "-gencode=arch=compute_90a,code=sm_90a")
    endif()
  endif()
  set_source_files_properties(
    ${TORCH_ROOT}/aten/src/ATen/cuda/detail/LazyNVRTC.cpp
    PROPERTIES COMPILE_DEFINITIONS "NVRTC_SHORTHASH=${CUDA_NVRTC_SHORTHASH}"
  )
endif()

if(USE_ROCM)
  list(APPEND Caffe2_HIP_SRCS ${Caffe2_GPU_HIP_JIT_FUSERS_SRCS})
  if(USE_NCCL)
    list(APPEND Caffe2_HIP_SRCS
      ${TORCH_SRC_DIR}/csrc/cuda/nccl.cpp)
  endif()
  if(USE_DISTRIBUTED)
    append_filelist("libtorch_cuda_distributed_sources" Caffe2_HIP_SRCS)
  endif()
  # caffe2_nvrtc's stubs to driver APIs are useful for HIP.
  # See NOTE [ ATen NVRTC Stub and HIP ]
  add_library(caffe2_nvrtc SHARED ${ATen_NVRTC_STUB_SRCS})
  target_compile_definitions(caffe2_nvrtc PRIVATE TORCH_CUDA_BUILD_MAIN_LIB)
  target_link_libraries(caffe2_nvrtc hip::amdhip64 hiprtc::hiprtc)
  target_include_directories(caffe2_nvrtc PRIVATE ${CMAKE_BINARY_DIR})
  target_compile_definitions(caffe2_nvrtc PRIVATE USE_ROCM __HIP_PLATFORM_AMD__)
  install(TARGETS caffe2_nvrtc DESTINATION "${TORCH_INSTALL_LIB_DIR}")
endif()

list(APPEND TORCH_SRCS
  ${TORCH_SRC_DIR}/csrc/api/src/cuda.cpp
  ${TORCH_SRC_DIR}/csrc/api/src/mps.cpp
  ${TORCH_SRC_DIR}/csrc/api/src/print.cpp
  ${TORCH_SRC_DIR}/csrc/api/src/xpu.cpp
)

list(APPEND Caffe2_CPU_SRCS ${TORCH_SRCS})

if(USE_MPS)
  list(APPEND Caffe2_CPU_SRCS ${Caffe2_MPS_SRCS})
  list(APPEND Caffe2_CPU_SRCS ${TORCH_SRC_DIR}/csrc/inductor/aoti_torch/shim_mps.cpp)
  list(APPEND Caffe2_CPU_SRCS ${TORCH_SRC_DIR}/csrc/inductor/aoti_torch/shim_mps.mm)
  list(APPEND Caffe2_CPU_SRCS ${TORCH_SRC_DIR}/csrc/mps/shim_common.cpp)
  list(APPEND Caffe2_CPU_SRCS ${TORCH_SRC_DIR}/csrc/inductor/aoti_runner/model_container_runner_mps.cpp)
  if(CAN_COMPILE_METAL)
      file(TOUCH ${CMAKE_BINARY_DIR}/caffe2/aten/src/ATen/metallib_dummy.cpp)
      list(APPEND Caffe2_CPU_SRCS ${CMAKE_BINARY_DIR}/caffe2/aten/src/ATen/metallib_dummy.cpp)
  endif()
endif()

if(USE_ROCM)
  pytorch_hipify_source_list(Caffe2_CPU_SRCS ${Caffe2_CPU_SRCS})
  pytorch_hipify_source_list(Caffe2_HIP_SRCS ${Caffe2_HIP_SRCS})
  pytorch_hipify_source_list(Caffe2_HIP_TEST_SRCS ${Caffe2_HIP_TEST_SRCS})
endif()

# NOTE [ Linking AVX and non-AVX files ]
#
# Regardless of the CPU capabilities, we build some files with AVX2, and AVX512
# instruction set. If the host CPU doesn't support those, we simply ignore their
# functions at runtime during dispatch.
#
# We must make sure that those files are at the end of the input list when
# linking the torch_cpu library. Otherwise, the following error scenario might
# occur:
# 1. A non-AVX2 and an AVX2 file both call a function defined with the `inline`
#    keyword
# 2. The compiler decides not to inline this function
# 3. Two different versions of the machine code are generated for this function:
#    one without AVX2 instructions and one with AVX2.
# 4. When linking, the AVX2 version is found earlier in the input object files,
#    so the linker makes the entire library use it, even in code not guarded by
#    the dispatcher.
# 5. A CPU without AVX2 support executes this function, encounters an AVX2
#    instruction and crashes.
#
# Thus we organize the input files in the following order:
# 1. All files with no AVX-n support
# 2. All files with AVX2 support ('*AVX2.cpp')
# 3. All files with AVX512 support ('*AVX512.cpp')
set(Caffe2_CPU_SRCS_NON_AVX)
set(Caffe2_CPU_SRCS_AVX2)
set(Caffe2_CPU_SRCS_AVX512)
foreach(input_filename ${Caffe2_CPU_SRCS})
  if(${input_filename} MATCHES "AVX2\\.cpp")
    list(APPEND Caffe2_CPU_SRCS_AVX2 ${input_filename})
  elseif(${input_filename} MATCHES "AVX512\\.cpp")
    list(APPEND Caffe2_CPU_SRCS_AVX512 ${input_filename})
  else()
    list(APPEND Caffe2_CPU_SRCS_NON_AVX ${input_filename})
  endif()
endforeach(input_filename)
set(Caffe2_CPU_SRCS ${Caffe2_CPU_SRCS_NON_AVX} ${Caffe2_CPU_SRCS_AVX2} ${Caffe2_CPU_SRCS_AVX512})

# ==========================================================
# END formerly-libtorch sources
# ==========================================================

if(BUILD_LIBTORCHLESS)
  find_library(TORCH_CPU_LIB torch_cpu PATHS $ENV{LIBTORCH_LIB_PATH} NO_DEFAULT_PATH)

  if(USE_CUDA)
    find_library(TORCH_CUDA_LIB torch_cuda PATHS $ENV{LIBTORCH_LIB_PATH} NO_DEFAULT_PATH)
  endif()

  if(USE_ROCM)
    find_library(TORCH_HIP_LIB torch_hip PATHS $ENV{LIBTORCH_LIB_PATH} NO_DEFAULT_PATH)
  endif()

  if(USE_XPU)
    find_library(TORCH_XPU_LIB torch_xpu PATHS $ENV{LIBTORCH_LIB_PATH} NO_DEFAULT_PATH)
  endif()
  if(USE_XPU AND USE_C10D_XCCL AND NOT TARGET torch::xccl)
    add_library(torch_xccl INTERFACE)
    add_library(torch::xccl ALIAS torch_xccl)
  endif()
  add_subdirectory(../torch torch)
  # ---[ Torch python bindings build
  set(TORCH_PYTHON_COMPILE_OPTIONS ${TORCH_PYTHON_COMPILE_OPTIONS} PARENT_SCOPE)
  set(TORCH_PYTHON_LINK_OPTIONS "${TORCH_PYTHON_LINK_OPTIONS}" PARENT_SCOPE)
else()
  set(TORCH_LIB torch)
  set(TORCH_CPU_LIB torch_cpu)
  set(TORCH_CUDA_LIB torch_cuda)
  set(TORCH_HIP_LIB torch_hip)
  set(TORCH_XPU_LIB torch_xpu)
endif()


if(NOT BUILD_LIBTORCHLESS)
add_library(torch_cpu ${Caffe2_CPU_SRCS})
if(HAVE_SOVERSION)
  set_target_properties(torch_cpu PROPERTIES
      VERSION ${TORCH_VERSION} SOVERSION ${TORCH_SOVERSION})
endif()
torch_compile_options(torch_cpu)  # see cmake/public/utils.cmake
target_link_options(torch_cpu PRIVATE
  "$<$<PLATFORM_ID:Linux>:LINKER:--exclude-libs,libfbgemm.a>")

if("${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
  target_compile_options_if_supported(torch_cpu "-Wmissing-prototypes")
  target_compile_options_if_supported(torch_cpu "-Werror=missing-prototypes")
  if(TARGET torch_cuda)
    target_compile_options_if_supported(torch_cuda "-Wmissing-prototypes")
    target_compile_options_if_supported(torch_cuda "-Werror=missing-prototypes")
  endif()
  get_target_property(TORCH_CPU_SOURCES torch_cpu SOURCES)
  foreach(generated_file IN LISTS GENERATED_CXX_TORCH)
    set_source_files_properties(${generated_file} PROPERTIES COMPILE_OPTIONS "-Wno-missing-prototypes;-Wno-error=missing-prototypes;-mllvm=-openmp-opt-disable")
  endforeach()
  foreach(source_file IN LISTS TORCH_CPU_SOURCES)
    get_filename_component(source_file "${source_file}" REALPATH)
    string(FIND "${source_file}" "${CMAKE_BINARY_DIR}" res)
    if(res GREATER -1)
      set_property(SOURCE ${source_file} APPEND PROPERTY COMPILE_OPTIONS "-Wno-missing-prototypes" "-Wno-error=missing-prototypes")
      continue()
    endif()
    string(FIND "${source_file}" "embedding_lookup_idx_avx2.cc" res)
    if(res GREATER -1)
      set_property(SOURCE ${source_file} APPEND PROPERTY COMPILE_OPTIONS "-Wno-missing-prototypes" "-Wno-error=missing-prototypes")
    endif()
  endforeach()
endif()
if(USE_MPS)
  add_dependencies(torch_cpu metallibs)
  if(CAN_COMPILE_METAL)
    target_link_options(torch_cpu PRIVATE -Wl,-sectcreate,__TEXT,metal_basic,${CMAKE_CURRENT_BINARY_DIR}/aten/src/ATen/kernels_basic.metallib)
    if(CAN_COMPILE_METAL_41)
      target_link_options(torch_cpu PRIVATE -Wl,-sectcreate,__TEXT,metal_41,${CMAKE_CURRENT_BINARY_DIR}/aten/src/ATen/kernels_41.metallib)
      target_compile_definitions(torch_cpu PRIVATE CAN_BUILD_METAL_41)
    endif()
  else()
    target_compile_definitions(torch_cpu PRIVATE PYTORCH_JIT_COMPILE_SHADERS)
  endif()
endif()

option(TORCH_USE_IWYU "Use include-what-you-use to clean up header inclusion" OFF)
if(TORCH_USE_IWYU)
  find_program(iwyu NAMES include-what-you-use)
  if(iwyu)
    set(iwyu_cmd
        "include-what-you-use"
        "-Xiwyu"
        "--transitive_includes_only"
        "-Xiwyu"
        "--no_fwd_decls"
        "-Xiwyu"
        "--prefix_header_includes=keep"
        "-Xiwyu"
        "--mapping_file=${CMAKE_CURRENT_LIST_DIR}/../tools/iwyu/all.imp"
        )
    set_property(TARGET torch_cpu PROPERTY CXX_INCLUDE_WHAT_YOU_USE ${iwyu_cmd})
  endif()
endif()

set_property(SOURCE ${ATen_CORE_SRCS} APPEND
    PROPERTY COMPILE_DEFINITIONS "TORCH_ASSERT_ONLY_METHOD_OPERATORS")
set_property(SOURCE ${ATen_ATTENTION_KERNEL_SRCS} APPEND
    PROPERTY COMPILE_DEFINITIONS "TORCH_ASSERT_NO_OPERATORS")

if(USE_MPS)
  enable_language(OBJC OBJCXX)
endif()

if(USE_PRECOMPILED_HEADERS)
  target_precompile_headers(torch_cpu PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:ATen/core/ATen_pch.h>")
  # Exclude some files from using PCH
  set_source_files_properties(
      # Not built with OpenMP, so PCH is invalid
      ${CMAKE_SOURCE_DIR}/aten/src/ATen/MapAllocator.cpp
      # Builds with incompatible compiler flags
      ${Caffe2_CPU_SRCS_AVX2}
      ${Caffe2_CPU_SRCS_AVX512}
      PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
endif()

# Pass path to PocketFFT
if(AT_POCKETFFT_ENABLED)
  set_source_files_properties(
      "${PROJECT_SOURCE_DIR}/aten/src/ATen/native/mkl/SpectralOps.cpp"
      PROPERTIES INCLUDE_DIRECTORIES "${POCKETFFT_INCLUDE_DIR}")
endif()

if(CMAKE_COMPILER_IS_GNUCXX AND BUILD_LIBTORCH_CPU_WITH_DEBUG)
  # To enable debug fission we need to build libtorch_cpu with debug info on,
  # but this increases link time and peak memory usage if we use the
  # REL_WITH_DEB_INFO env var since that enables it for everything, but it's
  # only really necessary for libtorch_cpu.
  target_compile_options(torch_cpu PRIVATE "-g")
endif()

# Keep torch as a dependency aggregator without producing an empty library.
add_library(torch INTERFACE)

if(USE_ROCM)
  # Only .cu/.hip sources need LANGUAGE HIP; .cpp files compile as CXX.
  # Matches legacy hip_add_library behavior. Compiling .cpp as HIP emits
  # per-TU __hip_cuid_<hash> symbols; under sccache those symbols can collide
  # and cause "multiple definition" link errors.
  set(__caffe2_hip_srcs_hip ${Caffe2_HIP_SRCS})
  list(FILTER __caffe2_hip_srcs_hip INCLUDE REGEX "\\.(cu|hip)$")
  set_source_files_properties(${__caffe2_hip_srcs_hip} PROPERTIES LANGUAGE HIP)
endif()

# Compile exposed libraries.
if(USE_ROCM)
  list(APPEND Caffe2_HIP_SRCS ${GENERATED_CXX_TORCH_CUDA})
  add_library(torch_hip ${Caffe2_HIP_SRCS})
  target_compile_options(torch_hip PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${PROJECT_SOURCE_DIR}/cmake/hip_host_compiler_compat.h>")
  # HIP device code is compiled with -fno-gpu-rdc, so there is no device link
  # step and the C++ linker can drive this target.
  set_target_properties(torch_hip PROPERTIES LINKER_LANGUAGE CXX)
  if(USE_FLASH_ATTENTION OR USE_MEM_EFF_ATTENTION)
    target_link_libraries(torch_hip PRIVATE __caffe2_aotriton)
  endif()
  torch_compile_options(torch_hip)  # see cmake/public/utils.cmake
  # TODO: Not totally sure if this is live or not
  if(USE_NCCL)
    target_link_libraries(torch_hip PRIVATE __caffe2_nccl)
    target_compile_definitions(torch_hip PRIVATE USE_NCCL)
  endif()

  # On ROCm < 7.14 IntraNodeComm loads libamd_smi at runtime via dlopen, because
  # linking it would put its rsmi_* re-exports in the global scope and
  # interpose the librocm_smi64 symbols RCCL resolves there. On ROCm >= 7.14
  # RCCL no longer references rsmi_* at all, so there is nothing to interpose
  # and amd_smi is linked directly (see cmake/Dependencies.cmake).
  if(USE_DISTRIBUTED)
    target_link_libraries(torch_hip PRIVATE ${CMAKE_DL_LIBS})
  endif()

  if(USE_PRECOMPILED_HEADERS)
    target_precompile_headers(torch_hip PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:ATen/core/ATen_pch.h>")
  endif()
elseif(USE_CUDA)
  list(APPEND Caffe2_GPU_SRCS ${GENERATED_CXX_TORCH_CUDA})
  if(CUDA_SEPARABLE_COMPILATION)
    # Separate compilation fails when kernels using `thrust::sort_by_key`
    # are linked with the rest of CUDA code. Workaround by linking them separately.
    add_library(torch_cuda ${Caffe2_GPU_SRCS} ${Caffe2_GPU_CU_SRCS})
    set_property(TARGET torch_cuda PROPERTY CUDA_SEPARABLE_COMPILATION ON)

    add_library(torch_cuda_w_sort_by_key OBJECT
        ${Caffe2_GPU_SRCS_W_SORT_BY_KEY}
        ${Caffe2_GPU_CU_SRCS_W_SORT_BY_KEY})
    set_property(TARGET torch_cuda_w_sort_by_key PROPERTY CUDA_SEPARABLE_COMPILATION OFF)
    target_link_libraries(torch_cuda PRIVATE torch_cuda_w_sort_by_key)
  else()
    add_library(torch_cuda
        ${Caffe2_GPU_SRCS} ${Caffe2_GPU_SRCS_W_SORT_BY_KEY}
        ${Caffe2_GPU_CU_SRCS} ${Caffe2_GPU_CU_SRCS_W_SORT_BY_KEY})
  endif()
  torch_compile_options(torch_cuda)  # see cmake/public/utils.cmake
  target_compile_definitions(torch_cuda PRIVATE USE_CUDA)

  # native-AOT: embed the AOT-exported DSL kernels into torch_cuda. ONE include and no
  # logic here: tools/native_aot/gen_aot_lib.py decides everything and emits this file.
  # OPTIONAL, so a tree that embeds nothing does nothing.
  include("${CMAKE_BINARY_DIR}/native_aot/native_aot.cmake" OPTIONAL)

  if(USE_CUFILE)
    target_link_libraries(torch_cuda PRIVATE torch::cufile)
    target_compile_definitions(torch_cuda PRIVATE USE_CUFILE)
  endif()
  if(USE_CUSPARSELT)
      target_link_libraries(torch_cuda PRIVATE torch::cusparselt)
      target_compile_definitions(torch_cuda PRIVATE USE_CUSPARSELT)
  endif()
  if(USE_CUDSS)
    target_link_libraries(torch_cuda PRIVATE torch::cudss)
    target_compile_definitions(torch_cuda PRIVATE USE_CUDSS)
  endif()
  if(USE_NCCL)
    target_link_libraries(torch_cuda PRIVATE __caffe2_nccl)
    target_compile_definitions(torch_cuda PRIVATE USE_NCCL)
  endif()
  if(USE_NCCL_EP)
    target_compile_definitions(torch_cuda PRIVATE USE_NCCL_EP)
  endif()

  # Compile with NVSHMEM
  # Default value of `USE_NVSHMEM` is set in CMakeLists.txt under root, to ON.
  if(USE_NVSHMEM)
    if(NOT NVSHMEM_PY_DIR)
      execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
          "import importlib.util; s=importlib.util.find_spec('nvidia.nvshmem'); print(next(iter(s.submodule_search_locations)) if s and s.submodule_search_locations else '', end='')"
        OUTPUT_VARIABLE NVSHMEM_PY_DIR
        RESULT_VARIABLE _nvshmem_python_result)
      if(NOT _nvshmem_python_result EQUAL 0)
        set(NVSHMEM_PY_DIR "")
      endif()
    endif()
    message(STATUS "NVSHMEM_HOME set to:  '$ENV{NVSHMEM_HOME}'")
    message(STATUS "NVSHMEM wheel installed at:  '${NVSHMEM_PY_DIR}'")
    # Search order:
    # 1. If user has specified `NVSHMEM_HOME`, we use it;
    # 2. If NVSHMEM wheel has been installed, we use it, see
    # tools/setup_helpers/cmake.py, where we set `NVSHMEM_PY_DIR` to the wheel
    # location, e.g.
    # `/path/to/conda/lib/python3.10/site-packages/nvidia/nvshmem`,
    # 3. Let CMake find it in the default system paths, e.g. /usr/local.
    find_library(NVSHMEM_HOST_LIB
      # In pip install case, the lib suffix is `.so.3` instead of `.so`
      NAMES nvshmem_host libnvshmem_host.so.3 NAMES_PER_DIR
      HINTS $ENV{NVSHMEM_HOME} ${NVSHMEM_PY_DIR}
      PATH_SUFFIXES lib lib64 cuda/lib cuda/lib64 lib/x64
      DOC "The location of NVSHMEM host library.")
    find_library(NVSHMEM_DEVICE_LIB
      # Device lib is a `.a` file
      NAMES nvshmem_device
      HINTS $ENV{NVSHMEM_HOME} ${NVSHMEM_PY_DIR}
      PATH_SUFFIXES lib lib64 cuda/lib cuda/lib64 lib/x64
      DOC "The location of NVSHMEM device library.")
    find_path(NVSHMEM_INCLUDE_DIR
      NAMES nvshmem.h
      HINTS $ENV{NVSHMEM_HOME}/include ${NVSHMEM_PY_DIR}/include
      DOC "The location of NVSHMEM headers.")
    message(STATUS "NVSHMEM_HOST_LIB:  '${NVSHMEM_HOST_LIB}'")
    message(STATUS "NVSHMEM_DEVICE_LIB:  '${NVSHMEM_DEVICE_LIB}'")
    message(STATUS "NVSHMEM_INCLUDE_DIR:  '${NVSHMEM_INCLUDE_DIR}'")
  endif()

  # If NVSHMEM libraries are found, build torch_cuda with NVSHMEM support.
  if(NVSHMEM_HOST_LIB AND NVSHMEM_DEVICE_LIB AND NVSHMEM_INCLUDE_DIR)
    message(STATUS "NVSHMEM found, building with NVSHMEM support")
    include_directories(${NVSHMEM_INCLUDE_DIR})

    # Linking with nvshmem requires the source binary to be built with -rdc
    # which is not viable for libtorch_cuda. So we isolate the linking of
    # nvshmem in torch_nvshmem.
    add_library(torch_nvshmem SHARED
        "${TORCH_SRC_DIR}/csrc/distributed/c10d/cuda/utils.cpp"
        "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu"
        "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cpp"
        "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemoryKernels.cu"
        "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.cpp"
    )
    # Add torch_cpu as a dependency to ensure ATen headers are available
    # torch::cudart provides CUDA include directories for .cpp files that include cuda_runtime.h
    target_link_libraries(torch_nvshmem PRIVATE torch_cpu torch::cudart)
    set_target_properties(torch_nvshmem PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    target_compile_options(torch_nvshmem PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-rdc=true>)
    target_compile_options(torch_nvshmem PRIVATE "-U__CUDA_NO_HALF_OPERATORS__")
    target_link_libraries(torch_nvshmem PRIVATE
        ${NVSHMEM_HOST_LIB}
        ${NVSHMEM_DEVICE_LIB}
    )
    set_property(TARGET torch_nvshmem APPEND PROPERTY
        INSTALL_RPATH "${_rpath_portable_origin}/../../nvidia/nvshmem/lib")
    target_compile_definitions(torch_cuda PUBLIC USE_NVSHMEM)
    target_compile_definitions(torch_nvshmem PUBLIC USE_NVSHMEM)
    target_link_libraries(torch_cuda PRIVATE torch_nvshmem)
    install(TARGETS torch_nvshmem EXPORT Caffe2Targets DESTINATION "${TORCH_INSTALL_LIB_DIR}")
  elseif(USE_NVSHMEM)
    message(FATAL_ERROR
      "CUDA distributed builds require the NVSHMEM host library, device library, "
      "and headers")
  else()
    message(STATUS "NVSHMEM not found, not building with NVSHMEM support.")
  endif()

  if(USE_FLASH_ATTENTION)
    target_compile_definitions(torch_cuda PRIVATE
        USE_FLASH_ATTENTION
        FLASHATTENTION_DISABLE_ALIBI    # Disable alibi attention as it's not currently used
        FLASHATTENTION_DISABLE_SOFTCAP
        FLASH_NAMESPACE=pytorch_flash
        UNFUSE_FMA                      # Addressing issue #121558
      )
    target_sources(torch_cuda PRIVATE $<TARGET_OBJECTS:flash_attention>)
    target_include_directories(torch_cuda SYSTEM PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/flash-attention/csrc>
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/flash-attention/include>
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/cutlass/include>
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/flash-attention/csrc/flash_attn/src>
      $<INSTALL_INTERFACE:include>
    )
  endif()
  if(USE_MEM_EFF_ATTENTION)
    target_compile_definitions(torch_cuda PRIVATE USE_MEM_EFF_ATTENTION)
  endif()
  if(BUILD_LAZY_CUDA_LINALG)
    add_library(torch_cuda_linalg ${ATen_CUDA_LINALG_SRCS})
    target_compile_definitions(torch_cuda_linalg PRIVATE USE_CUDA BUILD_LAZY_CUDA_LINALG)
    target_link_libraries(torch_cuda_linalg PRIVATE
        torch_cpu
        torch_cuda
    )
    if($ENV{ATEN_STATIC_CUDA})
    target_link_libraries(torch_cuda_linalg PRIVATE
        CUDA::cusolver_static
        ${CUDAToolkit_LIBRARY_DIR}/libcusolver_lapack_static.a     # needed for libcusolver_static
    )
    else()
      target_link_libraries(torch_cuda_linalg PRIVATE
          CUDA::cusolver
      )
    endif()
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../aten/src/ATen/native/cuda/LinearAlgebraStubs.cpp PROPERTIES COMPILE_FLAGS "-DBUILD_LAZY_CUDA_LINALG")
    install(TARGETS torch_cuda_linalg DESTINATION "${TORCH_INSTALL_LIB_DIR}")
  endif()

  if(USE_PRECOMPILED_HEADERS)
    target_precompile_headers(torch_cuda PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:ATen/core/ATen_pch.h>")
  endif()

  # Apply suggestion from comment https://github.com/pytorch/pytorch/issues/113053#issuecomment-2115375714
  if(LINUX)
    set_source_files_properties(
      ${CMAKE_CURRENT_SOURCE_DIR}/../aten/src/ATen/cuda/CUDASparseDescriptors.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../aten/src/ATen/cuda/CUDASparseBlas.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../aten/src/ATen/native/sparse/cuda/SparseCUDABlas.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp
      PROPERTIES COMPILE_OPTIONS -Wno-deprecated-declarations)
  endif()
  # Set driver api defined for PeerToPeerAccess
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../aten/src/ATen/cuda/PeerToPeerAccess.cpp PROPERTIES COMPILE_FLAGS "-DPYTORCH_C10_DRIVER_API_SUPPORTED=1")

endif()

if(USE_XPU)
  list(APPEND Caffe2_XPU_SRCS ${GENERATED_CXX_TORCH_XPU})
  list(APPEND Caffe2_XPU_SRCS ${TORCH_SRC_DIR}/csrc/xpu/XPUPluggableAllocator.cpp)
  list(APPEND Caffe2_XPU_SRCS ${TORCH_SRC_DIR}/csrc/inductor/aoti_torch/shim_xpu.cpp)
  list(APPEND Caffe2_XPU_SRCS ${TORCH_SRC_DIR}/csrc/inductor/aoti_runner/model_container_runner_xpu.cpp)
  add_library(torch_xpu ${Caffe2_XPU_SRCS})
  torch_compile_options(torch_xpu)  # see cmake/public/utils.cmake
  target_link_options(torch_xpu PRIVATE
    "$<$<PLATFORM_ID:Linux>:LINKER:--gc-sections>"
    "$<$<PLATFORM_ID:Linux>:LINKER:--exclude-libs,libdnnl.a>")
  target_compile_definitions(torch_xpu PRIVATE USE_XPU)

  # ATen XPU implementation
  set(TORCH_XPU_OPS_DIR ${TORCH_ROOT}/third_party/torch-xpu-ops)
  set(TORCH_XPU_OPS_REPO_URL https://github.com/BakeLab/torch-xpu-ops.git)
  file(READ "${TORCH_ROOT}/third_party/xpu.txt" TORCH_XPU_OPS_REF)
  string(STRIP "${TORCH_XPU_OPS_REF}" TORCH_XPU_OPS_REF)
  string(LENGTH "${TORCH_XPU_OPS_REF}" _ref_length)
  if(TORCH_XPU_OPS_REF MATCHES "^release/[0-9]+\\.[0-9]+$")
    set(TORCH_XPU_OPS_REF "refs/heads/${TORCH_XPU_OPS_REF}")
  elseif(NOT (_ref_length EQUAL 40 AND TORCH_XPU_OPS_REF MATCHES "^[0-9a-f]+$"))
    message(FATAL_ERROR "Invalid ref in third_party/xpu.txt: ${TORCH_XPU_OPS_REF}; expected 40 lowercase hexadecimal characters or release/X.Y")
  endif()
  if(NOT EXISTS "${TORCH_XPU_OPS_DIR}/.git")
    execute_process(
      COMMAND git clone --quiet ${TORCH_XPU_OPS_REPO_URL} ${TORCH_XPU_OPS_DIR}
      RESULT_VARIABLE _exitcode)
    if(NOT _exitcode EQUAL 0)
      message(FATAL_ERROR "Fail to clone ${TORCH_XPU_OPS_REPO_URL}")
    endif()
  endif()
  # Existing build trees must follow the configured fork as well.
  execute_process(
    COMMAND git remote set-url origin ${TORCH_XPU_OPS_REPO_URL}
    WORKING_DIRECTORY ${TORCH_XPU_OPS_DIR}
    COMMAND_ERROR_IS_FATAL ANY)
  execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY ${TORCH_XPU_OPS_DIR}
    OUTPUT_VARIABLE TORCH_XPU_OPS_CURRENT_COMMIT
    RESULT_VARIABLE _exitcode
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _exitcode EQUAL 0)
    set(TORCH_XPU_OPS_CURRENT_COMMIT "")
  endif()
  set(TORCH_XPU_OPS_RESOLVED_COMMIT "${TORCH_XPU_OPS_REF}")
  if(NOT TORCH_XPU_OPS_CURRENT_COMMIT STREQUAL TORCH_XPU_OPS_REF)
    execute_process(
      COMMAND git fetch --quiet origin "${TORCH_XPU_OPS_REF}"
      WORKING_DIRECTORY ${TORCH_XPU_OPS_DIR}
      RESULT_VARIABLE _exitcode)
    if(NOT _exitcode EQUAL 0)
      message(FATAL_ERROR "Fail to fetch torch-xpu-ops ref ${TORCH_XPU_OPS_REF} from origin")
    endif()
  endif()
  if(TORCH_XPU_OPS_REF MATCHES "^refs/heads/")
    execute_process(
      COMMAND git rev-parse --verify "FETCH_HEAD^{commit}"
      WORKING_DIRECTORY ${TORCH_XPU_OPS_DIR}
      OUTPUT_VARIABLE TORCH_XPU_OPS_RESOLVED_COMMIT
      RESULT_VARIABLE _exitcode
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _exitcode EQUAL 0)
      message(FATAL_ERROR "Fail to resolve torch-xpu-ops ref ${TORCH_XPU_OPS_REF}")
    endif()
  endif()
  # --force: the patch loop below leaves the tree dirty, so a plain checkout
  # refuses to run on the next configure.
  execute_process(
    COMMAND git checkout --quiet --force --detach "${TORCH_XPU_OPS_RESOLVED_COMMIT}"
    WORKING_DIRECTORY ${TORCH_XPU_OPS_DIR}
    RESULT_VARIABLE _exitcode)
  if(NOT _exitcode EQUAL 0)
    message(FATAL_ERROR "Fail to checkout ${TORCH_XPU_OPS_REPO_URL} to ${TORCH_XPU_OPS_RESOLVED_COMMIT}")
  endif()
  set(TORCH_XPU_OPS_RESOLVED_COMMIT "${TORCH_XPU_OPS_RESOLVED_COMMIT}" PARENT_SCOPE)

  # torch-xpu-ops is fetched at a pinned commit and still calls ATen
  # quantization APIs that this tree no longer has. Re-apply the fixups after
  # every checkout, since the checkout above resets the tree.
  apply_third_party_patches(
      "${TORCH_ROOT}/third_party/xpu_patches" "${TORCH_XPU_OPS_DIR}" torch-xpu-ops)

  set(TORCH_XPU_OPS_INCLUDE_DIRS
      ${TORCH_SRC_DIR}/csrc/api
      ${TORCH_SRC_DIR}/csrc/api/include
      ${Caffe2_CPU_INCLUDE}
      ${Caffe2_XPU_INCLUDE}
      ${ATen_XPU_SYSTEM_INCLUDE})
  # Keep the torch-xpu-ops compute target Python-ABI-agnostic so unified
  # manywheel jobs can reuse SYCL/C++ objects across Python versions. Future
  # Python bindings should use a separate ABI-specific target.
  if(DEFINED Python_INCLUDE_DIRS)
    list(REMOVE_ITEM TORCH_XPU_OPS_INCLUDE_DIRS ${Python_INCLUDE_DIRS})
  endif()
  if(DEFINED Python3_INCLUDE_DIRS)
    list(REMOVE_ITEM TORCH_XPU_OPS_INCLUDE_DIRS ${Python3_INCLUDE_DIRS})
  endif()
  # Some Python-derived include paths (for example NumPy/site-packages entries)
  # can still arrive through transitive include sets and vary per CPython ABI.
  # Strip them so FindSYCL custom-command scripts stay stable across iterations.
  list(FILTER TORCH_XPU_OPS_INCLUDE_DIRS EXCLUDE REGEX "(^|/)site-packages(/|$)")
  list(FILTER TORCH_XPU_OPS_INCLUDE_DIRS EXCLUDE REGEX "(^|/)python[0-9.]+(/|$)")
  # Pass the target as a dependency so that ATen headers generation
  # could be followed by torch-xpu-ops build.
  # 1. Sources in torch-xpu-ops depend on generated ATen headers.
  # 2. Using add_custom_command in torch-xpu-ops to define sycl device sources
  #    compilation. add_custom_command requires an explicit dependency.
  list(APPEND ATen_XPU_SYSTEM_INCLUDE ${TORCH_XPU_OPS_DIR}/src)
  set(TORCH_XPU_OPS_PYTORCH_DEPS ATEN_CPU_FILES_GEN_TARGET)

  add_subdirectory(${TORCH_ROOT}/third_party/torch-xpu-ops
      ${CMAKE_BINARY_DIR}/caffe2/aten_xpu)
  if(NOT TARGET torch_xpu_ops)
    message(WARNING "Failed to include ATen XPU implementation target")
  else()
    target_compile_definitions(torch_xpu_ops PRIVATE USE_XPU)
    # USE_C10D_XCCL to decide if XCCL backend is enabled in torch-xpu-ops build.
    if(USE_C10D_XCCL)
      target_compile_definitions(torch_xpu PUBLIC USE_C10D_XCCL)
      target_link_libraries(torch_xpu_ops PRIVATE nlohmann)
    endif()
    target_link_libraries(torch_xpu PRIVATE torch_xpu_ops)

    # Set cached ${ATen_XPU_INCLUDE_DIRS} to torch
    include_directories(SYSTEM ${ATen_XPU_INCLUDE_DIRS})
    message(INFO "Install ${TORCH_XPU_OPS_DIR}/src/ATen/xpu to ${TORCH_INSTALL_INCLUDE_DIR}/ATen/xpu")
    install(DIRECTORY "${TORCH_XPU_OPS_DIR}/src/ATen/xpu"
        DESTINATION ${TORCH_INSTALL_INCLUDE_DIR}/ATen/
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")

  endif()
endif()

# ==========================================================
# formerly-libtorch flags
# ==========================================================


target_include_directories(torch_cpu PRIVATE
  ${TORCH_SRC_DIR}/csrc/api
  ${TORCH_SRC_DIR}/csrc/api/include)


set(TH_CPU_INCLUDE
  # dense
  aten/src/TH
  ${CMAKE_CURRENT_BINARY_DIR}/aten/src/TH
  ${TORCH_ROOT}/aten/src
  ${CMAKE_CURRENT_BINARY_DIR}/aten/src

  ${CMAKE_BINARY_DIR}/aten/src)
target_include_directories(torch_cpu PRIVATE ${TH_CPU_INCLUDE})

set(ATen_CPU_INCLUDE
  ${TORCH_ROOT}/aten/src
  ${CMAKE_CURRENT_BINARY_DIR}/../aten/src
  ${CMAKE_BINARY_DIR}/aten/src)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../aten/src/ATen/native/RNN.cpp PROPERTIES COMPILE_FLAGS -Wno-deprecated-declarations)
endif()


target_include_directories(torch_cpu PRIVATE ${ATen_CPU_INCLUDE})

target_include_directories(torch_cpu PRIVATE
  ${TORCH_SRC_DIR}/csrc
  ${TORCH_SRC_DIR}/headeronly)
if(USE_ROCM)
  target_include_directories(torch_cpu BEFORE PRIVATE
    ${PYTORCH_HIPIFY_TORCH_DIR}/csrc
    ${PYTORCH_HIPIFY_TORCH_DIR}/headeronly)
endif()

target_include_directories(torch_cpu PRIVATE
  ${TORCH_ROOT}/third_party/miniz-3.0.2)

target_include_directories(torch_cpu PRIVATE
  ${TORCH_ROOT}/torch/csrc/profiler/kineto/libkineto/include)

if(USE_KINETO)
  target_include_directories(torch_cpu PRIVATE
    ${TORCH_ROOT}/torch/csrc/profiler/kineto/libkineto/src)
endif()


# The native .pftrace encoder's only extra build dep (perfetto) is pulled in
# just when the CUPTI stubs were generated above (CUPTI_STUBS_GENERATED): the
# encoder is useless without Cuspy, which is unavailable at runtime
# absent the stubs. TORCH_CUPTI_PFTRACE selects the real encoder in
# cuspy_pftrace.cpp; without it that TU compiles a dependency-free stub that
# raises, so perfetto is not required. (Compression uses the in-tree miniz,
# already on torch_cpu's include path above, so it needs no gating.)
if(CUPTI_STUBS_GENERATED)
  target_compile_definitions(torch_cpu PRIVATE TORCH_CUPTI_PFTRACE)
  # Perfetto SDK amalgamation: Cuspy's native .pftrace encoder
  # (cuspy_pftrace.cpp) builds traces via protozero. perfetto.cc is one
  # self-contained TU; --gc-sections drops the unused tracing SDK so only the
  # protozero runtime (~15KB) survives in the final binary. Warnings are
  # suppressed for the vendored source (torch_cpu builds with -Werror).
  target_include_directories(torch_cpu PRIVATE
    ${TORCH_ROOT}/third_party/perfetto/sdk)
  target_sources(torch_cpu PRIVATE
    ${TORCH_ROOT}/third_party/perfetto/sdk/perfetto.cc)
  set_source_files_properties(
    ${TORCH_ROOT}/third_party/perfetto/sdk/perfetto.cc
    PROPERTIES COMPILE_OPTIONS -w)
endif()

# Kineto installs its own public headers to include/kineto.
install(DIRECTORY
  "${TORCH_SRC_DIR}/csrc"
  "${TORCH_SRC_DIR}/headeronly"
  DESTINATION ${TORCH_INSTALL_INCLUDE_DIR}/torch
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
    REGEX "/csrc/profiler/kineto$" EXCLUDE)
if(USE_ROCM)
  install(DIRECTORY
    "${PYTORCH_HIPIFY_TORCH_DIR}/csrc"
    "${PYTORCH_HIPIFY_TORCH_DIR}/headeronly"
    DESTINATION ${TORCH_INSTALL_INCLUDE_DIR}/torch
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
    REGEX "/csrc/profiler/kineto$" EXCLUDE)
endif()

set(TORCH_HEADER_SRC_DIR "${TORCH_SRC_DIR}")
if(USE_ROCM)
  set(TORCH_HEADER_SRC_DIR "${PYTORCH_HIPIFY_TORCH_DIR}")
endif()
install(FILES
  "${TORCH_HEADER_SRC_DIR}/script.h"
  "${TORCH_HEADER_SRC_DIR}/extension.h"
  "${TORCH_HEADER_SRC_DIR}/custom_class.h"
  "${TORCH_HEADER_SRC_DIR}/library.h"
  "${TORCH_HEADER_SRC_DIR}/custom_class_detail.h"
  DESTINATION ${TORCH_INSTALL_INCLUDE_DIR}/torch)
if(BUILD_TEST)
  add_subdirectory(${TORCH_ROOT}/test/cpp/jit ${CMAKE_BINARY_DIR}/test_jit)
  add_subdirectory(${TORCH_ROOT}/test/cpp/profiler ${CMAKE_BINARY_DIR}/test_profiler)
  add_subdirectory(${TORCH_ROOT}/test/inductor ${CMAKE_BINARY_DIR}/test_inductor)
  add_subdirectory(${TORCH_ROOT}/test/cpp/aoti_abi_check ${CMAKE_BINARY_DIR}/test_aoti_abi_check)
  add_subdirectory(${TORCH_ROOT}/test/cpp/shim ${CMAKE_BINARY_DIR}/test_shim)
  if(BUILD_AOT_INDUCTOR_TEST)
    add_subdirectory(${TORCH_ROOT}/test/cpp/aoti_inference ${CMAKE_BINARY_DIR}/test_aoti_inference)
  endif()

  if(USE_DISTRIBUTED)
    add_subdirectory(${TORCH_ROOT}/test/cpp/c10d ${CMAKE_BINARY_DIR}/test_cpp_c10d)
  endif()
endif()

# CMake config for external projects.
configure_file(
  ${PROJECT_SOURCE_DIR}/cmake/TorchConfigVersion.cmake.in
  ${PROJECT_BINARY_DIR}/TorchConfigVersion.cmake
  @ONLY)
configure_file(
  ${TORCH_ROOT}/cmake/TorchConfig.cmake.in
  ${PROJECT_BINARY_DIR}/TorchConfig.cmake
  @ONLY)
install(FILES
  ${PROJECT_BINARY_DIR}/TorchConfigVersion.cmake
  ${PROJECT_BINARY_DIR}/TorchConfig.cmake
  DESTINATION share/cmake/Torch)

# ---[ Torch python bindings build
add_subdirectory(../torch torch)
set(TORCH_PYTHON_COMPILE_OPTIONS ${TORCH_PYTHON_COMPILE_OPTIONS} PARENT_SCOPE)
set(TORCH_PYTHON_LINK_OPTIONS "${TORCH_PYTHON_LINK_OPTIONS}" PARENT_SCOPE)
# ==========================================================
# END formerly-libtorch flags
# ==========================================================

target_include_directories(torch_cpu PUBLIC
  $<BUILD_INTERFACE:${TORCH_SRC_DIR}/csrc/api>
  $<BUILD_INTERFACE:${TORCH_SRC_DIR}/csrc/api/include>)

if(USE_ROCM)
  target_compile_definitions(torch_hip PRIVATE
    USE_ROCM
    __HIP_PLATFORM_AMD__
    )
  if(USE_FLASH_ATTENTION)
    target_compile_definitions(torch_hip PRIVATE
        USE_FLASH_ATTENTION
        FLASHATTENTION_DISABLE_ALIBI    # Disable alibi attention as it's not currently used
        FLASHATTENTION_DISABLE_SOFTCAP
        FLASH_NAMESPACE=pytorch_flash
        UNFUSE_FMA                      # Addressing issue #121558
      )
  endif()
  if(USE_MEM_EFF_ATTENTION)
    target_compile_definitions(torch_hip PRIVATE USE_MEM_EFF_ATTENTION)
  endif()
  if(TARGET ck_sdpa)
    target_compile_definitions(torch_hip PRIVATE USE_ROCM_CK_SDPA)
  endif()
  if(USE_HIPSPARSELT)
    target_compile_definitions(torch_hip PRIVATE USE_HIPSPARSELT)
  endif()

  message(INFO "USE_NVSHMEM=${USE_NVSHMEM} USE_ROCM=${USE_ROCM} rocshmem_FOUND=${rocshmem_FOUND} rocshmem_VERSION=${rocshmem_VERSION}")
  if(USE_NVSHMEM)
    # rocSHMEM >= 3.5.0 exports the device reduce used by Triton.
    if(rocshmem_FOUND AND rocshmem_VERSION VERSION_GREATER_EQUAL "3.5.0")
      # rocSHMEM upstream ships device code for a subset of AMD gfx targets only.
      set(ROCSHMEM_SUPPORTED_ARCH gfx950 gfx1201)
      set(_torch_rocshmem_build_arches)
      foreach(_arch ${PYTORCH_ROCM_ARCH})
        list(FIND ROCSHMEM_SUPPORTED_ARCH "${_arch}" _rocsmem_supported_idx)
        if(NOT _rocsmem_supported_idx EQUAL -1)
          list(APPEND _torch_rocshmem_build_arches "${_arch}")
        endif()
      endforeach()
      if(_torch_rocshmem_build_arches)
        message(STATUS "rocSHMEM found, building with rocSHMEM support for arches: ${_torch_rocshmem_build_arches}")
        message(STATUS "ROCSHMEM_INCLUDE_DIR: '${ROCSHMEM_INCLUDE_DIR}'")
        set(TORCH_ROCSHMEM_SRCS
          "${TORCH_SRC_DIR}/csrc/distributed/c10d/cuda/utils.cpp"
          "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/rocshmem_extension.cu"
          "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cpp"
          "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemoryKernels.cu"
          "${TORCH_SRC_DIR}/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.cpp"
        )
        pytorch_hipify_source_list(
          TORCH_ROCSHMEM_SRCS ${TORCH_ROCSHMEM_SRCS})
        set_source_files_properties(${TORCH_ROCSHMEM_SRCS} PROPERTIES LANGUAGE HIP)

        add_library(torch_rocshmem SHARED ${TORCH_ROCSHMEM_SRCS})

        # Override the global -fno-gpu-rdc with -fgpu-rdc so device linker
        # can pull in rocSHMEM device APIs.
        target_compile_options(torch_rocshmem PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fgpu-rdc>)

        set_target_properties(torch_rocshmem PROPERTIES LINKER_LANGUAGE HIP)


        # torch_rocshmem is built with -fgpu-rdc, so its HIP link step performs
        # device linking and must carry the full arch list explicitly.
        set_target_properties(
            torch_rocshmem PROPERTIES HIP_ARCHITECTURES "${_torch_rocshmem_build_arches}")


        target_compile_definitions(torch_hip PUBLIC USE_NVSHMEM)
        target_compile_definitions(torch_rocshmem PUBLIC USE_NVSHMEM USE_ROCM)

        target_link_libraries(torch_rocshmem PRIVATE roc::rocshmem)

        # The ASAN ROCm SDK ships the __device__ implementations of the rocSHMEM
        # API in per-arch bitcode (librocshmem_device_<arch>.bc), separate from
        # the host archive. Pass it straight to the device (offload) linker so it
        # joins the device LTO link as bitcode and the symbols our kernels
        # reference stay live. Routing it through the normal HIP input path
        # instead recompiles it in isolation with -fvisibility=hidden and
        # -amdgpu-internalize-symbols, which dead-strips the library symbols
        # before the consumer's references are ever seen.
        if(USE_ASAN)
          foreach(_arch ${_torch_rocshmem_build_arches})
            string(REGEX REPLACE ":.*" "" _arch_base "${_arch}")
            set(_dev_bc "${ROCM_PATH}/lib/librocshmem_device_${_arch_base}.bc")
            if(EXISTS "${_dev_bc}")
              target_link_options(torch_rocshmem PRIVATE "SHELL:-Xoffload-linker ${_dev_bc}")
            else()
              message(WARNING "rocSHMEM device bitcode not found for ${_arch_base}: ${_dev_bc}")
            endif()
          endforeach()
        endif()

        target_link_libraries(torch_hip PRIVATE torch_rocshmem)

        install(TARGETS torch_rocshmem EXPORT Caffe2Targets DESTINATION
          "${TORCH_INSTALL_LIB_DIR}")
      else()
        message(STATUS
          "rocSHMEM found but skipped: PYTORCH_ROCM_ARCH has no entry in "
          "ROCSHMEM_SUPPORTED_ARCH (${ROCSHMEM_SUPPORTED_ARCH}). "
          "Building without rocSHMEM support.")
      endif()
    elseif(rocshmem_FOUND)
      message(STATUS
        "rocSHMEM found but skipped: requires rocSHMEM >= 3.5.0 "
        "(found '${rocshmem_VERSION}'). Building without rocSHMEM support.")
    else()
      message(WARNING "rocSHMEM not found (USE_NVSHMEM=ON). Building without rocSHMEM support.")
    endif()
  endif() #USE_NVSHMEM
endif()

# Pass USE_DISTRIBUTED to torch_cpu, as some code is compiled only when
# USE_DISTRIBUTED is set.
if(USE_DISTRIBUTED)
  target_compile_definitions(torch_cpu PUBLIC USE_DISTRIBUTED)
  if(USE_GLOO AND USE_C10D_GLOO)
    target_compile_definitions(torch_cpu PUBLIC USE_C10D_GLOO)
  endif()
  if(USE_NCCL AND USE_C10D_NCCL)
    if(USE_ROCM)
      target_compile_definitions(torch_hip PUBLIC USE_C10D_NCCL)
    else()
      target_compile_definitions(torch_cuda PUBLIC USE_C10D_NCCL)
    endif()
  endif()
endif()

target_link_libraries(torch_cpu PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,c10>)
target_link_libraries(torch_cpu PUBLIC ${Caffe2_PUBLIC_DEPENDENCY_LIBS})
target_link_libraries(torch_cpu PRIVATE ${Caffe2_DEPENDENCY_LIBS})
target_link_libraries(torch_cpu PRIVATE ${Caffe2_DEPENDENCY_WHOLE_LINK_LIBS})
endif()
target_include_directories(torch_cpu INTERFACE $<INSTALL_INTERFACE:include>)
target_include_directories(torch_cpu PRIVATE ${Caffe2_CPU_INCLUDE})
target_include_directories(torch_cpu SYSTEM PRIVATE "${Caffe2_DEPENDENCY_INCLUDE}")

target_compile_definitions(torch_cpu PRIVATE CAFFE2_BUILD_MAIN_LIB)
if(USE_CUDA)
  target_compile_definitions(torch_cuda PRIVATE TORCH_CUDA_BUILD_MAIN_LIB)
endif()

if(USE_ROCM)
  target_compile_definitions(torch_hip PRIVATE TORCH_CUDA_BUILD_MAIN_LIB)
endif()

if(USE_XPU)
  # DispatchStub includes an XPU slot only when USE_XPU is defined. Keep
  # its layout and dispatch cases consistent across CPU and XPU targets.
  target_compile_definitions(torch_cpu PUBLIC USE_XPU)
  target_compile_definitions(torch_xpu PRIVATE TORCH_XPU_BUILD_MAIN_LIB)
endif()

set(EXPERIMENTAL_SINGLE_THREAD_POOL "0" CACHE STRING
  "Experimental option to use a single thread pool for inter- and intra-op parallelism")
if("${EXPERIMENTAL_SINGLE_THREAD_POOL}")
  target_compile_definitions(torch_cpu PUBLIC AT_EXPERIMENTAL_SINGLE_THREAD_POOL=1)
endif()

caffe2_interface_library(torch_cpu torch_cpu_library)

if(USE_CUDA)
  caffe2_interface_library(torch_cuda torch_cuda_library)
elseif(USE_ROCM)
  caffe2_interface_library(torch_hip torch_hip_library)
elseif(USE_XPU)
  caffe2_interface_library(torch_xpu torch_xpu_library)
endif()

add_library(torch_library INTERFACE)
target_link_libraries(torch_library INTERFACE torch)

install(TARGETS torch_cpu torch_cpu_library EXPORT Caffe2Targets DESTINATION "${TORCH_INSTALL_LIB_DIR}")

if((LINUX OR APPLE) AND BUILD_SHARED_LIBS)
  function(add_torch_compatibility_library compat_name owner_target)
    add_library(${compat_name}_compat SHARED torch_compatibility.cpp)
    set_target_properties(${compat_name}_compat PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/compat"
      LINKER_LANGUAGE CXX
      OUTPUT_NAME ${compat_name})
    add_dependencies(${compat_name}_compat ${owner_target})
    if(APPLE)
      target_link_libraries(${compat_name}_compat PRIVATE
        "$<LINK_LIBRARY:NEEDED_LIBRARY,$<TARGET_FILE:${owner_target}>>")
    else()
      target_link_libraries(${compat_name}_compat PRIVATE
        "$<LINK_LIBRARY:TORCH_COMPAT_NEEDED,$<TARGET_FILE:${owner_target}>>")
    endif()
    set(_compat_build_path
      "${CMAKE_BINARY_DIR}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}${compat_name}${CMAKE_SHARED_LIBRARY_SUFFIX}")
    add_custom_command(TARGET ${compat_name}_compat POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/lib"
      COMMAND ${CMAKE_COMMAND} -E rm -f "${_compat_build_path}"
      COMMAND ${CMAKE_COMMAND} -E create_symlink
        "$<TARGET_FILE:${compat_name}_compat>" "${_compat_build_path}")
    install(TARGETS ${compat_name}_compat DESTINATION "${TORCH_INSTALL_LIB_DIR}")
  endfunction()

  add_torch_compatibility_library(c10 torch_cpu)
  add_torch_compatibility_library(torch torch_cpu)

  if(LINUX)
    if(USE_CUDA)
      add_torch_compatibility_library(c10_cuda torch_cuda)
    endif()
    if(USE_ROCM)
      add_torch_compatibility_library(c10_hip torch_hip)
    endif()
    if(USE_XPU)
      add_torch_compatibility_library(c10_xpu torch_xpu)
    endif()
  endif()
endif()

if(USE_CUDA)
  install(TARGETS torch_cuda torch_cuda_library EXPORT Caffe2Targets DESTINATION "${TORCH_INSTALL_LIB_DIR}")
elseif(USE_ROCM)
  install(TARGETS torch_hip torch_hip_library EXPORT Caffe2Targets DESTINATION "${TORCH_INSTALL_LIB_DIR}")
elseif(USE_XPU)
  install(TARGETS torch_xpu torch_xpu_library EXPORT Caffe2Targets DESTINATION "${TORCH_INSTALL_LIB_DIR}")
endif()

install(TARGETS torch torch_library EXPORT Caffe2Targets DESTINATION "${TORCH_INSTALL_LIB_DIR}")

target_link_libraries(torch INTERFACE torch_cpu_library)

if(USE_CUDA)
  target_link_libraries(torch INTERFACE torch_cuda_library)
elseif(USE_ROCM)
  target_link_libraries(torch INTERFACE torch_hip_library)
endif()

if(USE_XPU)
  target_link_libraries(torch INTERFACE torch_xpu_library)
endif()

torch_optimize_layout_if_enabled(torch_cpu)
if(USE_CUDA)
  torch_optimize_layout_if_enabled(torch_cuda)
endif()

if(PRINT_CMAKE_DEBUG_INFO)
  print_target_properties(torch)
  print_target_properties(torch_cpu)
endif()


# ---[ CUDA library.
if(USE_CUDA)
  # FIXME: If kineto is linked with CUPTI it pollutes torch_cpu with CUDA dependencies
  # Even worse, it never declares that it depends on cudart, but calls the API, see
  # https://github.com/pytorch/kineto/blob/aef2f5c0f15e3be52406ac0b885e8689de6bc9f6/libkineto/src/CudaDeviceProperties.cpp#L24
  if(USE_KINETO AND KINETO_BACKEND STREQUAL "cuda")
    target_link_libraries(torch_cpu PRIVATE torch::cudart)
  endif()
  target_link_libraries(torch_cuda INTERFACE torch::cudart)
  target_link_libraries(
      torch_cuda PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,c10_cuda>)
  target_link_libraries(torch_cuda PRIVATE torch::nvtx3)

  target_include_directories(
      torch_cuda INTERFACE $<INSTALL_INTERFACE:include>)
  target_include_directories(
      torch_cuda PRIVATE ${Caffe2_GPU_INCLUDE})
  target_include_directories(
      torch_cuda SYSTEM PRIVATE ${ATen_CUDA_SYSTEM_INCLUDE})
  target_link_libraries(
      torch_cuda PRIVATE ${Caffe2_CUDA_DEPENDENCY_LIBS})

  # These public dependencies must go after the previous dependencies, as the
  # order of the libraries in the linker call matters here when statically
  # linking; libculibos and cublas must be last.
  target_link_libraries(torch_cuda PUBLIC torch_cpu_library ${Caffe2_PUBLIC_CUDA_DEPENDENCY_LIBS})
  if(USE_MSLK)
    # Link mslk to torch_cuda (only for (1) CUDA build for SM100).
    target_link_libraries(torch_cuda PRIVATE mslk)
  endif()
endif()

# ---[ XPU library.
if(USE_XPU)
  target_link_libraries(torch_xpu INTERFACE torch::xpurt)

  target_link_libraries(
      torch_xpu PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,c10_xpu>)

  target_include_directories(
      torch_xpu INTERFACE $<INSTALL_INTERFACE:include>)
  target_include_directories(
      torch_xpu PRIVATE ${Caffe2_XPU_INCLUDE})
  target_include_directories(
      torch_xpu SYSTEM PRIVATE ${ATen_XPU_SYSTEM_INCLUDE})
  target_link_libraries(
      torch_xpu PRIVATE ${Caffe2_XPU_DEPENDENCY_LIBS})
  if(TORCH_XPU_UMF_LIBRARY)
    target_link_libraries(torch_xpu PRIVATE
      LINKER:--push-state,--no-as-needed
      ${TORCH_XPU_UMF_LIBRARY}
      LINKER:--pop-state)
  endif()

  # Ensure that torch_cpu is ready before being linked by torch_xpu.
  add_dependencies(torch_xpu torch_cpu)

  target_link_libraries(torch_xpu PRIVATE torch_cpu)
endif()

# ---[ Caffe2 HIP sources.
if(USE_ROCM)
  # Add Caffe2 HIP include dirs (extended with ATen include dirs by this point).
  target_include_directories(torch_hip PRIVATE ${Caffe2_HIP_INCLUDE})

  if(BUILD_SHARED_LIBS AND UNIX AND ROCM_PATH MATCHES "[\\/]_rocm_sdk_")
    # Source-built TheRock wheels bypass manywheel repair. Add flat and
    # per-target package-relative LLVM paths so torch_hip can resolve libomp.so.
    set(_torch_hip_rocm_rpaths
      "${_rpath_portable_origin}/../../_rocm_sdk_core/lib/llvm/lib")
    file(GLOB _rocm_libomp_candidates
      "${ROCM_PATH}/lib/llvm/lib/*/libomp.so")
    foreach(_rocm_libomp IN LISTS _rocm_libomp_candidates)
      get_filename_component(_rocm_libomp_dir "${_rocm_libomp}" DIRECTORY)
      get_filename_component(_rocm_libomp_triple "${_rocm_libomp_dir}" NAME)
      list(APPEND _torch_hip_rocm_rpaths
        "${_rpath_portable_origin}/../../_rocm_sdk_core/lib/llvm/lib/${_rocm_libomp_triple}")
    endforeach()
    set_property(TARGET torch_hip APPEND PROPERTY
      INSTALL_RPATH ${_torch_hip_rocm_rpaths})
    unset(_rocm_libomp_candidates)
    unset(_rocm_libomp)
    unset(_rocm_libomp_dir)
    unset(_rocm_libomp_triple)
    unset(_torch_hip_rocm_rpaths)
  endif()

  # Since PyTorch files contain HIP headers, these flags are required for the necessary definitions to be added.
  target_compile_options(torch_hip PRIVATE ${HIP_CXX_FLAGS})

  target_link_libraries(
      torch_hip PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,c10_hip>)

  # TODO: Cut this over to ATEN_HIP_FILES_GEN_LIB.  At the moment, we
  # only generate CUDA files
  # NB: This dependency must be PRIVATE, because we don't install
  # ATEN_CUDA_FILES_GEN_LIB (it's a synthetic target just to get the
  # correct dependency from generated files.)
  target_link_libraries(torch_hip PRIVATE ATEN_CUDA_FILES_GEN_LIB)
  target_link_libraries(torch_hip PUBLIC torch_cpu_library ${Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS})
  target_link_libraries(torch_hip PRIVATE ${Caffe2_HIP_DEPENDENCY_LIBS})

  if(TARGET ck_sdpa)
    target_link_libraries(torch_hip PRIVATE ck_sdpa)
  endif()

  if(TARGET ck_gemm)
    target_link_libraries(torch_hip PRIVATE ck_gemm)
  endif()

  if(UNIX AND NOT APPLE)
    target_link_options(torch_hip PRIVATE
      "LINKER:--exclude-libs,libck_sdpa.a"
      "LINKER:--exclude-libs,libck_gemm.a")
  endif()

  if(USE_MSLK)
    if(USE_ROCM)
      target_link_libraries(torch_hip PRIVATE mslk)
      if(UNIX AND NOT APPLE)
        target_link_options(torch_hip PRIVATE
          "LINKER:--exclude-libs,libmslk.a")
      endif()
    endif()
  endif()
  # Since PyTorch files contain HIP headers, this is also needed to capture the includes.
  # ROCM_INCLUDE_DIRS is defined in LoadHIP.cmake and added as SYSTEM includes in cmake/Dependencies.cmake
  target_include_directories(torch_hip PRIVATE ${Caffe2_HIP_INCLUDE})
  target_include_directories(torch_hip INTERFACE $<INSTALL_INTERFACE:include>)
endif()

# The vec tests compare vectorized code and scalar references compiled in the
# same file, often from the same source (e.g. complex division): contracting
# them into FMAs differently would round them differently. This also applies
# to the vectorized code under test, which is inlined, unlike in kernels, which
# keep the compiler's default.
set_property(
  SOURCE ${TORCH_ROOT}/aten/src/ATen/test/vec_test_all_types.cpp
  APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)

# ---[ Test binaries.
if(BUILD_TEST)

  foreach(test_src ${ATen_VEC_TEST_SRCS})
    foreach(i RANGE ${NUM_CPU_CAPABILITY_NAMES})
        get_filename_component(test_name ${test_src} NAME_WE)
        list(GET CPU_CAPABILITY_NAMES ${i} CPU_CAPABILITY)
        list(GET CPU_CAPABILITY_FLAGS ${i} FLAGS)
        separate_arguments(FLAGS UNIX_COMMAND "${FLAGS}")
        # Build vec with minimal dependencies.
        add_executable(${test_name}_${CPU_CAPABILITY} "${test_src}")
        # TODO: Get rid of c10 dependency (which is only needed for the error macros)
        target_link_libraries(${test_name}_${CPU_CAPABILITY} c10 sleef gtest_main nlohmann)
        if(USE_FBGEMM)
          target_link_libraries(${test_name}_${CPU_CAPABILITY} fbgemm)
        endif()
        if(USE_ASAN)
          if(TARGET Sanitizer::address)
            target_link_libraries(${test_name}_${CPU_CAPABILITY} Sanitizer::address)
          endif()
        endif()
        if(USE_UBSAN AND TARGET Sanitizer::undefined)
          target_link_libraries(${test_name}_${CPU_CAPABILITY} Sanitizer::undefined)
        endif()
        if(USE_LSAN AND TARGET Sanitizer::leak)
          target_link_libraries(${test_name}_${CPU_CAPABILITY} Sanitizer::leak)
        endif()
        if(USE_TSAN AND TARGET Sanitizer::thread)
          target_link_libraries(${test_name}_${CPU_CAPABILITY} Sanitizer::thread)
        endif()
        target_include_directories(${test_name}_${CPU_CAPABILITY} PRIVATE $<INSTALL_INTERFACE:include>)
        target_include_directories(${test_name}_${CPU_CAPABILITY} PRIVATE $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>)
        target_include_directories(${test_name}_${CPU_CAPABILITY} PRIVATE ${ATen_CPU_INCLUDE})
        target_compile_definitions(${test_name}_${CPU_CAPABILITY} PRIVATE CPU_CAPABILITY=${CPU_CAPABILITY}  CPU_CAPABILITY_${CPU_CAPABILITY})
        target_compile_options(${test_name}_${CPU_CAPABILITY} PRIVATE  ${FLAGS})
        target_compile_options(${test_name}_${CPU_CAPABILITY} PRIVATE -Wno-ignored-qualifiers)
        add_test(NAME ${test_name}_${CPU_CAPABILITY} COMMAND $<TARGET_FILE:${test_name}_${CPU_CAPABILITY}>)
    endforeach()
  endforeach()

  foreach(test_src ${Caffe2_CPU_TEST_SRCS})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} "${test_src}")
    target_link_libraries(${test_name} torch_library gtest_main gtest gmock)
    target_link_libraries(${test_name} stdc++)
    target_include_directories(${test_name} PRIVATE $<INSTALL_INTERFACE:include>)
    target_include_directories(${test_name} PRIVATE $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>)
    target_include_directories(${test_name} PRIVATE ${Caffe2_CPU_INCLUDE})
    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
    if(INSTALL_TEST)
      set_target_properties(${test_name} PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}:${_rpath_portable_origin}/../lib")
      install(TARGETS ${test_name} DESTINATION test)
    endif()
  endforeach()

  if(USE_MPS)
    foreach(test_src ${Caffe2_MPS_TEST_SRCS})
      get_filename_component(test_name ${test_src} NAME_WE)
      add_executable(${test_name} "${test_src}")
      find_library(metal NAMES Metal)
      find_library(foundation NAMES Foundation)
      target_link_libraries(${test_name} torch_library gtest_main ${metal} ${foundation})
      target_include_directories(${test_name} PRIVATE $<INSTALL_INTERFACE:include>)
      target_include_directories(${test_name} PRIVATE $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>)
      target_include_directories(${test_name} PRIVATE ${Caffe2_CPU_INCLUDE})
      add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
      if(INSTALL_TEST)
        set_target_properties(${test_name} PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}:${_rpath_portable_origin}/../lib")
        install(TARGETS ${test_name} DESTINATION test)
        endif()
    endforeach()
  endif()

  if(USE_CUDA)
    foreach(test_src ${Caffe2_GPU_TEST_SRCS})
      get_filename_component(test_name ${test_src} NAME_WE)
      add_executable(${test_name} "${test_src}")
      target_link_libraries(${test_name} torch_library gtest_main ${CMAKE_DL_LIBS})
      if(USE_CUDNN AND ${test_name} MATCHES "cudnn")
        target_link_libraries(${test_name} torch::cudnn)
      endif()
      target_include_directories(${test_name} PRIVATE $<INSTALL_INTERFACE:include>)
      target_include_directories(${test_name} PRIVATE ${Caffe2_CPU_INCLUDE})
      add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
      if(INSTALL_TEST)
        set_target_properties(${test_name} PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}:${_rpath_portable_origin}/../lib")
        install(TARGETS ${test_name} DESTINATION test)
        endif()
    endforeach()
  endif()

  if(USE_XPU)
    foreach(test_src ${Caffe2_XPU_TEST_SRCS})
      get_filename_component(test_name ${test_src} NAME_WE)
      add_executable(${test_name} "${test_src}")
      torch_compile_options(${test_name})
      target_link_libraries(${test_name} torch_library gtest_main)
      target_include_directories(${test_name} PRIVATE $<INSTALL_INTERFACE:include>)
      target_include_directories(${test_name} PRIVATE ${Caffe2_CPU_INCLUDE})
      add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
      if(INSTALL_TEST)
        set_target_properties(${test_name} PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}:${_rpath_portable_origin}/../lib")
        install(TARGETS ${test_name} DESTINATION test)
      endif()
    endforeach()
  endif()

  if(USE_ROCM)
    foreach(test_src ${Caffe2_HIP_TEST_SRCS})
      get_filename_component(test_name ${test_src} NAME_WE)
      # hipify renames cuda_foo_test to hip_foo_test; keep the CUDA binary
      # name so ROCm and CUDA C++ test reports line up.
      string(REGEX REPLACE "^hip_" "cuda_" test_name ${test_name})
      if(test_src MATCHES "^.*\.hip$")
        set_source_files_properties(${test_src} PROPERTIES LANGUAGE HIP)
        add_executable(${test_name} "${test_src}")
        set_target_properties(${test_name} PROPERTIES
          LINKER_LANGUAGE CXX
          HIP_ARCHITECTURES "${PYTORCH_ROCM_ARCH}")
      else()
        add_executable(${test_name} "${test_src}")
      endif()
      target_link_libraries(${test_name} torch_library gtest_main)
      target_include_directories(${test_name} PRIVATE $<INSTALL_INTERFACE:include>)
      target_include_directories(${test_name} PRIVATE ${Caffe2_CPU_INCLUDE} ${Caffe2_HIP_INCLUDE})
      target_compile_options(${test_name} PRIVATE ${HIP_CXX_FLAGS})
      add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
      if(INSTALL_TEST)
        set_target_properties(${test_name} PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}:${_rpath_portable_origin}/../lib")
        install(TARGETS ${test_name} DESTINATION test)
      endif()
    endforeach()
  endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # CUTLASS defines unused host helpers in generated kernels. Keep the warning,
  # but do not promote this third-party diagnostic to an error.
  foreach(tmp ${MEM_EFF_ATTENTION_CUDA_SOURCES})
    if(tmp MATCHES "/mem_eff_attention/kernels/")
      FILE(RELATIVE_PATH tmp_path "${PROJECT_SOURCE_DIR}" "${tmp}")
      SET(tmp_path "../${tmp_path}")
      set_source_files_properties(
        ${tmp_path} PROPERTIES COMPILE_OPTIONS "-Xcompiler=-Wno-error=unused-function")
    endif()
  endforeach()
endif()
