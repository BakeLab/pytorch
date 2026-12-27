cmake_minimum_required(VERSION 4.4 FATAL_ERROR)

project(headeronly CXX)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "The C++ standard whose features are requested to build this target.")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Main build file for torch/headeronly, except there's no build cuz this lib is header-only!

# ---[ Configure macro file.
set(C10_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS}) # used in cmake_macros.h.in
set(C10_USE_NUMA ${USE_NUMA}) # used in cmake_macros.h.in
set(C10_USE_ROCM_KERNEL_ASSERT ${USE_ROCM_KERNEL_ASSERT}) # used in cmake_macros.h.in
# Debug-only checks in the headeronly headers key off this rather than NDEBUG,
# so that an extension's own build type cannot change the body of an inline
# function libtorch also defines. used in cmake_macros.h.in
if(CMAKE_BUILD_TYPE STREQUAL "Debug" OR CMAKE_BUILD_TYPE STREQUAL "RelWithAssert")
  set(C10_ENABLE_DEBUG_CHECKS ON)
endif()
configure_file(
    ${CMAKE_CURRENT_LIST_DIR}/macros/cmake_macros.h.in
    ${CMAKE_BINARY_DIR}/torch/headeronly/macros/cmake_macros.h)

file(GLOB HEADERONLY_HEADERS CONFIGURE_DEPENDS
    core/**/*.h
    cpu/**/*.h
    cuda/*.h
    cuda/detail/*.h
    macros/*.h
    native/*.h
    native/**/*.h
    util/*.h
)

# version.h is configure_file'd into TORCH_GENERATED_SRC_DIR/headeronly (see
# caffe2/CMakeLists.txt), which points at PYTORCH_HIPIFY_TORCH_DIR on ROCm
# out-of-place hipify builds and this source directory otherwise. List it
# explicitly rather than via a CONFIGURE_DEPENDS glob: a generated file
# appearing after the glob snapshot forces a build-time regenerate that MSBuild
# reports as a failed custom build (MSB8066) on Windows multi-config generators.
if(USE_ROCM AND PYTORCH_HIPIFY_TORCH_DIR)
  set(_headeronly_version_h "${PYTORCH_HIPIFY_TORCH_DIR}/headeronly/version.h")
else()
  set(_headeronly_version_h "${CMAKE_CURRENT_LIST_DIR}/version.h")
endif()
set_source_files_properties("${_headeronly_version_h}" PROPERTIES GENERATED TRUE)
list(APPEND HEADERONLY_HEADERS "${_headeronly_version_h}")

add_library(headeronly INTERFACE ${HEADERONLY_HEADERS})

install(FILES ${CMAKE_BINARY_DIR}/torch/headeronly/macros/cmake_macros.h
        DESTINATION include/torch/headeronly/macros)
install(FILES ${CMAKE_BINARY_DIR}/torch/headeronly/core/enum_tag.h
        DESTINATION include/torch/headeronly/core)

if(NOT BUILD_LIBTORCHLESS)
  # ---[ Installation copied from c10/CMakeLists.txt
  install(TARGETS headeronly EXPORT Caffe2Targets DESTINATION lib)
endif()
