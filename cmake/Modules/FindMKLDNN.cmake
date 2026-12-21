# - Build the oneDNN GPU (SYCL) library for the XPU backend.
#
# The CPU half of this module went away with USE_MKLDNN. What remains is the
# oneDNN build that libtorch_xpu.so links against; it clones oneDNN itself and
# is built with DNNL_CPU_RUNTIME=NONE.

include(ExternalProject)

  if(USE_XPU) # Build oneDNN GPU library
    if(LINUX)
      # Linux
      # g++ is soft linked to /usr/bin/cxx, oneDNN would not treat it as an absolute path
      set(DNNL_HOST_COMPILER "g++")
      get_filename_component(SYCL_COMPILER_DIR "${SYCL_COMPILER}" DIRECTORY)
      if("${XPU_SYCL_COMPILER}" MATCHES "icx")
        find_program(DNNL_C_COMPILER icx
          PATHS "${SYCL_COMPILER_DIR}" NO_DEFAULT_PATH REQUIRED)
        find_program(SYCL_CXX_DRIVER icpx
          PATHS "${SYCL_COMPILER_DIR}" NO_DEFAULT_PATH REQUIRED)
      elseif("${XPU_SYCL_COMPILER}" MATCHES "dpclang")
        find_program(DNNL_C_COMPILER dpclang
          PATHS "${SYCL_COMPILER_DIR}" NO_DEFAULT_PATH REQUIRED)
        set(SYCL_CXX_DRIVER "${SYCL_COMPILER}")
      else()
        message(FATAL_ERROR "Unsupported SYCL compiler: ${XPU_SYCL_COMPILER}")
      endif()
      set(DNNL_LIB_NAME "libdnnl.a")
    else()
      MESSAGE(FATAL_ERROR "OneDNN for Intel GPU in PyTorch currently supports only Linux.
                           Detected system '${CMAKE_SYSTEM_NAME}' is not supported.")
    endif()

    if(XPU_MKLDNN_DIR_PREFIX)
      set(_xpu_mkldnn_prefix "${XPU_MKLDNN_DIR_PREFIX}")
    else()
      set(_xpu_mkldnn_prefix "${CMAKE_CURRENT_BINARY_DIR}/xpu_mkldnn_proj-prefix")
    endif()
    set(_xpu_mkldnn_src_dir "${_xpu_mkldnn_prefix}/src/xpu_mkldnn_proj")
    set(_xpu_mkldnn_build_dir "${_xpu_mkldnn_prefix}/src/xpu_mkldnn_proj-build")
    set(_xpu_mkldnn_lib "${_xpu_mkldnn_build_dir}/src/${DNNL_LIB_NAME}")

    if(EXISTS "${_xpu_mkldnn_lib}"
        AND IS_DIRECTORY "${_xpu_mkldnn_src_dir}/include"
        AND IS_DIRECTORY "${_xpu_mkldnn_build_dir}/include")
      message(STATUS "Reusing existing oneDNN XPU build: ${_xpu_mkldnn_lib}")
      add_custom_target(xpu_mkldnn_proj)
      set(XPU_MKLDNN_LIBRARIES "${_xpu_mkldnn_lib}")
      set(XPU_MKLDNN_INCLUDE "${_xpu_mkldnn_src_dir}/include" "${_xpu_mkldnn_build_dir}/include")
    else()
      set(DNNL_MAKE_COMMAND "cmake" "--build" ".")
      include(ProcessorCount)
      ProcessorCount(proc_cnt)
      if((DEFINED ENV{MAX_JOBS}) AND ("$ENV{MAX_JOBS}" LESS_EQUAL ${proc_cnt}))
        list(APPEND DNNL_MAKE_COMMAND "-j" "$ENV{MAX_JOBS}")
        if(CMAKE_GENERATOR MATCHES "Make|Ninja")
          list(APPEND DNNL_MAKE_COMMAND "--" "-l" "$ENV{MAX_JOBS}")
        endif()
      endif()
      # icx and icpx are separate drivers, and neither is the compiler the x86
      # baseline was validated against, so probe each before forwarding it.
      torch_x86_arch_flag_for("${DNNL_C_COMPILER}" _dnnl_c_arch_flag)
      torch_x86_arch_flag_for("${SYCL_CXX_DRIVER}" _dnnl_cxx_arch_flag)
      ExternalProject_Add(xpu_mkldnn_proj
        GIT_REPOSITORY https://github.com/uxlfoundation/oneDNN
        GIT_TAG v3.14.2
        PREFIX "${_xpu_mkldnn_prefix}"
        BUILD_IN_SOURCE 0
        LIST_SEPARATOR ","
        CMAKE_ARGS  -DCMAKE_C_COMPILER=${DNNL_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${SYCL_CXX_DRIVER}
        "-DCMAKE_C_FLAGS:STRING=${_dnnl_c_arch_flag} -ffunction-sections -fdata-sections"
        "-DCMAKE_CXX_FLAGS:STRING=${_dnnl_cxx_arch_flag} -ffunction-sections -fdata-sections"
        -DDNNL_GPU_RUNTIME:STRING=SYCL
        -DDNNL_CPU_RUNTIME:STRING=NONE
        "-DDNNL_ENABLE_PRIMITIVE_GPU_ISA:STRING=XE2,XE3,XE3P"
        -DDNNL_BUILD_TESTS:BOOL=OFF
        -DDNNL_BUILD_EXAMPLES:BOOL=OFF
        -DONEDNN_BUILD_GRAPH:BOOL=ON
        -DDNNL_LIBRARY_TYPE:STRING=STATIC
        -DONEDNN_EXPERIMENTAL_GROUPED_MEMORY:BOOL=ON
        -DDNNL_DPCPP_HOST_COMPILER:STRING=${DNNL_HOST_COMPILER}
        -G ${CMAKE_GENERATOR}
        BUILD_COMMAND ${DNNL_MAKE_COMMAND}
        BUILD_BYPRODUCTS "${_xpu_mkldnn_build_dir}/src/${DNNL_LIB_NAME}"
        INSTALL_COMMAND ""
      )

      ExternalProject_Get_Property(xpu_mkldnn_proj SOURCE_DIR BINARY_DIR)
      set(XPU_MKLDNN_LIBRARIES ${BINARY_DIR}/src/${DNNL_LIB_NAME})
      set(XPU_MKLDNN_INCLUDE ${SOURCE_DIR}/include ${BINARY_DIR}/include)
    endif()
    # This target would be further linked to libtorch_xpu.so.
    # The libtorch_xpu.so would contain Conv&GEMM operators that depend on
    # oneDNN primitive implementations inside libdnnl.a.
    add_library(xpu_mkldnn INTERFACE)
    add_dependencies(xpu_mkldnn xpu_mkldnn_proj)
    target_link_libraries(xpu_mkldnn INTERFACE ${XPU_MKLDNN_LIBRARIES})
    target_include_directories(xpu_mkldnn INTERFACE ${XPU_MKLDNN_INCLUDE})
  endif()
