# RPATH stuff
# see https://cmake.org/Wiki/CMake_RPATH_handling
if(APPLE)
  set(CMAKE_MACOSX_RPATH ON)
  set(_rpath_portable_origin "@loader_path")
else()
  set(_rpath_portable_origin $ORIGIN)
endif(APPLE)
# Use separate rpaths during build and install phases
set(CMAKE_SKIP_BUILD_RPATH  FALSE)
# Don't use the install-rpath during the build phase
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
set(CMAKE_INSTALL_RPATH "${_rpath_portable_origin}")
# Automatically add all linked folders that are NOT in the build directory to
# the rpath (per library?)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# ---[ CUDA
if(USE_CUDA)
  # public/*.cmake uses CAFFE2_USE_*
  set(CAFFE2_USE_CUDA ${USE_CUDA})
  set(CAFFE2_USE_CUDNN ${USE_CUDNN})
  set(CAFFE2_USE_CUSPARSELT ${USE_CUSPARSELT})
  set(CAFFE2_USE_CUFILE ${USE_CUFILE})
  set(CAFFE2_USE_NVRTC ${USE_NVRTC})
  include(${CMAKE_CURRENT_LIST_DIR}/public/cuda.cmake)
  if(CAFFE2_USE_CUDA)
    # A helper variable recording the list of Caffe2 dependent libraries
    # torch::cudart is dealt with separately, due to CUDA_ADD_LIBRARY
    # design reason (it adds CUDA_LIBRARIES itself).
    set(Caffe2_PUBLIC_CUDA_DEPENDENCY_LIBS )
    # cufft is not listed here: aten/src/ATen/CMakeLists.txt adds it, with the
    # CUDA-version handling the caffe2:: wrapper lacked.
    list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS caffe2::cublas)
    if(CAFFE2_USE_CUDNN)
      if(NOT CAFFE2_USE_NVRTC)
        message(FATAL_ERROR
          "USE_CUDNN requires USE_NVRTC (required by cudnn_frontend 1.21+). "
          "Please set -DUSE_NVRTC=ON or disable cuDNN with -DUSE_CUDNN=OFF.")
      endif()
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS torch::cudnn)
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS caffe2::nvrtc_runtime)
    else()
      caffe2_update_option(USE_CUDNN OFF)
    endif()
    if(NOT CAFFE2_USE_NVRTC)
      caffe2_update_option(USE_NVRTC OFF)
    endif()
    if(CAFFE2_USE_CUSPARSELT)
      if(CUSPARSELT_VERSION VERSION_LESS 0.8.0)
        message(FATAL_ERROR "PyTorch needs cuSPARSELt-0.8.0 or above, but found ${CUSPARSELT_VERSION}. Builds are still possible with `USE_CUSPARSELT=0`")
      endif()
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS torch::cusparselt)
    else()
      caffe2_update_option(USE_CUSPARSELT OFF)
    endif()
    if(CAFFE2_USE_CUFILE)
      list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS torch::cufile)
    endif()
    find_program(SCCACHE_EXECUTABLE sccache)
    if(SCCACHE_EXECUTABLE)
      # Using RSP/--options-file renders output noncacheable by sccache
      # as they fall under `multiple input files` non-cacheable rule
      set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES 0)
      set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_LIBRARIES 0)
      set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_OBJECTS 0)
    endif()
  else()
    message(WARNING
      "Not compiling with CUDA. Suppress this warning with "
      "-DUSE_CUDA=OFF.")
    caffe2_update_option(USE_CUDA OFF)
    caffe2_update_option(USE_CUDNN OFF)
    caffe2_update_option(USE_CUSPARSELT OFF)
    caffe2_update_option(USE_NVRTC OFF)
    set(CAFFE2_USE_CUDA OFF)
    set(CAFFE2_USE_CUDNN OFF)
    set(CAFFE2_USE_CUSPARSELT OFF)
    set(CAFFE2_USE_CUFILE OFF)
    set(CAFFE2_USE_NVRTC OFF)
  endif()
endif()

# ---[ XPU
if(USE_XPU)
  include(${CMAKE_CURRENT_LIST_DIR}/public/xpu.cmake)
  if(NOT PYTORCH_FOUND_XPU)
    message(WARNING "Not compiling with XPU. Could NOT find SYCL. "
    "Suppress this warning with -DUSE_XPU=OFF.")
    caffe2_update_option(USE_XPU OFF)
  endif()
  foreach(flag ${XPU_HOST_CXX_FLAGS})
    add_definitions(${flag})
  endforeach()
  include(${CMAKE_CURRENT_LIST_DIR}/Modules/FindMKLDNN.cmake)
endif()

if(USE_ASAN OR USE_UBSAN OR USE_LSAN OR USE_TSAN)
  find_package(Sanitizer REQUIRED)
  if(USE_ASAN)
    if(TARGET Sanitizer::address)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::address)
      # torch_hip needs the sanitizer linked so HIP-side TUs participate
      # in the libstdc++ container annotations propagated via
      # Sanitizer::address (see cmake/Modules/FindSanitizer.cmake).
      if(USE_ROCM)
        list(APPEND Caffe2_HIP_DEPENDENCY_LIBS Sanitizer::address)
        # Disable jiterator under ROCm + ASAN: jiterator JITs kernels
        # through hiprtc and we haven't set up an ASAN-aware hiprtc
        # runtime. Read by the AT_USE_JITERATOR() gate in
        # aten/src/ATen/jit_macros.h.
        add_compile_definitions(AT_DISABLE_JITERATOR)
      endif()
    else()
      message(WARNING "ASAN not found. Suppress this warning with -DUSE_ASAN=OFF.")
      caffe2_update_option(USE_ASAN OFF)
    endif()
  endif()
  if(USE_UBSAN AND NOT TARGET Sanitizer::undefined)
    message(WARNING "UBSan not found. Suppress this warning with -DUSE_UBSAN=OFF.")
    caffe2_update_option(USE_UBSAN OFF)
  endif()
  if(USE_LSAN)
    if(TARGET Sanitizer::leak)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::leak)
    else()
      message(WARNING "LSAN not found. Suppress this warning with -DUSE_LSAN=OFF.")
      caffe2_update_option(USE_LSAN OFF)
    endif()
  endif()
  if(USE_TSAN)
    if(TARGET Sanitizer::thread)
      # Use global flags so that targets not linked through torch_cpu also get
      # TSan instrumentation.
      add_compile_options(-fsanitize=thread)
      add_link_options(-fsanitize=thread)
    else()
      message(WARNING "TSAN not found. Suppress this warning with -DUSE_TSAN=OFF.")
      caffe2_update_option(USE_TSAN OFF)
    endif()
  endif()
endif()

# ---[ Threads
find_package(Threads REQUIRED)
if(TARGET Threads::Threads)
  list(APPEND Caffe2_DEPENDENCY_LIBS Threads::Threads)
else()
  message(FATAL_ERROR
      "Cannot find threading library. PyTorch requires Threads to compile.")
endif()

# ---[ BLAS

set(AT_MKL_ENABLED 0)
# setting default preferred BLAS options if not already present.
set(BLAS "OpenBLAS" CACHE STRING "Selected BLAS library")
set_property(CACHE BLAS PROPERTY STRINGS "Generic;MKL;OpenBLAS;vecLib")
message(STATUS "Trying to find preferred BLAS backend of choice: " ${BLAS})
set(BLAS_CHECK_F2C 0)

if(BLAS STREQUAL "OpenBLAS")
  find_package(OpenBLAS REQUIRED)
  include_directories(SYSTEM ${OpenBLAS_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${OpenBLAS_LIB})
  set(BLAS_INFO "open")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${OpenBLAS_LIB})
  set(BLAS_CHECK_F2C 1)
elseif(BLAS STREQUAL "MKL")
  if(BLAS_SET_BY_USER)
    find_package(MKL REQUIRED)
  else()
    find_package(MKL QUIET)
  endif()
  include(${CMAKE_CURRENT_LIST_DIR}/public/mkl.cmake)
  if(MKL_FOUND)
    message(STATUS "MKL libraries: ${MKL_LIBRARIES}")
    message(STATUS "MKL include directory: ${MKL_INCLUDE_DIR}")
    message(STATUS "MKL OpenMP type: ${MKL_OPENMP_TYPE}")
    message(STATUS "MKL OpenMP library: ${MKL_OPENMP_LIBRARY}")
    include_directories(AFTER SYSTEM ${MKL_INCLUDE_DIR})
    list(APPEND Caffe2_PUBLIC_DEPENDENCY_LIBS caffe2::mkl)
    set(CAFFE2_USE_MKL ON)
    set(BLAS_INFO "mkl")
    set(BLAS_FOUND 1)
    set(BLAS_LIBRARIES ${MKL_LIBRARIES})
  else()
    message(WARNING "MKL could not be found. Building without a CPU BLAS; "
                    "set BLAS=OpenBLAS or BLAS=Generic to use one.")
    set(CAFFE2_USE_MKL OFF)
  endif()
elseif(BLAS STREQUAL "vecLib")
  find_package(vecLib REQUIRED)
  include_directories(SYSTEM ${vecLib_INCLUDE_DIR})
  list(APPEND Caffe2_DEPENDENCY_LIBS ${vecLib_LINKER_LIBS})
  set(BLAS_INFO "veclib")
  set(BLAS_FOUND 1)
  set(BLAS_LIBRARIES ${vecLib_LINKER_LIBS})
elseif(BLAS STREQUAL "Generic")
  # On Debian family, the CBLAS ABIs have been merged into libblas.so
  if("$ENV{GENERIC_BLAS_LIBRARIES}" STREQUAL "")
    set(GENERIC_BLAS "blas")
  else()
    set(GENERIC_BLAS $ENV{GENERIC_BLAS_LIBRARIES})
  endif()
  find_library(BLAS_LIBRARIES NAMES ${GENERIC_BLAS})
  message("-- Using BLAS: ${BLAS_LIBRARIES}")
  list(APPEND Caffe2_DEPENDENCY_LIBS ${BLAS_LIBRARIES})
  set(GENERIC_BLAS_FOUND TRUE)
  set(BLAS_INFO "generic")
  set(BLAS_FOUND 1)
  set(BLAS_CHECK_F2C 1)
else()
  message(FATAL_ERROR "Unrecognized BLAS option: " ${BLAS})
endif()

# Determine if blas was compiled with the f2c conventions
if(BLAS_LIBRARIES AND BLAS_CHECK_F2C)
  include(cmake/BLAS_ABI.cmake)
endif()

set(AT_MKL_SEQUENTIAL 0)
set(USE_BLAS 1)
if(NOT (GENERIC_BLAS_FOUND OR MKL_FOUND OR OpenBLAS_FOUND OR VECLIB_FOUND))
  message(WARNING "Preferred BLAS (" ${BLAS} ") cannot be found, now searching for a general BLAS library")
  # CMake's own FindBLAS, which reports neither a vendor name nor the f2c
  # calling convention, so both are settled here instead.
  find_package(BLAS)
  if(BLAS_FOUND)
    list(APPEND Caffe2_DEPENDENCY_LIBS ${BLAS_LIBRARIES})
    set(BLAS_INFO "generic")
    include(cmake/BLAS_ABI.cmake)
  else()
    set(USE_BLAS 0)
  endif()
endif()

if(MKL_FOUND)
  if("${MKL_THREADING}" STREQUAL "SEQ")
    set(AT_MKL_SEQUENTIAL 1)
  endif()
  set(AT_MKL_ENABLED 1)
endif()

# Does this BLAS provide the bf16 and fp16 GEMM entry points? OpenBLAS only
# builds them when configured with BUILD_BFLOAT16/BUILD_HALF, so probe rather
# than assume. CPUBlas.cpp calls them directly when they exist, in place of
# ATen's own kernels.
if(USE_BLAS AND BLAS_LIBRARIES)
  include(CheckFunctionExists)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
  check_function_exists("sbgemm_" BLAS_HAS_SBGEMM)
  check_function_exists("shgemm_" BLAS_HAS_SHGEMM)
  cmake_pop_check_state()
  if(BLAS_HAS_SBGEMM)
    add_compile_options(-DBLAS_HAS_SBGEMM)
  endif()
  if(BLAS_HAS_SHGEMM)
    add_compile_options(-DBLAS_HAS_SHGEMM)
  endif()
endif()

# --- [ PocketFFT
set(AT_POCKETFFT_ENABLED 0)
if(NOT AT_MKL_ENABLED)
  set(POCKETFFT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/pocketfft/")
  if(NOT EXISTS "${POCKETFFT_INCLUDE_DIR}")
    message(FATAL_ERROR "pocketfft directory not found, expected ${POCKETFFT_INCLUDE_DIR}")
  elseif(NOT EXISTS "${POCKETFFT_INCLUDE_DIR}/pocketfft_hdronly.h")
    message(FATAL_ERROR "pocketfft headers not found in ${POCKETFFT_INCLUDE_DIR}")
  endif()

  set(AT_POCKETFFT_ENABLED 1)
  message(STATUS "Using pocketfft in directory: ${POCKETFFT_INCLUDE_DIR}")
endif()

# ---[ Dependencies
set(CONFU_DEPENDENCIES_SOURCE_DIR ${PROJECT_BINARY_DIR}/confu-srcs
  CACHE PATH "Confu-style dependencies source directory")
set(CONFU_DEPENDENCIES_BINARY_DIR ${PROJECT_BINARY_DIR}/confu-deps
  CACHE PATH "Confu-style dependencies binary directory")

# ---[ Caffe2 uses cpuinfo library in the thread pool
if(NOT TARGET cpuinfo AND USE_SYSTEM_CPUINFO)
  add_library(cpuinfo SHARED IMPORTED)
  find_library(CPUINFO_LIBRARY cpuinfo)
  if(NOT CPUINFO_LIBRARY)
    message(FATAL_ERROR "Cannot find cpuinfo")
  endif()
  message("Found cpuinfo: ${CPUINFO_LIBRARY}")
  set_target_properties(cpuinfo PROPERTIES IMPORTED_LOCATION "${CPUINFO_LIBRARY}")
elseif(NOT TARGET cpuinfo)
  if(NOT DEFINED CPUINFO_SOURCE_DIR)
    set(CPUINFO_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../third_party/cpuinfo" CACHE STRING "cpuinfo source directory")
  endif()

  set(CPUINFO_BUILD_TOOLS OFF CACHE BOOL "")
  set(CPUINFO_BUILD_UNIT_TESTS OFF CACHE BOOL "")
  set(CPUINFO_BUILD_MOCK_TESTS OFF CACHE BOOL "")
  set(CPUINFO_BUILD_BENCHMARKS OFF CACHE BOOL "")
  set(CPUINFO_LIBRARY_TYPE "static" CACHE STRING "")
  set(CPUINFO_LOG_LEVEL "error" CACHE STRING "")
  add_subdirectory(
    "${CPUINFO_SOURCE_DIR}"
    "${CONFU_DEPENDENCIES_BINARY_DIR}/cpuinfo")
  # We build static version of cpuinfo but link
  # them into a shared library for Caffe2, so they need PIC.
  set_property(TARGET cpuinfo PROPERTY POSITION_INDEPENDENT_CODE ON)
endif()





# ---[ Googletest and benchmark
if(BUILD_TEST)
  # Preserve build options.
  set(TEMP_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})

  # We will build gtest as static libs and embed it directly into the binary.
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libs" FORCE)

  # For gtest, we will simply embed it into our test binaries, so we won't
  # need to install it.
  set(INSTALL_GTEST OFF CACHE BOOL "Install gtest." FORCE)
  set(BUILD_GMOCK ON CACHE BOOL "Build gmock." FORCE)

  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/googletest)

  # We will not need to test benchmark lib itself.
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "Disable benchmark testing as we don't need it.")
  # We will not need to install benchmark since we link it statically.
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "Disable benchmark install to avoid overwriting vendor install.")
  if(NOT USE_SYSTEM_BENCHMARK)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/benchmark)
    # Clang 22+ classifies __COUNTER__ in preprocessor conditions as a C2y
    # extension. benchmark enables -Werror so this becomes fatal. Suppress
    # only that warning on affected compilers without touching the submodule.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "22.0")
      if(TARGET benchmark)
        target_compile_options(benchmark PRIVATE -Wno-c2y-extensions)
      endif()
      if(TARGET benchmark_main)
        target_compile_options(benchmark_main PRIVATE -Wno-c2y-extensions)
      endif()
    endif()
  else()
    add_library(benchmark SHARED IMPORTED)
    find_library(BENCHMARK_LIBRARY benchmark)
    if(NOT BENCHMARK_LIBRARY)
      message(FATAL_ERROR "Cannot find google benchmark library")
    endif()
    message("-- Found benchmark: ${BENCHMARK_LIBRARY}")
    set_property(TARGET benchmark PROPERTY IMPORTED_LOCATION ${BENCHMARK_LIBRARY})
  endif()

  # Recover build options.
  set(BUILD_SHARED_LIBS ${TEMP_BUILD_SHARED_LIBS} CACHE BOOL "Build shared libs" FORCE)
endif()

# ---[ FBGEMM
if(USE_FBGEMM)
  set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party")
  if(NOT DEFINED FBGEMM_SOURCE_DIR)
    set(FBGEMM_SOURCE_DIR "${CAFFE2_THIRD_PARTY_ROOT}/fbgemm" CACHE STRING "FBGEMM source directory")
  endif()
  if(USE_FBGEMM AND NOT TARGET fbgemm)
    set(FBGEMM_BUILD_TESTS OFF CACHE BOOL "")
    set(FBGEMM_BUILD_BENCHMARKS OFF CACHE BOOL "")
    set(FBGEMM_LIBRARY_TYPE "static" CACHE STRING "")

    apply_third_party_patches(
        "${CAFFE2_THIRD_PARTY_ROOT}/fbgemm_patches" "${FBGEMM_SOURCE_DIR}" FBGEMM)

    add_subdirectory("${FBGEMM_SOURCE_DIR}")

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      target_compile_options_if_supported(asmjit -Wno-extra-semi)
      target_compile_options_if_supported(fbgemm -Wno-extra-semi)
    endif()
    target_compile_options_if_supported(asmjit -Wno-unused-but-set-variable)
    target_compile_options_if_supported(asmjit -Wno-unused-variable)

    # fbgemm passes "/arch:AVX512 /arch:AVX2" to fbgemm_avx512, and clang-cl
    # honors the last /arch. Its AVX512 kernels also use AVX512-BF16, which
    # clang-cl's /arch:AVX512 doesn't enable. MSVC accepts the intrinsics as is.
    if(MSVC AND TARGET fbgemm_avx512)
      get_target_property(FBGEMM_AVX512_OPTIONS fbgemm_avx512 COMPILE_OPTIONS)
      list(REMOVE_ITEM FBGEMM_AVX512_OPTIONS ${CXX_AVX2_FLAGS})
      set_property(TARGET fbgemm_avx512 PROPERTY COMPILE_OPTIONS ${FBGEMM_AVX512_OPTIONS})
      if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(fbgemm_avx512 PRIVATE -mavx512bf16)
      endif()
    endif()

    # fbgemm's cpp_library() gives source-less aggregate targets (like fbgemm
    # itself) a placeholder .cc named via STRING(RANDOM) and rewritten with
    # file(WRITE) on every configure. Since we reconfigure on every build, that
    # placeholder is a perpetually-dirty torch_cpu dependency and forces a full
    # relink of libtorch_cpu.so and everything downstream. Swap in a stable one.
    get_target_property(FBGEMM_SRCS fbgemm SOURCES)
    if(FBGEMM_SRCS MATCHES "gen_placeholder_")
      set(FBGEMM_STABLE_PLACEHOLDER "${CMAKE_BINARY_DIR}/fbgemm_placeholder.cc")
      file(GENERATE OUTPUT "${FBGEMM_STABLE_PLACEHOLDER}" CONTENT "")
      list(FILTER FBGEMM_SRCS EXCLUDE REGEX "gen_placeholder_")
      list(APPEND FBGEMM_SRCS "${FBGEMM_STABLE_PLACEHOLDER}")
      set_property(TARGET fbgemm PROPERTY SOURCES ${FBGEMM_SRCS})
    endif()
  endif()
  if(USE_FBGEMM)
    list(APPEND Caffe2_DEPENDENCY_LIBS fbgemm)
  endif()
endif()

if(USE_FBGEMM)
  caffe2_update_option(USE_FBGEMM ON)
else()
  caffe2_update_option(USE_FBGEMM OFF)
endif()

# ---[ NUMA
if(USE_NUMA)
  if(LINUX)
    find_package(Numa)
    if(NOT NUMA_FOUND)
      message(WARNING "Not compiling with NUMA. Suppress this warning with -DUSE_NUMA=OFF")
      caffe2_update_option(USE_NUMA OFF)
    endif()
  else()
    message(WARNING "NUMA is currently only supported under Linux.")
    caffe2_update_option(USE_NUMA OFF)
  endif()
endif()


# ---[ Python Interpreter
# If not given a Python installation, then use the current active Python
if(NOT Python_EXECUTABLE)
  execute_process(
    COMMAND "which" "python3" RESULT_VARIABLE _exitcode OUTPUT_VARIABLE _py_exe)
  if(${_exitcode} EQUAL 0)
    string(STRIP ${_py_exe} Python_EXECUTABLE)
    message(STATUS "Setting Python to ${Python_EXECUTABLE}")
  endif()
endif()


if(BUILD_PYTHON)

  set(PYTHON_COMPONENTS Development.Module)
  if(USE_NUMPY)
    list(APPEND PYTHON_COMPONENTS NumPy)
  endif()
  find_package(Python COMPONENTS Interpreter OPTIONAL_COMPONENTS ${PYTHON_COMPONENTS})
else()
  find_package(Python COMPONENTS Interpreter)
endif()

if(NOT Python_Interpreter_FOUND)
  message(FATAL_ERROR "Python3 could not be found.")
endif()

if(${Python_VERSION} VERSION_LESS 3.11)
  message(FATAL_ERROR
    "Found Python libraries version ${Python_VERSION}. Python < 3.11 is no longer supported by PyTorch.")
endif()

# ---[ Python + Numpy
if(BUILD_PYTHON)
  if(Python_Development.Module_FOUND)
    if(USE_NUMPY)
      if(NOT Python_NumPy_FOUND)
        message(WARNING "NumPy could not be found. Not building with NumPy. Suppress this warning with -DUSE_NUMPY=OFF")
        caffe2_update_option(USE_NUMPY OFF)
      else()
        caffe2_update_option(USE_NUMPY ON)
      endif()
    endif()
    # When cross-compiling, FindPython does not run the interpreter to determine
    # Python_SOABI unless CMAKE_CROSSCOMPILING_EMULATOR is set (policy CMP0190),
    # so it is left empty. Python_add_library with WITH_SOABI would then emit
    # extension modules without a platform suffix -- an untagged _C.so that the
    # target interpreter will not import. A cross-python setup provides a
    # directly runnable interpreter that reports the target's config, so when
    # SOABI is empty, query it from the interpreter and set Python_SOABI once,
    # for every downstream WITH_SOABI consumer.
    #
    # Only fill an *empty* value: a non-empty Python_SOABI is authoritative. With
    # an emulator FindPython ran the target interpreter to compute it, and this
    # bare invocation would run the wrong interpreter (or fail to exec the target
    # binary), so we must not second-guess it.
    if(CMAKE_CROSSCOMPILING AND NOT Python_SOABI)
      execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
                "import sysconfig; print(sysconfig.get_config_var('SOABI') or '')"
        OUTPUT_VARIABLE _python_target_soabi
        OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(_python_target_soabi)
        message(WARNING
          "FindPython left Python_SOABI empty while cross-compiling (it does not run "
          "the interpreter without CMAKE_CROSSCOMPILING_EMULATOR); setting it from the "
          "target interpreter's SOABI '${_python_target_soabi}' so Python extension "
          "modules get a valid suffix.")
        set(Python_SOABI "${_python_target_soabi}")
      endif()
    endif()
  else()
    message(WARNING "Python dependencies not met. Not compiling with python. Suppress this warning with -DBUILD_PYTHON=OFF")
    caffe2_update_option(BUILD_PYTHON OFF)
  endif()
endif()

# ---[ pybind11
if(USE_SYSTEM_PYBIND11)
  find_package(pybind11 CONFIG)
  if(NOT pybind11_FOUND)
    find_package(pybind11)
  endif()
  if(NOT pybind11_FOUND)
    message(FATAL "Cannot find system pybind11")
  endif()
else()
    message(STATUS "Using third_party/pybind11.")
    set(pybind11_INCLUDE_DIRS ${CMAKE_CURRENT_LIST_DIR}/../third_party/pybind11/include)
    install(DIRECTORY ${pybind11_INCLUDE_DIRS}
            DESTINATION ${CMAKE_INSTALL_PREFIX}
            FILES_MATCHING PATTERN "*.h")
endif()
message(STATUS "pybind11 include dirs: " "${pybind11_INCLUDE_DIRS}")
add_library(pybind::pybind11 INTERFACE IMPORTED)
target_include_directories(pybind::pybind11 SYSTEM INTERFACE ${pybind11_INCLUDE_DIRS})
target_link_libraries(pybind::pybind11 INTERFACE Python::Module)

# ---[ OpenMP
if(USE_OPENMP AND NOT TARGET caffe2::openmp)
  # The macOS wheel build stages a libomp under OMP_PREFIX; that is where
  # find_package expects to be pointed.
  if(NOT OpenMP_ROOT AND NOT "$ENV{OMP_PREFIX}" STREQUAL "")
    set(OpenMP_ROOT "$ENV{OMP_PREFIX}")
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_FOUND)
    message(STATUS "Adding OpenMP CXX_FLAGS: " ${OpenMP_CXX_FLAGS})
    if(APPLE AND USE_MPS)
      string(APPEND CMAKE_OBJCXX_FLAGS " ${OpenMP_CXX_FLAGS}")
    endif()
    if(OpenMP_CXX_LIBRARIES)
      message(STATUS "Will link against OpenMP libraries: ${OpenMP_CXX_LIBRARIES}")
    endif()
    add_library(caffe2::openmp INTERFACE IMPORTED)
    target_link_libraries(caffe2::openmp INTERFACE OpenMP::OpenMP_CXX)
    list(APPEND Caffe2_DEPENDENCY_LIBS caffe2::openmp)
  else()
    message(WARNING "Not compiling with OpenMP. Suppress this warning with -DUSE_OPENMP=OFF")
    caffe2_update_option(USE_OPENMP OFF)
  endif()

  # No guard here against a BLAS that carries GNU's OpenMP. The vendored
  # FindOpenMP used to decline libomp when OpenBLAS had brought libgomp in
  # (gh-147725), reading an ldd of the BLAS library, and dropping that module
  # dropped the guard with it. It is not missed: ldd reports what the loader
  # maps, not what it binds, and libomp implements the GOMP ABI down to the
  # GOMP_1.0..5.0 version nodes. Both libraries are direct dependencies of
  # libtorch_cpu.so while libgomp arrives one level down through OpenBLAS, so
  # the breadth-first scope reaches libomp first and OpenBLAS's GOMP_parallel
  # and GOMP_task bind there, versioned references and all -- confirmed with
  # LD_DEBUG=bindings. libgomp stays mapped and idle. What would actually
  # break this is libtorch_cpu.so no longer linking an OpenMP runtime of its
  # own, which is a different thing to check and cannot be checked here.
endif()



# ---[ cuDNN
if(USE_CUDNN)
  if(CUDNN_VERSION VERSION_LESS 9.25)
    message(FATAL_ERROR "PyTorch needs CuDNN-9.25 or above, but found ${CUDNN_VERSION}. Builds are still possible with `USE_CUDNN=0`")
  endif()
  set(CUDNN_FRONTEND_INCLUDE_DIR ${CMAKE_CURRENT_LIST_DIR}/../third_party/cudnn_frontend/include)
  target_include_directories(torch::cudnn INTERFACE ${CUDNN_FRONTEND_INCLUDE_DIR})
endif()

# ---[ nvtx
find_path(nvtx3_dir NAMES nvtx3 PATHS "${PROJECT_SOURCE_DIR}/third_party/NVTX/c/include" NO_DEFAULT_PATH)
find_package_handle_standard_args(nvtx3 DEFAULT_MSG nvtx3_dir)
if(NOT nvtx3_FOUND)
  # The old CUDA::nvToolsExt fallback is gone: libnvToolsExt was removed from
  # the toolkit in CUDA 12, and NVTX3 is header-only and vendored.
  message(FATAL_ERROR "Cannot find NVTX3; run git submodule update --init "
                      "third_party/NVTX")
endif()
add_library(torch::nvtx3 INTERFACE IMPORTED)
target_include_directories(torch::nvtx3 INTERFACE "${nvtx3_dir}")


# ---[ HIP
if(USE_ROCM)
  include(${CMAKE_CURRENT_LIST_DIR}/public/LoadHIP.cmake)
  if(PYTORCH_FOUND_HIP)
    message(INFO "Compiling with HIP for AMD.")
    caffe2_update_option(USE_ROCM ON)

    if(USE_NCCL AND NOT USE_SYSTEM_NCCL)
      message(INFO "Forcing USE_SYSTEM_NCCL to ON since it's required by using RCCL")
      caffe2_update_option(USE_SYSTEM_NCCL ON)
    endif()

    # HIP_CXX_FLAGS: applied to targets via target_compile_options (definitions, warnings).
    # These are used for both HIP device code and C++ code that needs HIP defines.
    string(APPEND CMAKE_HIP_FLAGS " -fPIC")
    list(APPEND HIP_CXX_FLAGS ${PYTORCH_HIP_LIBSTDCXX_COMPAT_FLAGS})
    list(APPEND HIP_CXX_FLAGS -D__HIP_PLATFORM_AMD__=1)
    list(APPEND HIP_CXX_FLAGS -DCUDA_HAS_FP16=1)
    list(APPEND HIP_CXX_FLAGS -DUSE_ROCM)
    list(APPEND HIP_CXX_FLAGS -D__HIP_NO_HALF_OPERATORS__=1)
    list(APPEND HIP_CXX_FLAGS -D__HIP_NO_HALF_CONVERSIONS__=1)
    list(APPEND HIP_CXX_FLAGS -DTORCH_HIP_VERSION=${TORCH_HIP_VERSION})
    list(APPEND HIP_CXX_FLAGS -DROCM_VERSION=${ROCM_VERSION_DEV_INT})
    list(APPEND HIP_CXX_FLAGS -Wno-shift-count-negative)
    list(APPEND HIP_CXX_FLAGS -Wno-shift-count-overflow)
    list(APPEND HIP_CXX_FLAGS -DCAFFE2_USE_MIOPEN)
    list(APPEND HIP_CXX_FLAGS -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP)
    list(APPEND HIP_CXX_FLAGS -DHIPBLAS_V2)
    list(APPEND HIP_CXX_FLAGS -DHIP_ENABLE_WARP_SYNC_BUILTINS)
    if(USE_ROCM_CK_GEMM)
      list(APPEND HIP_CXX_FLAGS -DUSE_ROCM_CK_GEMM)
    endif()
    # add_compile_definitions(AT_DISABLE_JITERATOR) above doesn't reliably
    # propagate to HIP TUs; mirror the pattern used for USE_ROCM and
    # add it explicitly so the AT_USE_JITERATOR() gate in
    # aten/src/ATen/jit_macros.h fires under hipified .cu/.cuh TUs.
    if(USE_ASAN)
      list(APPEND HIP_CXX_FLAGS -DAT_DISABLE_JITERATOR)
    endif()
    # CMAKE_HIP_FLAGS: flags passed to the HIP compiler for device code.
    # Architecture is handled by CMAKE_HIP_ARCHITECTURES (set in LoadHIP.cmake).
    string(APPEND CMAKE_HIP_FLAGS " --offload-compress")
    # Pass device library path for theRock nightly builds
    if(DEFINED ENV{HIP_DEVICE_LIB_PATH})
      file(TO_CMAKE_PATH "$ENV{HIP_DEVICE_LIB_PATH}" _hip_device_lib_path)
      string(APPEND CMAKE_HIP_FLAGS " --rocm-device-lib-path=${_hip_device_lib_path}")
    elseif(EXISTS "${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
      file(TO_CMAKE_PATH "${ROCM_PATH}/lib/llvm/amdgcn/bitcode" _rocm_device_lib_path)
      string(APPEND CMAKE_HIP_FLAGS " --rocm-device-lib-path=${_rocm_device_lib_path}")
    endif()
    if(CMAKE_BUILD_TYPE MATCHES Debug)
       list(APPEND HIP_CXX_FLAGS -g2)
       list(APPEND HIP_CXX_FLAGS -O0)
       string(APPEND CMAKE_HIP_FLAGS " -fdebug-info-for-profiling")
    endif(CMAKE_BUILD_TYPE MATCHES Debug)

    # Get EnVar 'USE_LAYERNORM_FAST_RECIPROCAL' (or default to on).
    if(DEFINED ENV{USE_LAYERNORM_FAST_RECIPROCAL})
      set(USE_LAYERNORM_FAST_RECIPROCAL $ENV{USE_LAYERNORM_FAST_RECIPROCAL})
    else()
      set(USE_LAYERNORM_FAST_RECIPROCAL ON)
    endif()

    if(USE_LAYERNORM_FAST_RECIPROCAL)
      add_compile_definitions(USE_LAYERNORM_FAST_RECIPROCAL)
    endif()

    # needed for compat with newer versions of hip-clang that introduced C++20 mangling rules
    string(APPEND CMAKE_HIP_FLAGS " -fclang-abi-compat=17")
    # Use host linker instead of device linker (no relocatable device code by default)
    string(APPEND CMAKE_HIP_FLAGS " -fno-gpu-rdc")

    set(Caffe2_HIP_INCLUDE
       $<INSTALL_INTERFACE:include> ${Caffe2_HIP_INCLUDE})

    set(Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS
      hip::host libhipcxx::libhipcxx)
    list(APPEND Caffe2_HIP_DEPENDENCY_LIBS
      MIOpen roc::rocblas roc::hipblaslt)

    # intra_node_comm.cpp is the only consumer, and -Wl,--no-as-needed would
    # stamp the DT_NEEDED on even when it is not built.
    if(USE_DISTRIBUTED AND ROCM_VERSION_DEV VERSION_GREATER_EQUAL "7.14.0" AND amd_smi_FOUND)
      list(APPEND Caffe2_HIP_DEPENDENCY_LIBS amd_smi)
    endif()

    # Math libraries
    list(APPEND Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS
      roc::hipblas hip::hipfft roc::hipsparse roc::hipsolver roc::rocsolver)
    # hipsparselt is an optional component that will eventually be enabled by default.
    if(hipsparselt_FOUND AND USE_HIPSPARSELT)
      list(APPEND Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS
        roc::hipsparselt
      )
    endif()
    set(CAFFE2_USE_HIPSPARSELT OFF)
    if(hipsparselt_FOUND AND USE_HIPSPARSELT)
      set(CAFFE2_USE_HIPSPARSELT ON)
    elseif(USE_HIPSPARSELT)
      caffe2_update_option(USE_HIPSPARSELT OFF)
    endif()

    # ---[ Kernel asserts
    # Kernel asserts is disabled for ROCm by default.
    # It can be turned on by turning on the env USE_ROCM_KERNEL_ASSERT to the build system.
    if(USE_ROCM_KERNEL_ASSERT)
      message(STATUS "Enabling Kernel Assert for ROCm")
    else()
      message(STATUS "Disabling Kernel Assert for ROCm")
    endif()

  else()
    caffe2_update_option(USE_ROCM OFF)
    caffe2_update_option(USE_HIPSPARSELT OFF)
    set(CAFFE2_USE_HIPSPARSELT OFF)
  endif()

  # Add ROCm includes as SYSTEM includes (lower priority than regular includes).
  # This ensures third_party vendored headers take precedence over ROCm headers.
  if(USE_ROCM AND ROCM_INCLUDE_DIRS)
    include_directories(SYSTEM ${ROCM_INCLUDE_DIRS})
  endif()
endif()

# ---[ NCCL
if(USE_NCCL)
  if(NOT (USE_CUDA OR USE_ROCM))
    message(WARNING
        "Not using CUDA/ROCM, so disabling USE_NCCL. Suppress this warning with "
        "-DUSE_NCCL=OFF.")
    caffe2_update_option(USE_NCCL OFF)
  elseif(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(WARNING "NCCL is currently only supported under Linux.")
    caffe2_update_option(USE_NCCL OFF)
  elseif(USE_CUDA)
    include(${CMAKE_CURRENT_LIST_DIR}/External/nccl.cmake)
    list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS __caffe2_nccl)
  elseif(USE_ROCM)
    include(${CMAKE_CURRENT_LIST_DIR}/External/rccl.cmake)
    list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS __caffe2_nccl)
  endif()
endif()

# ---[ NCCL EP
# Defines the __caffe2_nccl_ep interface target (libnccl_ep + headers). It is
# NOT added to Caffe2_CUDA_DEPENDENCY_LIBS: the EP code lives in its own optional
# extension (torch._nccl_ep, see torch/CMakeLists.txt), which links it, so
# libtorch_cuda does not depend on libnccl_ep and torch imports without nccl-extensions.
if(USE_NCCL_EP)
  if(NOT (USE_NCCL AND USE_CUDA))
    caffe2_update_option(USE_NCCL_EP OFF)
  else()
    if(USE_SYSTEM_NCCL)
      file(READ "${NCCL_INCLUDE_DIRS}/nccl.h" __nccl_ep_version_file)
    else()
      file(READ "${PROJECT_SOURCE_DIR}/third_party/nccl/makefiles/version.mk" __nccl_ep_version_file)
    endif()
    set(__nccl_ep_version "")
    foreach(__component MAJOR MINOR PATCH)
      if(__nccl_ep_version_file MATCHES "NCCL_${__component}[ \t]+(:=[ \t]*)?([0-9]+)")
        list(APPEND __nccl_ep_version "${CMAKE_MATCH_2}")
      endif()
    endforeach()
    list(LENGTH __nccl_ep_version __nccl_ep_version_parts)
    list(JOIN __nccl_ep_version "." __nccl_ep_version)
    if(NOT __nccl_ep_version_parts EQUAL 3)
      message(WARNING "Cannot determine NCCL version, so disabling USE_NCCL_EP.")
      caffe2_update_option(USE_NCCL_EP OFF)
    elseif(__nccl_ep_version VERSION_LESS "2.30.4")
      message(STATUS "NCCL EP requires NCCL 2.30.4 or newer; found ${__nccl_ep_version}. Disabling USE_NCCL_EP.")
      caffe2_update_option(USE_NCCL_EP OFF)
    else()
      message(STATUS "USE_NCCL_EP is ON")
      include(${CMAKE_CURRENT_LIST_DIR}/External/nccl_ep.cmake)
    endif()
  endif()
endif()

# ---[ XCCL
if(USE_XCCL)
  if(NOT USE_XPU)
    message(WARNING "Not using XPU, so disabling USE_XCCL. Suppress this warning with -DUSE_XCCL=OFF.")
    caffe2_update_option(USE_XCCL OFF)
  endif()
endif()

# nlohmann-json and concurrentqueue are header-only. nlohmann is also needed by
# the GPU libraries: c10d's flight recorder is compiled into each of them.
list(APPEND Caffe2_DEPENDENCY_LIBS nlohmann)
list(APPEND Caffe2_DEPENDENCY_LIBS moodycamel)
list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS nlohmann)
list(APPEND Caffe2_HIP_DEPENDENCY_LIBS nlohmann)
list(APPEND Caffe2_XPU_DEPENDENCY_LIBS nlohmann)

# TCPStore has no non-libuv backend. Binary builds use a pinned static libuv so
# the wheel does not depend on a system libuv DSO.
if(USE_DISTRIBUTED)
  if(USE_BUNDLED_LIBUV)
    include(FetchContent)
    set(LIBUV_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(LIBUV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LIBUV_BUILD_BENCH OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
      libuv
      URL https://dist.libuv.org/dist/v1.49.2/libuv-v1.49.2.tar.gz
      URL_HASH SHA256=8c10706bd2cf129045c42b94799a92df9aaa75d05f07e99cf083507239bae5a8
      DOWNLOAD_EXTRACT_TIMESTAMP FALSE)
    set(_pytorch_build_shared_libs ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_MakeAvailable(libuv)
    set(BUILD_SHARED_LIBS ${_pytorch_build_shared_libs})
    unset(_pytorch_build_shared_libs)
    set_target_properties(
      uv_a PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      C_VISIBILITY_PRESET hidden)
    target_compile_definitions(uv_a PRIVATE "UV_EXTERN=")
    target_link_options(
      uv_a INTERFACE
      "$<$<PLATFORM_ID:Linux>:LINKER:--exclude-libs,libuv.a>")
    target_include_directories(
      uv_a SYSTEM INTERFACE $<BUILD_INTERFACE:${libuv_SOURCE_DIR}/include>)
    list(APPEND Caffe2_DEPENDENCY_LIBS uv_a)
  else()
    find_path(libuv_INCLUDE_DIR NAMES uv.h HINTS $ENV{libuv_ROOT}/include)
    find_library(libuv_LIBRARY NAMES uv libuv HINTS $ENV{libuv_ROOT}/lib)
    if(NOT libuv_INCLUDE_DIR OR NOT libuv_LIBRARY)
      message(FATAL_ERROR "libuv not found; TCPStore has no other backend. "
                          "Install libuv, enable USE_BUNDLED_LIBUV, or build "
                          "with USE_DISTRIBUTED=0.")
    endif()
    include_directories(SYSTEM ${libuv_INCLUDE_DIR})
    list(APPEND Caffe2_DEPENDENCY_LIBS ${libuv_LIBRARY})
  endif()
  add_compile_definitions(TORCH_USE_LIBUV)
endif()

if(USE_CUDA AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # NVCC inserts whitespace into literal operators, triggering a spurious Clang warning.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-deprecated-literal-operator")
endif()

if(USE_GLOO)
  if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(WARNING "Gloo can only be used on 64-bit systems.")
    caffe2_update_option(USE_GLOO OFF)
  else()
    # Don't install gloo
    set(GLOO_INSTALL OFF CACHE BOOL "" FORCE)
    set(GLOO_STATIC_OR_SHARED STATIC CACHE STRING "" FORCE)

    if(USE_GLOO_IBVERBS)
      set(USE_IBVERBS ON)
    endif()

    # Build BFloat16 cuda kernels
    set(GLOO_USE_TORCH_DTYPES 1)
    set(GLOO_TORCH_DIR
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/aten/src
      ${CMAKE_BINARY_DIR})

    # Temporarily override variables to avoid building Gloo tests/benchmarks
    set(__BUILD_TEST ${BUILD_TEST})
    set(__BUILD_BENCHMARK ${BUILD_BENCHMARK})
    set(BUILD_TEST OFF)
    set(BUILD_BENCHMARK OFF)
    if(USE_ROCM)
      set(ENV{GLOO_ROCM_ARCH} "${PYTORCH_ROCM_ARCH}")
    endif()
    if(NOT USE_SYSTEM_GLOO)
      set(GLOO_USE_CUDA_TOOLKIT ON CACHE BOOL "" FORCE)

      # Disable NCCL/RCCL since we don't use Gloo+NCCL, make sure to re-enable it!
      # gloo's own CUDA support goes with them: its only entry point here was an
      # allreduce that needs transport::Device::hasGPUDirect(), which only the
      # ibverbs transport ever returns true for and only with nv_peer_mem
      # loaded. CUDA collectives go through NCCL, and gloo stages CUDA tensors
      # through host memory.
      set(USE_NCCL_SAVED ${USE_NCCL})
      set(USE_RCCL_SAVED ${USE_RCCL})
      set(USE_CUDA_SAVED ${USE_CUDA})
      set(USE_NCCL OFF)
      set(USE_RCCL OFF)
      set(USE_CUDA OFF)
      apply_third_party_patches(
          "${CAFFE2_THIRD_PARTY_ROOT}/gloo_patches"
          "${CMAKE_CURRENT_LIST_DIR}/../third_party/gloo" gloo)
      add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../third_party/gloo)
      set(USE_NCCL ${USE_NCCL_SAVED})
      set(USE_RCCL ${USE_RCCL_SAVED})
      set(USE_CUDA ${USE_CUDA_SAVED})

    else()
      find_package(Gloo)
      if(NOT Gloo_FOUND)
        message(FATAL_ERROR "Cannot find gloo")
      endif()
      message("Found gloo: ${Gloo_NATIVE_LIBRARY}, hip lib: ${Gloo_HIP_LIBRARY}")
      message("Found gloo include directories: ${Gloo_INCLUDE_DIRS}")

      # Validate that the system-installed gloo was built with the GPU flavor
      # PyTorch is requesting. A mismatch (e.g. a CUDA-only gloo used in a
      # ROCm build) causes cryptic compile errors deep in the build; catch it
      # here with a clear message instead.
      set(_gloo_config_h "${Gloo_INCLUDE_DIRS}/gloo/config.h")
      if(EXISTS "${_gloo_config_h}")
        file(READ "${_gloo_config_h}" _gloo_config_contents)
        if(USE_ROCM)
          string(REGEX MATCH "#define GLOO_USE_ROCM ([01])" _match "${_gloo_config_contents}")
          if(NOT "${CMAKE_MATCH_1}" STREQUAL "1")
            message(FATAL_ERROR
              "USE_SYSTEM_GLOO: the gloo found at ${Gloo_INCLUDE_DIRS} was not "
              "built with ROCm support (GLOO_USE_ROCM=${CMAKE_MATCH_1} in "
              "${_gloo_config_h}). Rebuild gloo with -DUSE_ROCM=ON or point "
              "CMAKE_PREFIX_PATH at a ROCm-enabled gloo installation.")
          endif()
        endif()
      else()
        message(WARNING
          "USE_SYSTEM_GLOO: could not find ${_gloo_config_h} to verify GPU "
          "flavor; proceeding, but the build may fail if gloo was compiled "
          "for a different GPU backend.")
      endif()

      add_library(gloo SHARED IMPORTED)
      set_target_properties(gloo PROPERTIES IMPORTED_LOCATION ${Gloo_NATIVE_LIBRARY})
      if(USE_ROCM)
        add_library(gloo_hip SHARED IMPORTED)
        set_target_properties(gloo_hip PROPERTIES IMPORTED_LOCATION ${Gloo_HIP_LIBRARY})
      endif()
      # need to use Gloo_INCLUDE_DIRS over third_party/gloo to find Gloo's auto-generated config.h
      include_directories(BEFORE SYSTEM ${Gloo_INCLUDE_DIRS})
    endif()
    set(BUILD_TEST ${__BUILD_TEST})
    set(BUILD_BENCHMARK ${__BUILD_BENCHMARK})

    # Add explicit dependency since NCCL is built from third_party.
    # Without dependency, make -jN with N>1 can fail if the NCCL build
    # hasn't finished when CUDA targets are linked.
    # ProcessGroupGlooCuda.cpp is compiled into the GPU libraries, so they need
    # gloo's headers too. There is no gloo_cuda target: gloo is configured with
    # USE_CUDA OFF above, since CUDA collectives go through NCCL.
    list(APPEND Caffe2_DEPENDENCY_LIBS gloo)
    list(APPEND Caffe2_CUDA_DEPENDENCY_LIBS gloo)
    if(USE_ROCM)
      list(APPEND Caffe2_HIP_DEPENDENCY_LIBS gloo_hip)
    endif()
    add_compile_definitions(CAFFE2_USE_GLOO)
  endif()
endif()

# --[ ATen checks
set(USE_LAPACK 0)

set(TORCH_CUDA_ARCH_LIST $ENV{TORCH_CUDA_ARCH_LIST})
string(APPEND CMAKE_CUDA_FLAGS " $ENV{TORCH_NVCC_FLAGS}")
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

# Top-level build config
############################################
# Flags
# Detect CUDA architecture and get best NVCC flags
# finding cuda must be first because other things depend on the result
#
# NB: We MUST NOT run this find_package if NOT USE_CUDA is set, because upstream
# FindCUDA has a bug where it will still attempt to make use of NOTFOUND
# compiler variables to run various probe tests.  We could try to fix
# this, but since FindCUDA upstream is subsumed by first-class support
# for CUDA language, it seemed not worth fixing.

if(WERROR)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-dangling-reference ")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-interference-size ")
  endif()
  if(CMAKE_CUDA_HOST_COMPILER_ID STREQUAL "Clang")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-extra-semi ")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-error=pass-failed ")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-error=unused-function ")
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    if(NOT (CMAKE_CUDA_HOST_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"))
      string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Werror ")
    endif()
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler -Wno-error=sign-compare ")
  endif()
endif()

string(APPEND CMAKE_CUDA_FLAGS " -Wno-deprecated-gpu-targets --expt-extended-lambda")

# use cub in a safe manner, see:
# https://github.com/pytorch/pytorch/pull/55292
string(APPEND CMAKE_CUDA_FLAGS " -DCUB_WRAPPED_NAMESPACE=at_cuda_detail")

# Suppress cusparse warnings
string(APPEND CMAKE_CUDA_FLAGS " -DDISABLE_CUSPARSE_DEPRECATED")

message(STATUS "Found CUDA with FP16 support, compiling with torch.cuda.HalfTensor")
string(APPEND CMAKE_CUDA_FLAGS " -DCUDA_HAS_FP16=1"
                               " -D__CUDA_NO_HALF_OPERATORS__"
                               " -D__CUDA_NO_HALF_CONVERSIONS__"
                               " -D__CUDA_NO_HALF2_OPERATORS__"
                               " -D__CUDA_NO_BFLOAT16_CONVERSIONS__")

string(APPEND CMAKE_C_FLAGS_RELEASE " -DNDEBUG")
string(APPEND CMAKE_CXX_FLAGS_RELEASE " -DNDEBUG")
if(NOT GENERATOR_IS_MULTI_CONFIG)
  if(${CMAKE_BUILD_TYPE} STREQUAL "Release")
    message(STATUS "Adding -DNDEBUG to compile flags")
    string(APPEND CMAKE_C_FLAGS " -DNDEBUG")
    string(APPEND CMAKE_CXX_FLAGS " -DNDEBUG")
  else()
    message(STATUS "Removing -DNDEBUG from compile flags")
    string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_C_FLAGS "" ${CMAKE_C_FLAGS})
    string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_CXX_FLAGS "" ${CMAKE_CXX_FLAGS})
  endif()
endif()
string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_C_FLAGS_DEBUG "" ${CMAKE_C_FLAGS_DEBUG})
string(REGEX REPLACE "[-/]DNDEBUG" "" CMAKE_CXX_FLAGS_DEBUG "" ${CMAKE_CXX_FLAGS_DEBUG})

set(CUDA_ATTACH_VS_BUILD_RULE_TO_CUDA_FILE OFF)

include(CheckFunctionExists)

# CMake's own FindLAPACK searches for a LAPACK independently of the BLAS we
# picked above, so point it at the same vendor first: mixing two
# implementations is what the LAPACK search has to avoid. It reports no vendor
# name either, so LAPACK_INFO is settled here as it is for BLAS.
if(BLAS_INFO STREQUAL "open")
  set(BLA_VENDOR "OpenBLAS")
elseif(BLAS_INFO STREQUAL "mkl")
  # Must match the threading layer find_package(MKL) selected, or the search
  # brings in a second one and the binary links both.
  if("${MKL_THREADING}" STREQUAL "SEQ")
    set(BLA_VENDOR "Intel10_64lp_seq")
  else()
    set(BLA_VENDOR "Intel10_64lp")
  endif()
elseif(BLAS_INFO STREQUAL "veclib")
  set(BLA_VENDOR "Apple")
endif()
find_package(LAPACK)
if(NOT LAPACK_FOUND AND BLA_VENDOR)
  unset(BLA_VENDOR)
  find_package(LAPACK)
endif()
if(USE_MKLDNN)
  include(${CMAKE_CURRENT_LIST_DIR}/public/mkldnn.cmake)
  if(MKLDNN_FOUND)
    set(AT_MKLDNN_ENABLED 1)
    include_directories(AFTER SYSTEM ${MKLDNN_INCLUDE_DIR})
  else()
    message(WARNING "MKLDNN could not be found.")
    caffe2_update_option(USE_MKLDNN OFF)
  endif()
else()
  message("disabling MKLDNN because USE_MKLDNN is not set")
endif()

if(USE_KLEIDIAI)
  set(TEMP_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libs" FORCE)
  set(AT_KLEIDIAI_ENABLED 1)
  set(KLEIDIAI_BUILD_TESTS OFF) # Disable building KLEIDIAI tests
  set(KLEIDIAI_SRC "${PROJECT_SOURCE_DIR}/third_party/kleidiai")
  add_subdirectory(${KLEIDIAI_SRC})
  list(APPEND Caffe2_DEPENDENCY_LIBS kleidiai)
  # Recover build options.
  set(BUILD_SHARED_LIBS ${TEMP_BUILD_SHARED_LIBS} CACHE BOOL "Build shared libs" FORCE)
endif()

if(UNIX AND NOT APPLE)
   include(CheckLibraryExists)
   # https://github.com/libgit2/libgit2/issues/2128#issuecomment-35649830
   CHECK_LIBRARY_EXISTS(rt clock_gettime "time.h" NEED_LIBRT)
   if(NEED_LIBRT)
     list(APPEND Caffe2_DEPENDENCY_LIBS rt)
     set(CMAKE_REQUIRED_LIBRARIES ${CMAKE_REQUIRED_LIBRARIES} rt)
   endif(NEED_LIBRT)
endif(UNIX AND NOT APPLE)

if(UNIX)
  set(CMAKE_EXTRA_INCLUDE_FILES "sys/mman.h")
  CHECK_FUNCTION_EXISTS(mmap HAVE_MMAP)
  if(HAVE_MMAP)
    add_compile_definitions(HAVE_MMAP=1)
  endif(HAVE_MMAP)
  # done for lseek: https://www.gnu.org/software/libc/manual/html_node/File-Position-Primitive.html
  add_compile_definitions(_FILE_OFFSET_BITS=64)
  CHECK_FUNCTION_EXISTS(shm_open HAVE_SHM_OPEN)
  if(HAVE_SHM_OPEN)
    add_compile_definitions(HAVE_SHM_OPEN=1)
  endif(HAVE_SHM_OPEN)
  CHECK_FUNCTION_EXISTS(shm_unlink HAVE_SHM_UNLINK)
  if(HAVE_SHM_UNLINK)
    add_compile_definitions(HAVE_SHM_UNLINK=1)
  endif(HAVE_SHM_UNLINK)
  CHECK_FUNCTION_EXISTS(malloc_usable_size HAVE_MALLOC_USABLE_SIZE)
  if(HAVE_MALLOC_USABLE_SIZE)
    add_compile_definitions(HAVE_MALLOC_USABLE_SIZE=1)
  endif(HAVE_MALLOC_USABLE_SIZE)
  set(CMAKE_EXTRA_INCLUDE_FILES "fcntl.h")
  CHECK_FUNCTION_EXISTS(posix_fallocate HAVE_POSIX_FALLOCATE)
  if(HAVE_POSIX_FALLOCATE)
    add_compile_definitions(HAVE_POSIX_FALLOCATE=1)
  endif(HAVE_POSIX_FALLOCATE)
endif(UNIX)

add_compile_definitions(USE_EXTERNAL_MZCRC)
add_compile_definitions(MINIZ_DISABLE_ZIP_READER_CRC32_CHECKS)

find_package(ZVECTOR) # s390x simd support

if(LAPACK_FOUND)
  set(USE_LAPACK 1)
  if(BLA_VENDOR)
    set(LAPACK_INFO ${BLAS_INFO})
  else()
    set(LAPACK_INFO "generic")
  endif()
  # Some OpenBLAS builds carry LAPACK but resolve cgesdd only with gfortran. The
  # two probes cache under different names on purpose: with one name the second
  # configure reads the with-gfortran result, skips the test, and never appends
  # the library, so the link fails on an incremental build only.
  if(LAPACK_INFO STREQUAL "open")
    set(CMAKE_REQUIRED_LIBRARIES ${LAPACK_LIBRARIES})
    check_function_exists("cgesdd_" LAPACK_CGESDD_WORKS)
    if(NOT LAPACK_CGESDD_WORKS)
      find_library(GFORTRAN_LIBRARY NAMES gfortran libgfortran.a
                   PATHS ${CMAKE_C_IMPLICIT_LINK_DIRECTORIES})
      list(APPEND CMAKE_REQUIRED_LIBRARIES "${GFORTRAN_LIBRARY}")
      check_function_exists("cgesdd_" LAPACK_CGESDD_WORKS_WITH_GFORTRAN)
      if(LAPACK_CGESDD_WORKS_WITH_GFORTRAN)
        list(APPEND LAPACK_LIBRARIES "${GFORTRAN_LIBRARY}")
      else()
        message(WARNING "OpenBLAS was built with LAPACK, but cgesdd cannot be used")
      endif()
    endif()
    unset(CMAKE_REQUIRED_LIBRARIES)
  endif()
  list(APPEND Caffe2_PRIVATE_DEPENDENCY_LIBS ${LAPACK_LIBRARIES})
endif()

if(NOT USE_ROCM)
  message("disabling ROCM because NOT USE_ROCM is set")
  message(STATUS "MIOpen not found. Compiling without MIOpen support")
  set(AT_ROCM_ENABLED 0)
else()
  include_directories(BEFORE ${MIOPEN_INCLUDE_DIRS})
  set(AT_ROCM_ENABLED 1)
endif()

# ASan combined with UBSan on ROCm Clang can produce misaligned ASan global
# metadata and abort at startup. UBSan-only builds are supported. This check has
# to sit after USE_ROCM settles: on Linux it defaults ON and is only turned off
# above.
if(USE_UBSAN)
  if(USE_ASAN AND USE_ROCM)
    message(WARNING "Disabling UBSan because ASan and UBSan cannot be combined with ROCm.")
    caffe2_update_option(USE_UBSAN OFF)
  elseif(TARGET Sanitizer::undefined)
    list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::undefined)
    # Every executable that consumes an instrumented shared library must also
    # link the UBSan runtime, even if its own sources are not instrumented.
    link_libraries(Sanitizer::undefined_runtime)
  endif()
endif()



if(UNIX AND NOT APPLE)
   include(CheckLibraryExists)
   # https://github.com/libgit2/libgit2/issues/2128#issuecomment-35649830
   CHECK_LIBRARY_EXISTS(rt clock_gettime "time.h" NEED_LIBRT)
   if(NEED_LIBRT)
     list(APPEND Caffe2_DEPENDENCY_LIBS rt)
     set(CMAKE_REQUIRED_LIBRARIES ${CMAKE_REQUIRED_LIBRARIES} rt)
   endif(NEED_LIBRT)
endif(UNIX AND NOT APPLE)

if(UNIX)
  set(CMAKE_EXTRA_INCLUDE_FILES "sys/mman.h")
  CHECK_FUNCTION_EXISTS(mmap HAVE_MMAP)
  if(HAVE_MMAP)
    add_definitions(-DHAVE_MMAP=1)
  endif(HAVE_MMAP)
  # done for lseek: https://www.gnu.org/software/libc/manual/html_node/File-Position-Primitive.html
  add_definitions(-D_FILE_OFFSET_BITS=64)
  CHECK_FUNCTION_EXISTS(shm_open HAVE_SHM_OPEN)
  if(HAVE_SHM_OPEN)
    add_definitions(-DHAVE_SHM_OPEN=1)
  endif(HAVE_SHM_OPEN)
  CHECK_FUNCTION_EXISTS(shm_unlink HAVE_SHM_UNLINK)
  if(HAVE_SHM_UNLINK)
    add_definitions(-DHAVE_SHM_UNLINK=1)
  endif(HAVE_SHM_UNLINK)
  CHECK_FUNCTION_EXISTS(malloc_usable_size HAVE_MALLOC_USABLE_SIZE)
  if(HAVE_MALLOC_USABLE_SIZE)
    add_definitions(-DHAVE_MALLOC_USABLE_SIZE=1)
  endif(HAVE_MALLOC_USABLE_SIZE)
  set(CMAKE_EXTRA_INCLUDE_FILES "fcntl.h")
  CHECK_FUNCTION_EXISTS(posix_fallocate HAVE_POSIX_FALLOCATE)
  if(HAVE_POSIX_FALLOCATE)
    add_definitions(-DHAVE_POSIX_FALLOCATE=1)
  endif(HAVE_POSIX_FALLOCATE)
endif(UNIX)

add_definitions(-DUSE_EXTERNAL_MZCRC)
add_definitions(-DMINIZ_DISABLE_ZIP_READER_CRC32_CHECKS)

#
# End ATen checks
#

# Install `fmtlib` header.
# This was the default behavior before version 12.0.0.
# Since PyTorch C API depends on it, make it available for projects that
# depend on PyTorch.
set(FMT_INSTALL ON)
set(TEMP_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libs" FORCE)
add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/fmt)

# Disable compiler feature checks for `fmt`.
#
# CMake compiles a little program to check compiler features. Some of our build
# configurations (notably the mobile build analyzer) will populate
# CMAKE_CXX_FLAGS in ways that break feature checks. Since we already know
# `fmt` is compatible with a superset of the compilers that PyTorch is, it
# shouldn't be too bad to just disable the checks.
set_target_properties(fmt-header-only PROPERTIES INTERFACE_COMPILE_FEATURES "")

# Keep fmt's header-only type layout stable across mixed C++ modes by forcing
# one no_unique_address spelling for all translation units.
set(_fmt_no_unique_address "[[no_unique_address]]")
target_compile_definitions(fmt PUBLIC "FMT_NO_UNIQUE_ADDRESS=${_fmt_no_unique_address}")
target_compile_definitions(fmt-header-only INTERFACE "FMT_NO_UNIQUE_ADDRESS=${_fmt_no_unique_address}")
unset(_fmt_no_unique_address)

list(APPEND Caffe2_DEPENDENCY_LIBS fmt::fmt-header-only)
set(BUILD_SHARED_LIBS ${TEMP_BUILD_SHARED_LIBS} CACHE BOOL "Build shared libs" FORCE)

# ---[ oneTBB
if(USE_TBB)
  include(${CMAKE_CURRENT_LIST_DIR}/External/tbb.cmake)
  if(TARGET TBB::tbb)
    list(APPEND Caffe2_DEPENDENCY_LIBS TBB::tbb)
  elseif(TARGET tbb)
    list(APPEND Caffe2_DEPENDENCY_LIBS tbb)
  else()
    message(WARNING "USE_TBB is on but no usable oneTBB was found; "
                    "the C++17 parallel algorithms will not link.")
    set(USE_TBB OFF)
  endif()
endif()

# ---[ Kineto
if(USE_KINETO)
  if(USE_CUDA)
    set(KINETO_BACKEND "cuda" CACHE STRING "" FORCE)
    message(STATUS "Using Kineto with CUPTI support")
  elseif(USE_ROCM)
    set(KINETO_BACKEND "rocm" CACHE STRING "" FORCE)
    message(STATUS "Using Kineto with Roctracer support")
  elseif(USE_XPU AND XPU_ENABLE_KINETO)
    set(KINETO_BACKEND "xpu" CACHE STRING "" FORCE)
    message(STATUS "Using Kineto with XPUPTI support")
  else()
    set(KINETO_BACKEND "cpu" CACHE STRING "" FORCE)
    message(STATUS "Using CPU-only version of Kineto")
  endif()

  set(CAFFE2_THIRD_PARTY_ROOT "${PROJECT_SOURCE_DIR}/third_party" CACHE STRING "")
  set(KINETO_SOURCE_DIR "${PROJECT_SOURCE_DIR}/torch/csrc/profiler/kineto/libkineto" CACHE STRING "")
  set(KINETO_LIBRARY_TYPE "static" CACHE STRING "")

  # Kineto's unit tests need gtest, which only exists when BUILD_TEST is on.
  set(KINETO_BUILD_TESTS "${BUILD_TEST}" CACHE BOOL "" FORCE)
  # Install alongside PyTorch's own test binaries, where the Windows CI
  # runner looks for C++ tests.
  set(KINETO_INSTALL_TESTS ${INSTALL_TEST} CACHE BOOL "" FORCE)
  set(KINETO_TEST_INSTALL_DIR "test" CACHE STRING "" FORCE)

  # Kineto's tests link nlohmann_json. Create the target from PyTorch's copy
  # so Kineto skips adding its own; both pin the same version. This mirrors
  # how fmt is already shared with Kineto above.
  if(KINETO_BUILD_TESTS AND NOT TARGET nlohmann_json)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    set(JSON_Install OFF CACHE INTERNAL "")
    add_subdirectory("${CAFFE2_THIRD_PARTY_ROOT}/nlohmann"
                     "${CMAKE_BINARY_DIR}/third_party/nlohmann")
  endif()
  message(STATUS "Configuring Kineto dependency:")
  message(STATUS "  KINETO_SOURCE_DIR = ${KINETO_SOURCE_DIR}")
  message(STATUS "  KINETO_BUILD_TESTS = ${KINETO_BUILD_TESTS}")
  message(STATUS "  KINETO_INSTALL_TESTS = ${KINETO_INSTALL_TESTS}")
  message(STATUS "  KINETO_LIBRARY_TYPE = ${KINETO_LIBRARY_TYPE}")
  message(STATUS "  KINETO_BACKEND = ${KINETO_BACKEND}")

  if(KINETO_BACKEND STREQUAL "rocm")
    if("$ENV{ROCM_SOURCE_DIR}" STREQUAL "")
      set(ENV{ROCM_SOURCE_DIR} "${ROCM_PATH}")
    endif()
  endif()

  if(NOT TARGET kineto)
    # Send Kineto's test binaries to their own subdirectory of build/bin so
    # the CI runner can glob them without sweeping up PyTorch's tests too.
    set(_kineto_saved_runtime_output_dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/kineto")
    # Kineto registers its tests with gtest_discover_tests, which defaults to
    # running every test binary during the build to enumerate its cases. Those
    # binaries link CUPTI, whose DLL is not on PATH while a Windows build runs,
    # so each one fails to start and takes the build down with it. Defer
    # discovery to test time instead. Nothing is lost: PyTorch finds these
    # tests by listing the built binaries rather than through CTest.
    set(_kineto_saved_discovery_mode "${CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE}")
    set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)
    add_subdirectory("${KINETO_SOURCE_DIR}")
    set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE "${_kineto_saved_discovery_mode}")
    unset(_kineto_saved_discovery_mode)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${_kineto_saved_runtime_output_dir}")
    unset(_kineto_saved_runtime_output_dir)
    if(KINETO_BACKEND STREQUAL "rocm" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      foreach(_kineto_target kineto_base kineto_api)
        target_compile_options(
          ${_kineto_target} PRIVATE
          ${PYTORCH_HIP_LIBSTDCXX_COMPAT_FLAGS})
      endforeach()
    endif()
    set_property(TARGET kineto PROPERTY POSITION_INDEPENDENT_CODE ON)
  endif()
  list(APPEND Caffe2_DEPENDENCY_LIBS kineto)
  string(APPEND CMAKE_CXX_FLAGS " -DUSE_KINETO")
  # Propagate the backend macro globally so PyTorch TUs outside torch_cpu's
  # link closure (e.g. torch_python) see it. torch_cpu links kineto PRIVATE,
  # so kineto's own PUBLIC HAS_* compile-def doesn't reach those TUs.
  if(KINETO_BACKEND STREQUAL "cuda")
    string(APPEND CMAKE_CXX_FLAGS " -DHAS_CUPTI")
  elseif(KINETO_BACKEND STREQUAL "rocm")
    string(APPEND CMAKE_CXX_FLAGS " -DHAS_ROCPROFILER")
  elseif(KINETO_BACKEND STREQUAL "xpu")
    string(APPEND CMAKE_CXX_FLAGS " -DHAS_XPUPTI")
  endif()
  if(KINETO_BACKEND STREQUAL "cpu")
    message(STATUS "Configured Kineto (CPU)")
  else()
    message(STATUS "Configured Kineto")
  endif()
endif()


# Include nlohmann-json
add_library(nlohmann INTERFACE IMPORTED)
target_include_directories(nlohmann SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/nlohmann/include)

# Include moodycamel
add_library(moodycamel INTERFACE IMPORTED)
target_include_directories(moodycamel SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/concurrentqueue)
