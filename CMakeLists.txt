# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required (VERSION 3.14) # supports FetchContent_MakeAvailable
cmake_policy(SET CMP0104 OLD)

# Set TTG version =======================================================

# see https://semver.org/
set(TTG_MAJOR_VERSION 1)
set(TTG_MINOR_VERSION 0)
set(TTG_MICRO_VERSION 0)
set(TTG_PRERELEASE_ID )

set(TTG_VERSION "${TTG_MAJOR_VERSION}.${TTG_MINOR_VERSION}.${TTG_MICRO_VERSION}")
if (TTG_PRERELEASE_ID)
  set(TTG_EXT_VERSION "${TTG_VERSION}-${TTG_PRERELEASE_ID}")
else(TTG_PRERELEASE_ID)
  set(TTG_EXT_VERSION "${TTG_VERSION}")
endif(TTG_PRERELEASE_ID)

# CMake defaults to address key pain points =========================

# safety net for dev workflow: accidental install will not affect FindOrFetch*
if (NOT DEFINED CACHE{CMAKE_FIND_NO_INSTALL_PREFIX})
    set(CMAKE_FIND_NO_INSTALL_PREFIX ON CACHE BOOL "Whether find_* commands will search CMAKE_INSTALL_PREFIX and CMAKE_STAGING_PREFIX; see https://cmake.org/cmake/help/latest/variable/CMAKE_FIND_NO_INSTALL_PREFIX.html#variable:CMAKE_FIND_NO_INSTALL_PREFIX")
endif()

# Declare TTG =======================================================
project(ttg
    VERSION ${TTG_VERSION}
    DESCRIPTION "Template Task Graph: flowgraph programming model for distributed-memory computing"
    LANGUAGES CXX
    HOMEPAGE_URL "https://tesseorg.github.io/ttg/")

if (NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD "20" CACHE STRING "The C++ standard")
elseif (${CMAKE_CXX_STANDARD} LESS 20)
    message(FATAL_ERROR "TTG requires C++ compiler with C++20, but CMAKE_CXX_STANDARD is set to ${CMAKE_CXX_STANDARD}; bump up CMAKE_CXX_STANDARD to 20 or above")
endif()
if (NOT CMAKE_CXX_EXTENSIONS)
  set(CMAKE_CXX_EXTENSIONS OFF CACHE BOOL "The C++ standard extensions allowed?")
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules/")
include(GNUInstallDirs)
include(ExternalDependenciesVersions)
include(LoadFetchContent)
include(AddCustomTargetSubproject)

# Bring ValeevGroup cmake toolkit ==============================================
include(FetchVGCMakeKit)

# Detect libc++ linker mismatch (e.g. Homebrew LLVM headers vs system libc++)
include(CheckCXXFeatures)
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  vgkit_check_libcxx_linker_mismatch(MODIFY_GLOBAL_FLAGS)
else()
  vgkit_check_libcxx_linker_mismatch()
endif()

# augment GNUInstallDirs's dirs with CMAKEDIR
set(CMAKE_INSTALL_CMAKEDIR "lib/cmake/ttg"
        CACHE PATH "TTG CMAKE install directory")

########################################
#### user-defined configuration options
########################################
option(TTG_PARSEC_USE_BOOST_SERIALIZATION "Whether to select Boost serialization methods in PaRSEC backend" OFF)
option(TTG_ENABLE_CUDA "Whether to TTG will look for CUDA" OFF)
option(TTG_ENABLE_HIP "Whether to TTG will look for HIP" OFF)
option(TTG_ENABLE_LEVEL_ZERO "Whether to TTG will look for Intel oneAPI Level Zero" OFF)
option(TTG_EXAMPLES "Whether to build examples" OFF)
option(TTG_ENABLE_ASAN "Whether to enable address sanitizer" OFF)

option(TTG_ENABLE_COROUTINES "Whether to enable C++ coroutines, needed for accelerator device support" ON)
option(TTG_ENABLE_DEVICE_FIBERS "Whether device task bodies returning void run as stackful fibers (user-level threads), an alternative to coroutines (ttg::device::Task)" OFF)
set(TTG_ULT_BACKEND "boost_context" CACHE STRING "User-level thread backend for device fibers (boost_context or ucontext)")
set_property(CACHE TTG_ULT_BACKEND PROPERTY STRINGS boost_context ucontext)
option(TTG_FETCH_BOOST "Whether to fetch+build Boost, if missing" ON)
option(TTG_IGNORE_BUNDLED_EXTERNALS "Whether to skip installation and use of bundled external dependencies (Boost.CallableTraits)" OFF)
option(TTG_ENABLE_TRACE "Whether to enable ttg::trace() output" OFF)
option(TTG_PINNED_ALLOCATOR_SIZECLASS "Whether ttg::pinned_allocator_t uses the thread-scalable size-class pool instead of the mutex-serialized Umpire QuickPool" OFF)
# See https://medium.com/@alasher/colored-c-compiler-output-with-ninja-clang-gcc-10bfe7f2b949
option (FORCE_COLORED_OUTPUT "Always produce ANSI-colored output (GNU/Clang only)." TRUE)
if (FORCE_COLORED_OUTPUT)
    if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
       add_compile_options ($<$<COMPILE_LANGUAGE:CXX,C>:-fdiagnostics-color=always>)
    elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
       add_compile_options ($<$<COMPILE_LANGUAGE:CXX,C>:-fcolor-diagnostics>)
    endif ()
endif (FORCE_COLORED_OUTPUT)

if (TTG_ENABLE_ASAN)
    add_compile_options(-fsanitize=address)
    add_link_options(-fsanitize=address)
endif (TTG_ENABLE_ASAN)

# blaspp enables OpenMP-threaded BLAS by default (via its use_openmp option), which oversubscribes
# the cores already occupied by the TTG backend's worker threads
option(TTG_BLASPP_USE_OPENMP "Allow blaspp/lapackpp to use OpenMP-threaded BLAS (may oversubscribe TTG worker threads)" OFF)
# blaspp reads use_openmp via option(); a normal variable set here overrides its cache entry (CMP0077),
# so seed it only if blaspp's own use_openmp was not configured explicitly
if (NOT DEFINED use_openmp)
  set(use_openmp ${TTG_BLASPP_USE_OPENMP})
endif()

set(TTG_HIP_PLATFORM "__HIP_PLATFORM_AMD__" CACHE STRING "Which platform to use when compiling HIP-related code (default: __HIP_PLATFORM_AMD__)")
##########################
#### prerequisites
##########################
include(CTest)
enable_testing()
if (BUILD_TESTING)
    include(FindOrFetchCatch2)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/contrib)
    include(Catch)
endif (BUILD_TESTING)

###########################
#### optional prerequisites
###########################
# Boost: only truly needed if TTG_PARSEC_USE_BOOST_SERIALIZATION=ON or building examples
if (TTG_PARSEC_USE_BOOST_SERIALIZATION OR TTG_EXAMPLES)
  include("${PROJECT_SOURCE_DIR}/cmake/modules/FindOrFetchBoost.cmake")
endif()

if (TTG_ENABLE_COROUTINES)
    set(SKIP_COROUTINE_DETECTION FALSE)
    # C++ coroutines, check for broken GCC releases and skip if one is found
    if (${CMAKE_CXX_COMPILER_ID} STREQUAL "GNU")
        if (${CMAKE_CXX_COMPILER_VERSION} VERSION_LESS 11.4.0)
            set(SKIP_COROUTINE_DETECTION TRUE)
        elseif(${CMAKE_CXX_COMPILER_VERSION} VERSION_GREATER_EQUAL 12.1.0 AND ${CMAKE_CXX_COMPILER_VERSION} VERSION_LESS 12.3.0)
            set(SKIP_COROUTINE_DETECTION TRUE)
        endif()
        if (SKIP_COROUTINE_DETECTION)
            message(WARNING "GCC with broken Coroutine support detected, disabling Coroutine support. At least GCC 11.4, 12.3, or 13.1 required.")
        endif(SKIP_COROUTINE_DETECTION)
    endif(${CMAKE_CXX_COMPILER_ID} STREQUAL "GNU")

    if (NOT SKIP_COROUTINE_DETECTION)
        find_package(CXXStdCoroutine MODULE REQUIRED COMPONENTS Final Experimental)
        set(TTG_HAVE_COROUTINE CXXStdCoroutine_FOUND CACHE BOOL "True if the compiler has coroutine support")
    endif(NOT SKIP_COROUTINE_DETECTION)
endif(TTG_ENABLE_COROUTINES)

##########################
#### device tasks as fibers (user-level threads), see ttg/device/fiber.h
##########################
set(TTG_HAVE_DEVICE_FIBERS FALSE)
set(TTG_ULT_USE_BOOST_CONTEXT FALSE)
set(TTG_ULT_USE_UCONTEXT FALSE)
set(TTG_ULT_COMPILE_DEFINITIONS )
if (TTG_ENABLE_DEVICE_FIBERS)
    if (NOT TTG_HAVE_COROUTINE)
        message(FATAL_ERROR "TTG_ENABLE_DEVICE_FIBERS=ON requires C++ coroutine support (TTG_ENABLE_COROUTINES=ON)")
    endif()
    if (TTG_ULT_BACKEND STREQUAL "boost_context")
        if (NOT TARGET Boost::context)
            # per-component package config, provided by Boost >= 1.70
            find_package(boost_context CONFIG QUIET)
        endif()
        if (NOT TARGET Boost::context)
            find_package(Boost CONFIG QUIET COMPONENTS context)
        endif()
        if (NOT TARGET Boost::context)
            message(FATAL_ERROR "TTG_ULT_BACKEND=boost_context requires Boost.Context (Boost::context), set Boost_DIR or boost_context_DIR, or use TTG_ULT_BACKEND=ucontext")
        endif()
        set(TTG_ULT_USE_BOOST_CONTEXT TRUE)
    elseif (TTG_ULT_BACKEND STREQUAL "ucontext")
        include(CheckSymbolExists)
        if (APPLE)
            # the deprecated ucontext routines are only declared with _XOPEN_SOURCE on macOS
            set(TTG_ULT_COMPILE_DEFINITIONS "_XOPEN_SOURCE=600;_DARWIN_C_SOURCE")
        endif()
        set(CMAKE_REQUIRED_DEFINITIONS -D_XOPEN_SOURCE=600 -D_DARWIN_C_SOURCE)
        check_symbol_exists(swapcontext "ucontext.h" TTG_HAVE_SWAPCONTEXT)
        unset(CMAKE_REQUIRED_DEFINITIONS)
        if (NOT TTG_HAVE_SWAPCONTEXT)
            message(FATAL_ERROR "TTG_ULT_BACKEND=ucontext requires makecontext/swapcontext")
        endif()
        set(TTG_ULT_USE_UCONTEXT TRUE)
    else()
        message(FATAL_ERROR "Unknown TTG_ULT_BACKEND=${TTG_ULT_BACKEND}, expected boost_context or ucontext")
    endif()
    set(TTG_HAVE_DEVICE_FIBERS TRUE)
    message(STATUS "Device tasks as fibers: enabled (${TTG_ULT_BACKEND})")
endif(TTG_ENABLE_DEVICE_FIBERS)


##########################
#### CUDA: must come before PaRSEC
##########################
if (TTG_ENABLE_CUDA)
  # default to CUDA arch 5.2
  if (NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 52)
  endif (NOT CMAKE_CUDA_ARCHITECTURES)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
  endif(CMAKE_CUDA_COMPILER)
  set(TTG_HAVE_CUDA ${CMAKE_CUDA_COMPILER} CACHE BOOL "True if TTG supports compiling .cu files")

  find_package(CUDAToolkit)
  if (TARGET CUDA::cudart)
    set(TTG_HAVE_CUDART True CACHE BOOL "TTG supports execution on CUDA devices")
  endif()
endif(TTG_ENABLE_CUDA)

if (TTG_ENABLE_HIP)
  # HIP LANGUAGE introduced in 3.21
  cmake_minimum_required(VERSION 3.21)
  include(CheckLanguage)
  check_language(HIP)
  if(CMAKE_HIP_COMPILER)
    enable_language(HIP)
  endif(CMAKE_HIP_COMPILER)
  set(TTG_HAVE_HIP ${CMAKE_HIP_COMPILER} CACHE BOOL "True if TTG supports compiling .hip files")

  find_package(hipblas)
  if (TARGET roc::hipblas)
    set(TTG_HAVE_HIPBLAS True CACHE BOOL "TTG detected support for hipBLAS")
  endif()

  find_package(hipsolver)
  if (TARGET roc::hipsolver)
    set(TTG_HAVE_HIPSOLVER True CACHE BOOL "TTG detected support for hipSolver")
  endif()
  add_compile_definitions(${TTG_HIP_PLATFORM})
endif(TTG_ENABLE_HIP)

if (TTG_ENABLE_LEVEL_ZERO)
  find_package(level-zero)
  set(TTG_HAVE_LEVEL_ZERO ${LEVEL_ZERO_FOUND} CACHE BOOL "True if TTG provide support for Intel Level Zero")
  if(TTG_HAVE_LEVEL_ZERO)
    include_directories("${LEVEL_ZERO_INCLUDE_DIR}/level_zero/")
    find_package(DPCPP)
    if(DPCPP_EXECUTABLE)
      set(TTG_HAVE_DPCPP TRUE CACHE BOOL "True if TTG knows how to compile DPCPP code")
      message(STATUS "Found Intel level-zero ${LEVEL_ZERO_VERSION} in -I${LEVEL_ZERO_INCLUDE_DIR} / -L${LEVEL_ZERO_LIBRARY_DIR}")
      message(STATUS "Found dpcpp in ${DPCPP_EXECUTABLE}")

      find_package(MKL)
    else(DPCPP_EXECUTABLE)
      set(TTG_HAVE_DPCPP FALSE CACHE BOOL "True if TTG knows how to compile DPCPP code")
    endif(DPCPP_EXECUTABLE)
  endif(TTG_HAVE_LEVEL_ZERO)
endif(TTG_ENABLE_LEVEL_ZERO)

set(_ttg_have_device FALSE)
if (TTG_HAVE_CUDA OR TTG_HAVE_HIP OR TTG_HAVE_LEVEL_ZERO)
    set(_ttg_have_device TRUE)
endif()
set(TTG_HAVE_DEVICE ${_ttg_have_device} CACHE BOOL "True if TTG has support for any device programming model")

############################
#### mandatory prerequisites
############################
add_custom_target(ttg-imported-packages-build)
# umpire-cxx-allocator only used for device code
if (TTG_HAVE_CUDA OR TTG_HAVE_HIP OR TTG_HAVE_LEVEL_ZERO)
  include(FindOrFetchUmpireCXXAllocator)
endif()
if (TARGET vrg-build-external-projects)
  add_dependencies(ttg-imported-packages-build vrg-build-external-projects)
endif()
# {PaRSEC,MADNESS} rely on usability of {BLAS,LAPACK}_LIBRARIES
include(SanitizeLinalgLibraries)
SanitizeLinalgLibraries()
# PaRSEC
include(FindOrFetchPARSEC)
if (TARGET PaRSEC::parsec)
  message(STATUS "PARSEC_FOUND=1")
endif(TARGET PaRSEC::parsec)

# whether the linked PaRSEC supports GPU kernel batching
# (parsec_gpu_task_collect_batch / PARSEC_DEV_CHORE_ALLOW_BATCH); older
# PaRSEC checkouts lack this API entirely, so probe for it rather than
# assuming its presence. Use CMAKE_REQUIRED_INCLUDES with PaRSEC's plain
# source/build directories rather than CMAKE_REQUIRED_LIBRARIES with the
# PaRSEC::parsec target: that target's INTERFACE_INCLUDE_DIRECTORIES is a
# generator-expression-laden list (BUILD_INTERFACE/INSTALL_INTERFACE/
# conditional wrappers) that try_compile does not reliably resolve. Note:
# TTG_HAVE_PARSEC_DEV_BATCH must NOT be set before check_cxx_source_compiles
# runs -- check_xxx macros treat an already-DEFINED result variable as a
# cached prior result and silently skip re-running the check, which was
# quietly defeating this probe (it kept "detecting" whatever it was
# pre-set to, without ever invoking the compiler).
if (TARGET PaRSEC::parsec AND TTG_HAVE_DEVICE)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  # PaRSEC's headers (parsec/datatype.h) include <mpi.h> transitively; find it
  # here (harmless/idempotent if found again later by the full MPI section).
  find_package(MPI QUIET COMPONENTS CXX)
  cmake_push_check_state()
  if (DEFINED PARSEC_SOURCE_DIR)
    # PaRSEC was fetched and is built as part of this project
    set(_ttg_parsec_probe_includes
        ${PARSEC_SOURCE_DIR} ${PARSEC_SOURCE_DIR}/parsec/include
        ${PARSEC_BINARY_DIR} ${PARSEC_BINARY_DIR}/parsec/include)
  else()
    # an installed PaRSEC found via find_package: its imported target's include
    # directories point into the install tree; drop any generator expressions
    get_target_property(_ttg_parsec_probe_includes PaRSEC::parsec INTERFACE_INCLUDE_DIRECTORIES)
    if (_ttg_parsec_probe_includes)
      list(FILTER _ttg_parsec_probe_includes EXCLUDE REGEX "\\$<|>")
    else()
      set(_ttg_parsec_probe_includes)
    endif()
  endif()
  set(CMAKE_REQUIRED_INCLUDES ${_ttg_parsec_probe_includes} ${MPI_CXX_INCLUDE_DIRS})
  # Skip OpenMPI's deprecated C++ bindings (<mpi.h> pulls them in by default,
  # requiring extra libraries to link a trivial try_compile executable); we
  # never call any MPI function here, we just need the headers to parse.
  set(CMAKE_REQUIRED_DEFINITIONS -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX)
  check_cxx_source_compiles("
    #include <parsec.h>
    #include <parsec/mca/device/device.h>
    #include <parsec/mca/device/device_gpu.h>
    int main() {
      (void)&parsec_gpu_task_collect_batch;
      (void)&parsec_mca_device_type_supports_batch;
      unsigned f = PARSEC_DEV_CHORE_ALLOW_BATCH;
      (void)f;
      parsec_gpu_task_t t;
      t.batch_key = nullptr;
      return 0;
    }
  " TTG_HAVE_PARSEC_DEV_BATCH)
  cmake_pop_check_state()
  if (NOT TTG_HAVE_PARSEC_DEV_BATCH)
    message(STATUS "PaRSEC lacks the device task batching API: kernel batching (TT::set_batch_matcher) is disabled")
    # do not cache a negative result, or switching to a batching-capable PaRSEC
    # would keep batching disabled without the probe ever running again
    unset(TTG_HAVE_PARSEC_DEV_BATCH CACHE)
    set(TTG_HAVE_PARSEC_DEV_BATCH FALSE)
  endif()
else()
  set(TTG_HAVE_PARSEC_DEV_BATCH FALSE)
endif()
# MADNESS
include(FindOrFetchMADNESS)
if (TARGET MADworld)
  message(STATUS "MADNESS_FOUND=1")
endif(TARGET MADworld)

####################################################
#### Check for MPIX_Query_[cuda|rocm]_support
#### Open MPI provides mpi-ext.h for such extensions
#### so check for that first.
####################################################
find_package(MPI)
set(TTG_HAVE_MPI MPI_FOUND)
if (MPI_FOUND)
  include(CheckIncludeFiles)
  set(CMAKE_REQUIRED_INCLUDES ${MPI_C_INCLUDE_DIRS})
  check_include_files("mpi-ext.h" TTG_HAVE_MPIEXT)
else(MPI_FOUND)
  set(TTG_HAVE_MPIEXT $<BOOL:false>)
endif(MPI_FOUND)

##########################
#### Examples
##########################
# N.B. discover last so that we do not affect core dependencies
if (TTG_EXAMPLES)
    # TiledArray brings in BTAS AND linear algebra (BLAS++/LAPACK++)
    include(FindOrFetchTiledArray)
    # std::execution may also be used by some examples
    find_package(CXXStdExecution)
endif (TTG_EXAMPLES)


##########################
#### Components
##########################
add_subdirectory(ttg)

if (BUILD_TESTING OR TTG_EXAMPLES)
    add_custom_target_subproject(ttg check USES_TERMINAL COMMAND ${CMAKE_CTEST_COMMAND} -V -R "ttg/test/" )
else()
    add_custom_target_subproject(ttg check USES_TERMINAL COMMAND ${CMAKE_COMMAND} -E cmake_echo_color --red "check-ttg target disabled since neither BUILD_TESTING nor TTG_EXAMPLES is true" )
endif()
if (BUILD_TESTING)
  add_subdirectory(tests)
endif(BUILD_TESTING)
if (TTG_EXAMPLES)
  add_subdirectory(examples)
endif(TTG_EXAMPLES)
add_subdirectory(doc)

# Create the version file
include(CMakePackageConfigHelpers)
write_basic_package_version_file(ttg-config-version.cmake
        VERSION ${TTG_VERSION} COMPATIBILITY AnyNewerVersion)

# Create the targets file
export(EXPORT ttg
       FILE "${PROJECT_BINARY_DIR}/ttg-targets.cmake")

# Create the configure file
configure_package_config_file(cmake/ttg-config.cmake.in
        "${PROJECT_BINARY_DIR}/ttg-config.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_CMAKEDIR}"
        PATH_VARS CMAKE_INSTALL_PREFIX CMAKE_INSTALL_BINDIR
        CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR
        CMAKE_INSTALL_DOCDIR CMAKE_INSTALL_CMAKEDIR)

# Install some CMake modules
install(FILES
        "${PROJECT_SOURCE_DIR}/cmake/modules/AddTTGExecutable.cmake"
        "${PROJECT_SOURCE_DIR}/cmake/modules/AddTTGTestExecutable.cmake"
        "${PROJECT_SOURCE_DIR}/cmake/modules/FindCXXStdCoroutine.cmake"
        "${PROJECT_SOURCE_DIR}/cmake/modules/FindDPCPP.cmake"
        "${PROJECT_SOURCE_DIR}/cmake/modules/Findlevel-zero.cmake"
        DESTINATION "${CMAKE_INSTALL_CMAKEDIR}/modules"
        COMPONENT ttg-config)

# Install utilities
install(PROGRAMS
        "${PROJECT_SOURCE_DIR}/bin/pbt_to_ctf.py"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/"
        COMPONENT ttg-utils)

# Install config, version, and target files
install(EXPORT ttg
        FILE "ttg-targets.cmake"
        DESTINATION "${CMAKE_INSTALL_CMAKEDIR}"
        COMPONENT ttg-config)
install(FILES
        "${PROJECT_BINARY_DIR}/ttg-config.cmake"
        "${PROJECT_BINARY_DIR}/ttg-config-version.cmake"
        DESTINATION "${CMAKE_INSTALL_CMAKEDIR}"
        COMPONENT ttg-config)
