# SPDX-License-Identifier: BSD-3-Clause
include(AddTTGExecutable)

# TT unit test: core TTG ops
set(ut_src
        fibonacci.cc
        ranges.cc
        sizeclass_pool.cc
        tt.cc
        unit_main.cpp
        streams.cc
        aggregator.cc
    )
set(ut_libs Catch2::Catch2)

# coroutine tests
# we definitely have TARGET std::coroutine
if (CXXStdCoroutine_FOUND)
    list(APPEND ut_src fibonacci-coro.cc device_broadcast.cc device_fiber.cc)
    if (TTG_HAVE_CUDA)
        list(APPEND ut_src device_coro.cc device_stream_scratch.cc cuda_kernel.cu)
        if (TTG_HAVE_DEVICE_FIBERS)
            list(APPEND ut_src device_coro_fiber.cc)
        endif(TTG_HAVE_DEVICE_FIBERS)
    endif(TTG_HAVE_CUDA)
    list(APPEND ut_libs std::coroutine)
endif(CXXStdCoroutine_FOUND)

list(APPEND ut_src constraints.cc)

add_ttg_executable(core-unittests-ttg "${ut_src}" LINK_LIBRARIES "${ut_libs}" COMPILE_DEFINITIONS "CATCH_CONFIG_NO_POSIX_SIGNALS=1" )

# serialization test: probes serialization via all supported serialization methods (MADNESS, Boost::serialization) that are available
add_ttg_executable(serialization serialization.cc unit_main.cpp
                   LINK_LIBRARIES Catch2::Catch2 ttg-serialization  $<TARGET_NAME_IF_EXISTS:BTAS::BTAS>
                   COMPILE_DEFINITIONS $<$<TARGET_EXISTS:BTAS::BTAS>:TTG_HAS_BTAS=1>)

# Boost serialization test: checks low-level codegen
if (TTG_PARSEC_USE_BOOST_SERIALIZATION)
    add_ttg_executable(serialization_boost serialization_boost.cc
                        LINK_LIBRARIES ttg-serialization-boost RUNTIMES "parsec")
endif(TTG_PARSEC_USE_BOOST_SERIALIZATION)

# TODO: convert into unit test
#if (TARGET MADworld)
#add_executable(splitmd_serialization splitmd_serialization.cc unit_main.cpp)
#endif(TARGET MADworld)


catch_discover_tests(serialization-parsec TEST_PREFIX "ttg/test/unit/")
catch_discover_tests(serialization-mad TEST_PREFIX "ttg/test/unit/")

# microbenchmark for ttg/util/sizeclass_pool.h; not built by default, not run by ctest
# (with device support it compares ttg::umpire_pinned_allocator_t and ttg::sizeclass_pinned_allocator_t)
find_package(Threads REQUIRED)
add_executable(sizeclass-pool-bench EXCLUDE_FROM_ALL sizeclass_pool_bench.cc)
target_link_libraries(sizeclass-pool-bench PRIVATE ttg Threads::Threads)
