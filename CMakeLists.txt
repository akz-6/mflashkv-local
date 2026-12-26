cmake_minimum_required(VERSION 3.20)
project(mflashkv_local LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

if(MSVC)
    add_compile_options(/W3 $<$<CONFIG:Release>:/O2>)
endif()

add_library(mflash_io STATIC src/mflash_io_win.cpp)
target_include_directories(mflash_io PUBLIC include)
if(WIN32)
    target_compile_definitions(mflash_io PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00)
    target_link_libraries(mflash_io PUBLIC kernel32 onecore)
endif()

add_library(mflash_kv STATIC src/mflash_kv.cpp)
target_include_directories(mflash_kv PUBLIC include)
target_link_libraries(mflash_kv PUBLIC mflash_io)

add_library(mflash_cuda_pipe STATIC src/mflash_cuda_pipe.cpp)
target_include_directories(mflash_cuda_pipe PUBLIC include)
target_link_libraries(mflash_cuda_pipe PUBLIC mflash_io)

add_library(mflash_prefetch STATIC src/mflash_prefetch.cpp)
target_include_directories(mflash_prefetch PUBLIC include)
if(MSVC)
    target_compile_options(mflash_prefetch PRIVATE /arch:AVX2)
endif()

add_library(mflash_gguf STATIC src/mflash_gguf.cpp)
target_include_directories(mflash_gguf PUBLIC include)
target_link_libraries(mflash_gguf PUBLIC mflash_io)

add_executable(mflash_bench bench/mflash_bench.cpp)
target_link_libraries(mflash_bench PRIVATE mflash_io)

add_executable(mflash_pack bench/mflash_pack.cpp)
target_link_libraries(mflash_pack PRIVATE mflash_gguf)

add_executable(mflash_kv_test bench/mflash_kv_test.cpp)
target_link_libraries(mflash_kv_test PRIVATE mflash_kv)

add_executable(mflash_pipe_bench bench/mflash_pipe_bench.cpp)
target_link_libraries(mflash_pipe_bench PRIVATE mflash_cuda_pipe)

add_executable(mflash_e2e_sim bench/mflash_e2e_sim.cpp)
target_link_libraries(mflash_e2e_sim PRIVATE mflash_io mflash_prefetch)

add_executable(mflash_tests tests/mflash_tests.cpp)
target_link_libraries(mflash_tests PRIVATE mflash_io mflash_kv mflash_cuda_pipe mflash_prefetch mflash_gguf)
add_test(NAME mflash_unit_and_integration COMMAND mflash_tests)
