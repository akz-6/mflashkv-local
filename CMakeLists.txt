cmake_minimum_required(VERSION 3.20)
project(mflashkv_local LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

add_library(mflash_io STATIC
    src/mflash_io_win.cpp
)
target_include_directories(mflash_io PUBLIC include)

if(WIN32)
    target_compile_definitions(mflash_io PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00)
    target_link_libraries(mflash_io PUBLIC kernel32 onecore)
endif()

if(MSVC)
    target_compile_options(mflash_io PRIVATE /O2 /W3)
endif()

add_library(mflash_kv STATIC
    src/mflash_kv.cpp
)
target_include_directories(mflash_kv PUBLIC include)
target_link_libraries(mflash_kv PUBLIC mflash_io)
if(MSVC)
    target_compile_options(mflash_kv PRIVATE /O2 /W3)
endif()

add_library(mflash_cuda_pipe STATIC
    src/mflash_cuda_pipe.cpp
)
target_include_directories(mflash_cuda_pipe PUBLIC include)
target_link_libraries(mflash_cuda_pipe PUBLIC mflash_io)
if(MSVC)
    target_compile_options(mflash_cuda_pipe PRIVATE /O2 /W3)
endif()

add_library(mflash_prefetch STATIC
    src/mflash_prefetch.cpp
)
target_include_directories(mflash_prefetch PUBLIC include)
if(MSVC)
    target_compile_options(mflash_prefetch PRIVATE /arch:AVX2 /O2 /W3)
endif()

add_library(mflash_runtime STATIC
    src/mflash_gguf.cpp
    src/mflash_runtime.cpp
)
target_include_directories(mflash_runtime PUBLIC include)
target_link_libraries(mflash_runtime PUBLIC mflash_io mflash_kv mflash_cuda_pipe mflash_prefetch)
if(MSVC)
    target_compile_options(mflash_runtime PRIVATE /O2 /W3)
endif()

add_executable(mflash_bench src/mflash_bench.cpp)
target_link_libraries(mflash_bench PRIVATE mflash_io)

add_executable(mflash_pack src/mflash_pack.cpp)
target_link_libraries(mflash_pack PRIVATE mflash_runtime)

add_executable(mflash_kv_test src/mflash_kv_test.cpp)
target_link_libraries(mflash_kv_test PRIVATE mflash_kv)

add_executable(mflash_pipe_bench src/mflash_pipe_bench.cpp)
target_link_libraries(mflash_pipe_bench PRIVATE mflash_cuda_pipe)

add_executable(mflash_e2e_sim src/mflash_e2e_sim.cpp)
target_link_libraries(mflash_e2e_sim PRIVATE mflash_io mflash_kv mflash_cuda_pipe mflash_prefetch)

add_executable(mflash_gguf_stream src/mflash_gguf_stream.cpp)
target_link_libraries(mflash_gguf_stream PRIVATE mflash_runtime)

add_executable(mflash_tests src/mflash_tests.cpp)
target_link_libraries(mflash_tests PRIVATE mflash_runtime)
add_test(NAME mflash_unit_and_integration COMMAND mflash_tests)
