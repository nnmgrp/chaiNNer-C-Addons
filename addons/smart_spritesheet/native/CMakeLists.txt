cmake_minimum_required(VERSION 3.16)
project(smart_spritesheet LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

add_library(smart_spritesheet SHARED smart_spritesheet.cpp)
target_include_directories(smart_spritesheet PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(MSVC)
    target_compile_options(smart_spritesheet PRIVATE /O2 /W4 /EHsc)
else()
    target_compile_options(smart_spritesheet PRIVATE -O3 -Wall -Wextra)
    find_package(Threads REQUIRED)
    target_link_libraries(smart_spritesheet PRIVATE Threads::Threads)
endif()
