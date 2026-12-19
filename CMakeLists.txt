cmake_minimum_required(VERSION 3.12)
project(mandel_ray LANGUAGES CXX)

add_executable(mandel-ray src/mandel_ray.cpp)
target_compile_features(mandel-ray PRIVATE cxx_std_17)

if(MSVC)
    target_compile_options(mandel-ray PRIVATE /W4 /O2)
else()
    target_compile_options(mandel-ray PRIVATE -Wall -Wextra -O2)
endif()
