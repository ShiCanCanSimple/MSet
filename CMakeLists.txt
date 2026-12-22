cmake_minimum_required(VERSION 3.12)
project(mandel_ray LANGUAGES CXX)

add_executable(mandel-ray src/mandel_ray.cpp)
target_compile_features(mandel-ray PRIVATE cxx_std_17)

if(MSVC)
    target_compile_options(mandel-ray PRIVATE /W4 /O2)
else()
    target_compile_options(mandel-ray PRIVATE -Wall -Wextra -O2)
endif()

find_path(MPFR_INCLUDE_DIR NAMES mpfr.h)
find_library(MPFR_LIBRARY NAMES mpfr)
find_path(GMP_INCLUDE_DIR NAMES gmp.h)
find_library(GMP_LIBRARY NAMES gmp)
find_library(GMPXX_LIBRARY NAMES gmpxx)

if(NOT MPFR_INCLUDE_DIR OR NOT MPFR_LIBRARY OR
   NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY OR NOT GMPXX_LIBRARY)
    message(FATAL_ERROR
        "mandel-ray-mpfr, mandel-ray-landpoint and binfrac require MPFR/GMP "
        "development files "
        "(mpfr.h, gmp.h, gmpxx.h, libmpfr, libgmp, libgmpxx).")
endif()

add_executable(binfrac src/binfrac.cpp)
target_compile_features(binfrac PRIVATE cxx_std_17)
target_include_directories(binfrac PRIVATE
    ${GMP_INCLUDE_DIR})
target_link_libraries(binfrac PRIVATE
    ${GMPXX_LIBRARY}
    ${GMP_LIBRARY})

if(MSVC)
    target_compile_options(binfrac PRIVATE /W4 /O2)
else()
    target_compile_options(binfrac PRIVATE -Wall -Wextra -O2)
endif()

add_executable(mandel-ray-mpfr src/mandel_ray_mpfr.cpp)
target_compile_features(mandel-ray-mpfr PRIVATE cxx_std_17)
target_include_directories(mandel-ray-mpfr PRIVATE
    ${MPFR_INCLUDE_DIR}
    ${GMP_INCLUDE_DIR})
target_link_libraries(mandel-ray-mpfr PRIVATE
    ${MPFR_LIBRARY}
    ${GMP_LIBRARY})

if(MSVC)
    target_compile_options(mandel-ray-mpfr PRIVATE /W4 /O2)
else()
    target_compile_options(mandel-ray-mpfr PRIVATE -Wall -Wextra -O2)
endif()

add_executable(mandel-ray-irrational src/mandel_ray_irrational.cpp)
target_compile_features(mandel-ray-irrational PRIVATE cxx_std_17)
target_include_directories(mandel-ray-irrational PRIVATE
    ${MPFR_INCLUDE_DIR}
    ${GMP_INCLUDE_DIR})
target_link_libraries(mandel-ray-irrational PRIVATE
    ${MPFR_LIBRARY}
    ${GMP_LIBRARY})

if(MSVC)
    target_compile_options(mandel-ray-irrational PRIVATE /W4 /O2)
else()
    target_compile_options(mandel-ray-irrational PRIVATE -Wall -Wextra -O2)
endif()

add_executable(mandel-ray-landpoint src/mandel_ray_landpoint.cpp)
target_compile_features(mandel-ray-landpoint PRIVATE cxx_std_17)
target_include_directories(mandel-ray-landpoint PRIVATE
    ${MPFR_INCLUDE_DIR}
    ${GMP_INCLUDE_DIR})
target_link_libraries(mandel-ray-landpoint PRIVATE
    ${MPFR_LIBRARY}
    ${GMP_LIBRARY})

if(MSVC)
    target_compile_options(mandel-ray-landpoint PRIVATE /W4 /O2)
else()
    target_compile_options(mandel-ray-landpoint PRIVATE -Wall -Wextra -O2)
endif()

add_executable(mandel-ray-angles src/mandel_ray_angles.cpp)
target_compile_features(mandel-ray-angles PRIVATE cxx_std_17)
target_include_directories(mandel-ray-angles PRIVATE
    ${GMP_INCLUDE_DIR})
target_link_libraries(mandel-ray-angles PRIVATE
    ${GMPXX_LIBRARY}
    ${GMP_LIBRARY})

if(MSVC)
    target_compile_options(mandel-ray-angles PRIVATE /W4 /O2)
else()
    target_compile_options(mandel-ray-angles PRIVATE -Wall -Wextra -O2)
endif()

find_package(Threads REQUIRED)

add_executable(mandel-ray-anim
    src/mandel_ray_anim.cpp
    src/mandelbrot_render.cpp)
target_compile_features(mandel-ray-anim PRIVATE cxx_std_17)
target_include_directories(mandel-ray-anim PRIVATE
    ${MPFR_INCLUDE_DIR}
    ${GMP_INCLUDE_DIR})
target_link_libraries(mandel-ray-anim PRIVATE
    ${MPFR_LIBRARY}
    ${GMP_LIBRARY}
    Threads::Threads)

option(MANDEL_RAY_BUILD_VIEWER "Build the FLTK trajectory viewer" ON)
option(MANDEL_RAY_ENABLE_CUDA
    "Build M-set rendering targets with CUDA when a toolkit is found" ON)

# CUDA is detected once and then used by both the trajectory viewer and the
# animation tool, which share the same M-set renderer.
set(MANDEL_RAY_RENDER_CUDA_ENABLED OFF)
if(MANDEL_RAY_ENABLE_CUDA)
    if(CMAKE_VERSION VERSION_LESS 3.17)
        message(STATUS
            "CUDA acceleration needs CMake 3.17 or newer; "
            "building the M-set renderer with the CPU fallback.")
    else()
        find_program(MANDEL_RAY_NVCC_EXECUTABLE NAMES nvcc
            HINTS "$ENV{CUDA_PATH}" "$ENV{CUDA_HOME}"
                  "$ENV{CUDA_ROOT}" /usr/local/cuda /opt/cuda
            PATH_SUFFIXES bin)
        if(MANDEL_RAY_NVCC_EXECUTABLE AND
           NOT CMAKE_CUDA_COMPILER)
            set(CMAKE_CUDA_COMPILER
                "${MANDEL_RAY_NVCC_EXECUTABLE}"
                CACHE FILEPATH "CUDA compiler" FORCE)
        endif()

        include(CheckLanguage)
        check_language(CUDA)
        if(CMAKE_CUDA_COMPILER)
            enable_language(CUDA)
            if(NOT CUDAToolkit_ROOT AND
               CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
                set(CUDAToolkit_ROOT
                    "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
            endif()
            find_package(CUDAToolkit QUIET)
            if(TARGET CUDA::cudart)
                set(MANDEL_RAY_RENDER_CUDA_ENABLED ON)
            endif()
        endif()

        if(MANDEL_RAY_RENDER_CUDA_ENABLED)
            message(STATUS
                "CUDA acceleration enabled for M-set rendering.")
            if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
                if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
                    set(CMAKE_CUDA_ARCHITECTURES "52-virtual"
                        CACHE STRING
                        "CUDA architectures; PTX for broad device support")
                else()
                    set(CMAKE_CUDA_ARCHITECTURES "52"
                        CACHE STRING "CUDA architectures")
                endif()
            endif()
        else()
            message(STATUS
                "CUDA toolkit not found; building the M-set renderer with "
                "the CPU fallback. Configure with "
                "-DMANDEL_RAY_ENABLE_CUDA=OFF to silence this.")
        endif()
    endif()
endif()

if(MSVC)
    target_compile_options(mandel-ray-anim PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/O2>)
else()
    target_compile_options(mandel-ray-anim PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-O2>)
endif()
if(MANDEL_RAY_RENDER_CUDA_ENABLED)
    target_sources(mandel-ray-anim PRIVATE src/mandelbrot_cuda.cu)
    set_target_properties(mandel-ray-anim PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(mandel-ray-anim
        PRIVATE MANDEL_RAY_WITH_CUDA=1)
    target_link_libraries(mandel-ray-anim PRIVATE CUDA::cudart)
endif()

if(MANDEL_RAY_BUILD_VIEWER)
    set(FLTK_ROOT "" CACHE PATH "Prefix containing FLTK headers and libraries")
    find_path(FLTK_INCLUDE_DIR NAMES FL/Fl.H
        HINTS "${FLTK_ROOT}" "$ENV{FLTK_ROOT}"
        PATH_SUFFIXES include)
    find_library(FLTK_LIBRARY NAMES fltk
        HINTS "${FLTK_ROOT}" "$ENV{FLTK_ROOT}"
        PATH_SUFFIXES lib)

    set(VIEWER_EXTRA_LIBRARIES)
    set(VIEWER_MISSING_LIBRARIES)

    if(FLTK_INCLUDE_DIR AND FLTK_LIBRARY)
        if(UNIX AND NOT APPLE)
            foreach(lib Xft fontconfig Xinerama Xext X11 Xrender Xcursor Xfixes)
                find_library(FLTK_LIB_${lib} NAMES ${lib}
                    HINTS "${FLTK_ROOT}" "$ENV{FLTK_ROOT}"
                    PATH_SUFFIXES lib)
                if(FLTK_LIB_${lib})
                    list(APPEND VIEWER_EXTRA_LIBRARIES ${FLTK_LIB_${lib}})
                else()
                    list(APPEND VIEWER_MISSING_LIBRARIES ${lib})
                endif()
            endforeach()
            find_package(Threads REQUIRED)
            list(APPEND VIEWER_EXTRA_LIBRARIES
                Threads::Threads ${CMAKE_DL_LIBS} m)
        endif()

        if(VIEWER_MISSING_LIBRARIES)
            message(WARNING
                "FLTK was found, but these required X11 libraries are missing: "
                "${VIEWER_MISSING_LIBRARIES}. Skipping mandel-ray-view.")
        else()
            set(VIEWER_SOURCES
                src/mandel_ray_view.cpp
                src/mandel_ray_infer.cpp
                src/mandelbrot_render.cpp)
            if(MANDEL_RAY_RENDER_CUDA_ENABLED)
                list(APPEND VIEWER_SOURCES src/mandelbrot_cuda.cu)
            endif()

            add_executable(mandel-ray-view ${VIEWER_SOURCES})
            target_compile_features(mandel-ray-view PRIVATE cxx_std_17)
            target_include_directories(mandel-ray-view SYSTEM PRIVATE
                ${FLTK_INCLUDE_DIR}
                ${MPFR_INCLUDE_DIR}
                ${GMP_INCLUDE_DIR})
            target_link_libraries(mandel-ray-view PRIVATE
                ${FLTK_LIBRARY}
                ${VIEWER_EXTRA_LIBRARIES}
                ${MPFR_LIBRARY}
                ${GMP_LIBRARY})
            if(MANDEL_RAY_RENDER_CUDA_ENABLED)
                set_target_properties(mandel-ray-view PROPERTIES
                    CUDA_STANDARD 17
                    CUDA_STANDARD_REQUIRED ON)
                target_compile_definitions(mandel-ray-view
                    PRIVATE MANDEL_RAY_WITH_CUDA=1)
                target_link_libraries(mandel-ray-view PRIVATE CUDA::cudart)
            endif()
            if(MSVC)
                target_compile_options(mandel-ray-view PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/W4>
                    $<$<COMPILE_LANGUAGE:CXX>:/O2>)
            else()
                target_compile_options(mandel-ray-view PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
                    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                    $<$<COMPILE_LANGUAGE:CXX>:-O2>)
            endif()
        endif()
    else()
        message(STATUS
            "FLTK not found; skipping mandel-ray-view. "
            "Install libfltk1.3-dev or configure with -DFLTK_ROOT=<prefix>.")
    endif()
endif()
