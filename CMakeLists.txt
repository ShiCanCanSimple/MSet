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

if(NOT MPFR_INCLUDE_DIR OR NOT MPFR_LIBRARY OR
   NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY)
    message(FATAL_ERROR
        "mandel-ray-mpfr requires MPFR and GMP development files "
        "(mpfr.h, gmp.h, libmpfr, libgmp).")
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

option(MANDEL_RAY_BUILD_VIEWER "Build the FLTK trajectory viewer" ON)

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
            add_executable(mandel-ray-view src/mandel_ray_view.cpp)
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
            if(MSVC)
                target_compile_options(mandel-ray-view PRIVATE /W4 /O2)
            else()
                target_compile_options(mandel-ray-view PRIVATE -Wall -Wextra -O2)
            endif()
        endif()
    else()
        message(STATUS
            "FLTK not found; skipping mandel-ray-view. "
            "Install libfltk1.3-dev or configure with -DFLTK_ROOT=<prefix>.")
    endif()
endif()
