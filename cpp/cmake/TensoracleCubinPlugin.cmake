include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/TensoracleCuda.cmake")

function(tensoracle_add_cubin_plugin)
    cmake_parse_arguments(ARG "" "TARGET;TYPE;TENSORRT_ROOT;BUNDLE_ROOT" "SOURCES" ${ARGN})
    if(NOT ARG_TARGET OR NOT ARG_TENSORRT_ROOT OR NOT ARG_BUNDLE_ROOT OR NOT ARG_SOURCES)
        message(FATAL_ERROR "TARGET, TENSORRT_ROOT, BUNDLE_ROOT, and SOURCES are required")
    endif()
    if(NOT DEFINED ARG_TYPE)
        set(ARG_TYPE SHARED)
    endif()
    if(NOT ARG_TYPE MATCHES "^(SHARED|STATIC|OBJECT)$")
        message(FATAL_ERROR "TYPE must be SHARED, STATIC, or OBJECT")
    endif()

    if(WIN32)
        # CMake source lists use forward slashes, including paths supplied by a
        # native Windows caller rather than CMAKE_CURRENT_SOURCE_DIR.
        file(TO_CMAKE_PATH "${ARG_TENSORRT_ROOT}" ARG_TENSORRT_ROOT)
        file(TO_CMAKE_PATH "${ARG_BUNDLE_ROOT}" ARG_BUNDLE_ROOT)
        set(_tensoracle_sources)
        foreach(_source IN LISTS ARG_SOURCES)
            file(TO_CMAKE_PATH "${_source}" _source)
            list(APPEND _tensoracle_sources "${_source}")
        endforeach()
        set(ARG_SOURCES "${_tensoracle_sources}")
    endif()

    get_filename_component(_tensoracle_cpp "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    _tensoracle_find_cuda()
    # Honor this call's root even when an earlier configure cached another SDK.
    unset(TENSORACLE_NVINFER_INCLUDE)
    unset(TENSORACLE_NVINFER_INCLUDE CACHE)
    unset(TENSORACLE_NVINFER_LIBRARY)
    unset(TENSORACLE_NVINFER_LIBRARY CACHE)
    find_path(TENSORACLE_NVINFER_INCLUDE NvInfer.h
        PATHS "${ARG_TENSORRT_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
    set(_tensoracle_nvinfer_names nvinfer)
    if(WIN32)
        list(PREPEND _tensoracle_nvinfer_names nvinfer_11)
    endif()
    find_library(TENSORACLE_NVINFER_LIBRARY NAMES ${_tensoracle_nvinfer_names}
        PATHS "${ARG_TENSORRT_ROOT}/lib" "${ARG_TENSORRT_ROOT}/lib64"
        NO_DEFAULT_PATH REQUIRED)

    add_library(${ARG_TARGET} ${ARG_TYPE}
        ${ARG_SOURCES}
        "${_tensoracle_cpp}/src/cubin_plugin.cpp"
        "${ARG_BUNDLE_ROOT}/bundle.cpp")
    target_compile_features(${ARG_TARGET} PRIVATE cxx_std_17)
    if(NOT ARG_TYPE STREQUAL "SHARED")
        target_compile_definitions(${ARG_TARGET} PRIVATE TENSORACLE_EMBEDDED_BUNDLE)
    endif()
    target_compile_options(${ARG_TARGET} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wno-deprecated-declarations>)
    target_include_directories(${ARG_TARGET} PRIVATE
        "${_tensoracle_cpp}/include" "${TENSORACLE_NVINFER_INCLUDE}")
    target_link_libraries(${ARG_TARGET} PRIVATE
        "${TENSORACLE_NVINFER_LIBRARY}" tensoracle_internal_cuda_driver)
    # The target owns these paths. CMake 3.20 has no NO_CACHE find option.
    unset(TENSORACLE_NVINFER_INCLUDE CACHE)
    unset(TENSORACLE_NVINFER_LIBRARY CACHE)
    if(NOT WIN32)
        find_package(Threads REQUIRED)
        target_link_libraries(${ARG_TARGET} PRIVATE Threads::Threads)
    endif()
    set_target_properties(${ARG_TARGET} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
endfunction()
