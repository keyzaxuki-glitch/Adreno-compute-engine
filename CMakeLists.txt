cmake_minimum_required(VERSION 3.20)

project(AdrenoComputeEngine
    VERSION 0.1.0
    DESCRIPTION "Portable Vulkan compute foundation for Qualcomm Adreno GPUs"
    LANGUAGES CXX
)

option(ACE_BUILD_DEVICE_INFO "Build the Vulkan device information utility" ON)
option(ACE_BUILD_BUFFER_TEST "Build the staged GPU buffer-copy test" ON)
option(ACE_BUILD_COMPUTE_TEST "Build the SPIR-V vector-add compute test and benchmark" ON)

find_package(Vulkan 1.1 REQUIRED)

add_library(ace_options INTERFACE)
target_compile_features(ace_options INTERFACE cxx_std_17)

if(MSVC)
    target_compile_options(ace_options INTERFACE /W4 /permissive-)
else()
    target_compile_options(ace_options INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_library(ace_core
    src/error.cpp
    src/vulkan_context.cpp
    src/buffer.cpp
    src/compute_pipeline.cpp
    src/profiler.cpp
)

target_include_directories(ace_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(ace_core PUBLIC Vulkan::Vulkan ace_options)

if(ACE_BUILD_DEVICE_INFO)
    add_executable(ace-device-info src/main.cpp)
    target_link_libraries(ace-device-info PRIVATE ace_core ace_options)
endif()

if(ACE_BUILD_BUFFER_TEST)
    add_executable(ace-buffer-test tests/buffer_roundtrip.cpp)
    target_link_libraries(ace-buffer-test PRIVATE ace_core ace_options)
endif()

if(ACE_BUILD_COMPUTE_TEST)
    find_program(GLSLANG_VALIDATOR NAMES glslangValidator REQUIRED)

    set(ACE_SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    set(ACE_VECTOR_ADD_SPIRV "${ACE_SHADER_OUTPUT_DIR}/vector_add.spv")

    add_custom_command(
        OUTPUT "${ACE_VECTOR_ADD_SPIRV}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ACE_SHADER_OUTPUT_DIR}"
        COMMAND ${GLSLANG_VALIDATOR}
                --target-env vulkan1.1
                -V
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/vector_add.comp"
                -o "${ACE_VECTOR_ADD_SPIRV}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/vector_add.comp"
        COMMENT "Compiling vector_add.comp to Vulkan 1.1 SPIR-V"
        VERBATIM
    )

    add_custom_target(ace-shaders DEPENDS "${ACE_VECTOR_ADD_SPIRV}")

    add_executable(ace-vector-add-test tests/vector_add.cpp)
    add_dependencies(ace-vector-add-test ace-shaders)
    target_link_libraries(ace-vector-add-test PRIVATE ace_core ace_options)
    target_compile_definitions(ace-vector-add-test PRIVATE
        ACE_VECTOR_ADD_SPIRV_PATH="${ACE_VECTOR_ADD_SPIRV}"
    )

    add_executable(ace-vector-add-bench benchmarks/vector_add_bench.cpp)
    add_dependencies(ace-vector-add-bench ace-shaders)
    target_link_libraries(ace-vector-add-bench PRIVATE ace_core ace_options)
    target_compile_definitions(ace-vector-add-bench PRIVATE
        ACE_VECTOR_ADD_SPIRV_PATH="${ACE_VECTOR_ADD_SPIRV}"
    )
endif()

include(GNUInstallDirs)

install(TARGETS ace_core
    EXPORT ACETargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(ACE_BUILD_DEVICE_INFO)
    install(TARGETS ace-device-info RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(ACE_BUILD_BUFFER_TEST)
    install(TARGETS ace-buffer-test RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(ACE_BUILD_COMPUTE_TEST)
    install(TARGETS ace-vector-add-test ace-vector-add-bench
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES "${ACE_VECTOR_ADD_SPIRV}"
            DESTINATION ${CMAKE_INSTALL_DATADIR}/ace/shaders)
endif()

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
