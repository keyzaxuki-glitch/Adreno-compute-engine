cmake_minimum_required(VERSION 3.20)

project(AdrenoComputeEngine
    VERSION 0.1.0
    DESCRIPTION "Portable Vulkan compute foundation for Qualcomm Adreno GPUs"
    LANGUAGES CXX
)

option(ACE_BUILD_DEVICE_INFO "Build the Vulkan device information utility" ON)
option(ACE_BUILD_BUFFER_TEST "Build the host-visible buffer round-trip test" ON)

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

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
