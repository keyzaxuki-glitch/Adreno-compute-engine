cmake_minimum_required(VERSION 3.20)

project(ACEExternalConsumer LANGUAGES CXX)

find_package(ACE 0.1 CONFIG REQUIRED)

add_executable(ace-external-consumer main.cpp)
target_compile_features(ace-external-consumer PRIVATE cxx_std_17)
target_link_libraries(ace-external-consumer PRIVATE ACE::Core)
