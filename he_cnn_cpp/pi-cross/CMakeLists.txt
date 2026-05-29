# Standalone build for the three client binaries: keygen, encrypt, decrypt.
#
# Used by pi-cross/Dockerfile to build the binaries against a from-source
# OpenFHE install inside an arm64 container, independent of the parent
# he_cnn_cpp project. The .cpp sources are copied in by the Dockerfile.

cmake_minimum_required(VERSION 3.16.3)
project(he_cnn_client CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenFHE CONFIG REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenFHE_CXX_FLAGS}")

include_directories(${OpenFHE_INCLUDE})
include_directories(${OpenFHE_INCLUDE}/third-party/include)
include_directories(${OpenFHE_INCLUDE}/core)
include_directories(${OpenFHE_INCLUDE}/pke)
include_directories(${OpenFHE_INCLUDE}/binfhe)

link_directories(${OpenFHE_LIBDIR})

if(UNIX AND NOT APPLE)
    add_link_options(-Wl,--no-as-needed)
endif()

set(CMAKE_EXE_LINKER_FLAGS "${OpenFHE_EXE_LINKER_FLAGS}")

add_executable(he_cnn_client_keygen  src/main_client_keygen.cpp)
add_executable(he_cnn_client_encrypt src/main_client_encrypt.cpp)
add_executable(he_cnn_client_decrypt src/main_client_decrypt.cpp)
target_link_libraries(he_cnn_client_keygen  ${OpenFHE_SHARED_LIBRARIES})
target_link_libraries(he_cnn_client_encrypt ${OpenFHE_SHARED_LIBRARIES})
target_link_libraries(he_cnn_client_decrypt ${OpenFHE_SHARED_LIBRARIES})
