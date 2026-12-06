cmake_minimum_required(VERSION 3.22)

#
# This file is generated only once,
# and is not re-generated if converter is called multiple times.
#
# User is free to modify the file as much as necessary
#

# Setup compiler settings
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)


# Define the build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug")
endif()

# Set the project name
set(CMAKE_PROJECT_NAME MPU6050_probe)

# Enable compile command to ease indexing with e.g. clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS TRUE)

# Core project settings
project(${CMAKE_PROJECT_NAME})
message("Build type: " ${CMAKE_BUILD_TYPE})

# Enable CMake support for ASM and C languages
enable_language(C ASM)

# Create an executable object type
add_executable(${CMAKE_PROJECT_NAME})

# Add STM32CubeMX generated sources
add_subdirectory(cmake/stm32cubemx)

# Link directories setup
target_link_directories(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined library search paths
)

# Add sources to executable
target_sources(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user sources here

)

# Add include paths
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined include paths
)

# ---- App/ modules ----
file(GLOB_RECURSE APP_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/App/*.c)
target_sources(${CMAKE_PROJECT_NAME} PRIVATE ${APP_SOURCES})
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/App)

# Add project symbols (macros)
target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined symbols
)

# ---- optional: 1D CNN from ST Edge AI Core (M6c). Local only: ST's generated code and runtime library
# are under ST licence SLA0044 and are NOT in this repository. Without these two variables nothing changes.
#   cmake ... -DST_EDGEAI_DIR=$HOME/stedgeai-4.1.0 -DST_EDGEAI_GEN_DIR=<dir with network.c, network_data.c, network.h>
#             [-DIMU_CNN_SELFTEST_HEADER=<file made by tools/imu_cnn_selftest_gen.py>]
set(ST_EDGEAI_DIR "" CACHE PATH "ST Edge AI Core install directory (contains 4.1/Middlewares/ST/AI)")
set(ST_EDGEAI_GEN_DIR "" CACHE PATH "directory with the generated network.c, network_data.c, network.h")
set(IMU_CNN_SELFTEST_HEADER "" CACHE FILEPATH "optional: header for the on-board CNN self-test")
set(IMU_CNN_LIBS "")
if(ST_EDGEAI_DIR AND ST_EDGEAI_GEN_DIR)
    set(ST_AI_DIR ${ST_EDGEAI_DIR}/4.1/Middlewares/ST/AI)
    message(STATUS "ST Edge AI model: ${ST_EDGEAI_GEN_DIR}, runtime ${ST_AI_DIR}")
    target_sources(${CMAKE_PROJECT_NAME} PRIVATE ${ST_EDGEAI_GEN_DIR}/network.c ${ST_EDGEAI_GEN_DIR}/network_data.c)
    target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE ${ST_EDGEAI_GEN_DIR} ${ST_AI_DIR}/Inc)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE IMU_CNN_ST=1)
    set(IMU_CNN_LIBS ${ST_AI_DIR}/Lib/GCC/ARMCortexM7/NetworkRuntime1210_CM7_GCC.a)
    if(IMU_CNN_SELFTEST_HEADER)
        target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE IMU_CNN_SELFTEST_HEADER_PATH="${IMU_CNN_SELFTEST_HEADER}")
    endif()
endif()

# Remove wrong libob.a library dependency when using cpp files
list(REMOVE_ITEM CMAKE_C_IMPLICIT_LINK_LIBRARIES ob)

# Add linked libraries
target_link_libraries(${CMAKE_PROJECT_NAME}
    stm32cubemx

    # Add user defined libraries
    m   # sqrtf in App/classify
    ${IMU_CNN_LIBS}   # ST runtime library, only when ST_EDGEAI_DIR is set
)
