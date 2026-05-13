cmake_minimum_required(VERSION 3.16)
project(mini-infer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Platform-specific flags
if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(-Wall -Wextra -O2)
endif()

# Optional OpenMP for parallelism
find_package(OpenMP)

# Source files
set(SOURCES
    src/core/tensor.cpp
    src/core/ops.cpp
    src/tokenizer/tokenizer.cpp
    src/models/gpt2.cpp
    src/main.cpp
)

add_executable(mini-infer ${SOURCES})

target_include_directories(mini-infer PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(mini-infer PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(mini-infer PRIVATE USE_OPENMP)
endif()

# Export model weights tool
add_executable(export-model tools/export_model.cpp)
target_include_directories(export-model PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Install
install(TARGETS mini-infer RUNTIME DESTINATION bin)
