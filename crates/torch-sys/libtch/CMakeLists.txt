cmake_minimum_required(VERSION 3.8 FATAL_ERROR)
project(tch)

find_package(Torch REQUIRED)
find_program(CARGO_EXECUTABLE cargo)
if(NOT CARGO_EXECUTABLE)
  message(FATAL_ERROR "Cargo is required to generate the LibTorch bridge")
endif()

set(WORKSPACE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(GENERATOR_DIR "${WORKSPACE_DIR}/crates/tch-gen")
set(TCH_DECLARATIONS "${WORKSPACE_DIR}/third_party/pytorch/Declarations-v2.13.0.yaml"
    CACHE FILEPATH "PyTorch operator declarations for the LibTorch bridge")
set(GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(GENERATED_CPP "${GENERATED_DIR}/torch_api_generated.cpp")
set(GENERATED_HEADER "${GENERATED_DIR}/torch_api_generated.h")
add_custom_command(
  OUTPUT "${GENERATED_CPP}" "${GENERATED_HEADER}"
  COMMAND "${CARGO_EXECUTABLE}" run --locked -p tch-gen -- "${TCH_DECLARATIONS}" "${GENERATED_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${GENERATED_CPP}" "${GENERATED_HEADER}"
  WORKING_DIRECTORY "${WORKSPACE_DIR}"
  DEPENDS "${WORKSPACE_DIR}/Cargo.lock" "${GENERATOR_DIR}/Cargo.toml"
          "${TCH_DECLARATIONS}"
          "${GENERATOR_DIR}/src/main.rs" "${GENERATOR_DIR}/src/lib.rs"
          "${GENERATOR_DIR}/src/model.rs" "${GENERATOR_DIR}/src/args.rs"
  VERBATIM
)

add_library(tch STATIC torch_api.cpp "${GENERATED_CPP}" "${GENERATED_HEADER}")
target_include_directories(tch PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(tch "${TORCH_LIBRARIES}")
set_property(TARGET tch PROPERTY CXX_STANDARD 17)
install(TARGETS tch DESTINATION .)
