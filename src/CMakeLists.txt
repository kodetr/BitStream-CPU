find_package(Threads REQUIRED)

add_library(bitstream-core STATIC
    bitstream-format.h
    bitstream-quant.h
    bitstream-quant.cpp
    bitstream-lut.h
    bitstream-lut.cpp
    bitstream-io.h
    bitstream-io.cpp
    bitstream-controller.h
    bitstream-split.h
    bitstream-split.cpp
    bitstream-runtime.h
    bitstream-runtime.cpp
)
target_include_directories(bitstream-core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(bitstream-core PUBLIC llama ggml Threads::Threads)
target_compile_features(bitstream-core PUBLIC cxx_std_17)

function(add_bitstream_tool name src)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE bitstream-core)
    target_compile_features(${name} PRIVATE cxx_std_17)
endfunction()

add_bitstream_tool(llama-bitstream-cli    bitstream-cli.cpp)
add_bitstream_tool(llama-bitstream-split  bitstream-split-main.cpp)
add_bitstream_tool(llama-bitstream-eval   bitstream-eval.cpp)
add_bitstream_tool(llama-bitstream-qbench bitstream-qbench.cpp)
add_bitstream_tool(llama-bitstream-e2e    bitstream-e2e-test.cpp)
add_bitstream_tool(llama-bitstream-bench  bitstream-bench.cpp)
target_include_directories(llama-bitstream-bench PRIVATE ${CMAKE_SOURCE_DIR}/engine/src)
