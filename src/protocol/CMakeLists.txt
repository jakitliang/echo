add_library(
    echo_protocol
    protocol.cpp
    output_parser.cpp
    response.cpp
)
target_link_libraries(echo_protocol PUBLIC echo_inference_types)
echo_warnings(echo_protocol)
