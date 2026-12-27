add_library(
    echo_protocol
    protocol.cpp
    response.cpp
)
target_link_libraries(echo_protocol PUBLIC echo_chat)
echo_warnings(echo_protocol)
