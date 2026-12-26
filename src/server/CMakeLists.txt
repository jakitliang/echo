add_library(
    echo_http_server STATIC
    http_server.cpp
    session.cpp
    session_response.cpp
)
target_include_directories(echo_http_server SYSTEM PRIVATE "${boost_SOURCE_DIR}")
target_compile_definitions(
    echo_http_server PRIVATE
    BOOST_ERROR_CODE_HEADER_ONLY
    BOOST_ASIO_NO_DEPRECATED
)
target_link_libraries(echo_http_server PRIVATE echo_protocol echo_inference)

if (WIN32)
    target_compile_definitions(
        echo_http_server PRIVATE
        _WIN32_WINNT=0x0A00
        NOMINMAX
        WIN32_LEAN_AND_MEAN
    )
    target_link_libraries(echo_http_server PRIVATE ws2_32 mswsock)
endif ()

echo_warnings(echo_http_server)
