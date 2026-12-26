add_library(
    echo_core
    cancellation.cpp
    request.cpp
)
target_include_directories(echo_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
echo_warnings(echo_core)
