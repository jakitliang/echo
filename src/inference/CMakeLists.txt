add_library(echo_inference_types INTERFACE)
target_include_directories(echo_inference_types INTERFACE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(echo_inference_types INTERFACE nlohmann_json::nlohmann_json)

add_library(
    echo_model STATIC
    model_catalog.cpp
    model_library.cpp
    npu_context.cpp
)
target_link_libraries(echo_model PUBLIC echo_inference_types PRIVATE echo_model_catalog)
echo_warnings(echo_model)

add_library(echo_inference STATIC generation.cpp)
target_link_libraries(echo_inference PUBLIC echo_model PRIVATE Threads::Threads)
echo_warnings(echo_inference)

if (ECHO_WITH_OPENVINO)
    add_library(echo_openvino STATIC openvino_backend.cpp)
    target_link_libraries(echo_openvino PUBLIC echo_model PRIVATE openvino::genai)
    if (WIN32)
        target_compile_definitions(echo_openvino PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif ()
    echo_warnings(echo_openvino)
endif ()
