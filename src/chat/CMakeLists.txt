add_library(echo_chat STATIC codec.cpp lfm25.cpp lfm3.cpp minicpm5.cpp runtime.cpp)
target_link_libraries(echo_chat PUBLIC echo_inference_types)
echo_warnings(echo_chat)
