add_library(echo_model_catalog STATIC catalog.cpp)
target_include_directories(echo_model_catalog PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(echo_model_catalog PUBLIC nlohmann_json::nlohmann_json)
echo_warnings(echo_model_catalog)
