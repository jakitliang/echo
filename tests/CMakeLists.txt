if (ECHO_WITH_OPENVINO)
    add_executable(echo_backend_probe backend_probe.cpp)
    target_link_libraries(echo_backend_probe PRIVATE echo_protocol echo_openvino echo_startup)

    add_executable(echo_genai_probe genai_probe.cpp)
    target_link_libraries(echo_genai_probe PRIVATE nlohmann_json::nlohmann_json openvino::genai echo_startup)

    if (WIN32)
        target_compile_definitions(echo_backend_probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_compile_definitions(echo_genai_probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif ()
    echo_warnings(echo_backend_probe)
    echo_warnings(echo_genai_probe)
endif ()

if (NOT ECHO_BUILD_TESTS)
    return()
endif ()

add_executable(echo_core_tests core_tests.cpp)
target_link_libraries(echo_core_tests PRIVATE echo_core)
add_test(NAME core COMMAND echo_core_tests)

add_executable(echo_protocol_tests protocol_tests.cpp)
target_link_libraries(echo_protocol_tests PRIVATE echo_protocol echo_model)
add_test(NAME protocol COMMAND echo_protocol_tests)

add_executable(echo_model_metadata_tests model_metadata_tests.cpp)
target_link_libraries(echo_model_metadata_tests PRIVATE echo_model)
echo_warnings(echo_model_metadata_tests)
add_test(NAME model_metadata COMMAND echo_model_metadata_tests)

find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    echo_add_app(echo_transport_fixture transport_backend.cpp)
    target_compile_definitions(echo_transport_fixture PRIVATE ECHO_TRANSPORT_FIXTURE=1)
    add_test(
        NAME transport
        COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/transport_tests.py"
            $<TARGET_FILE:echo_transport_fixture>
    )
    set_tests_properties(transport PROPERTIES TIMEOUT 90)
    add_test(NAME repl COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/repl_tests.py" $<TARGET_FILE:echo_transport_fixture>)
    set_tests_properties(repl PROPERTIES TIMEOUT 60)
    add_test(NAME model_list COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/list_tests.py" $<TARGET_FILE:elm>)
    set_tests_properties(model_list PROPERTIES TIMEOUT 60)
    if (WIN32)
        add_test(NAME pull COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/pull_tests.py" $<TARGET_FILE:elm>)
        set_tests_properties(pull PROPERTIES TIMEOUT 60)
    endif ()
else ()
    message(STATUS "Python3 not found: transport integration tests are unavailable")
endif ()

add_executable(echo_context_capacity_tests context_capacity_tests.cpp)
target_link_libraries(echo_context_capacity_tests PRIVATE echo_model)
echo_warnings(echo_context_capacity_tests)
add_test(NAME context_capacity COMMAND echo_context_capacity_tests)
