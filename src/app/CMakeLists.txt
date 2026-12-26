add_library(echo_startup STATIC startup.cpp)
if (WIN32)
    target_compile_definitions(echo_startup PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif ()
echo_warnings(echo_startup)

function(echo_add_app target)
    add_executable(${target} "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/main.cpp" ${ARGN})
    target_link_libraries(${target} PRIVATE echo_http_server echo_inference echo_startup)
    if (WIN32)
        target_compile_definitions(${target} PRIVATE _WIN32_WINNT=0x0A00 NOMINMAX WIN32_LEAN_AND_MEAN)
    endif ()
    echo_warnings(${target})
endfunction()

echo_add_app(echo_server)

if (WIN32)
    enable_language(RC)
    configure_file(echo_server.rc.in echo_server.rc @ONLY)
    target_sources(echo_server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/echo_server.rc")
endif ()

add_custom_target(
    echo_server_resources
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:echo_server>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${PROJECT_SOURCE_DIR}/model_list.json"
        "$<TARGET_FILE_DIR:echo_server>"
    VERBATIM
)
add_dependencies(echo_server echo_server_resources)

if (ECHO_WITH_OPENVINO)
    target_compile_definitions(echo_server PRIVATE ECHO_WITH_OPENVINO=1)
    target_link_libraries(echo_server PRIVATE echo_openvino)

    if (WIN32)
        get_target_property(genai_release_dll openvino::genai IMPORTED_LOCATION_RELEASE)
        get_filename_component(genai_dll_dir "${genai_release_dll}" DIRECTORY)
        get_filename_component(genai_runtime_dir "${OpenVINOGenAI_DIR}/.." ABSOLUTE)
        file(GLOB genai_dlls CONFIGURE_DEPENDS "${genai_dll_dir}/*.dll")
        file(GLOB tbb_dlls CONFIGURE_DEPENDS "${genai_runtime_dir}/3rdparty/tbb/bin/*.dll")
        list(FILTER tbb_dlls EXCLUDE REGEX "_debug\\.dll$")

        if (NOT EXISTS "${genai_dll_dir}/openvino_tokenizers.dll" OR NOT tbb_dlls)
            message(FATAL_ERROR "The Windows OpenVINO GenAI SDK must include tokenizer and TBB DLLs")
        endif ()

        add_custom_command(
            TARGET echo_server_resources POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${genai_dlls}
                ${tbb_dlls}
                "$<TARGET_FILE_DIR:echo_server>"
            VERBATIM
        )
        install(FILES ${genai_dlls} ${tbb_dlls} DESTINATION bin)
    endif ()
endif ()

install(TARGETS echo_server RUNTIME DESTINATION bin)
install(FILES "${PROJECT_SOURCE_DIR}/model_list.json" DESTINATION bin)
install(FILES "${PROJECT_SOURCE_DIR}/model_info.json" DESTINATION .)
