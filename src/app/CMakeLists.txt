add_library(echo_startup STATIC startup.cpp)
if (WIN32)
    target_compile_definitions(echo_startup PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif ()
echo_warnings(echo_startup)

function(echo_add_app target)
    add_executable(${target}
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/main.cpp"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/model_list.cpp"
        ${ARGN})
    target_link_libraries(${target} PRIVATE
        echo_http_server echo_inference echo_repl echo_startup echo_model_catalog)
    target_compile_definitions(${target} PRIVATE ECHO_VERSION="${PROJECT_VERSION}")
    if (WIN32)
        target_compile_definitions(${target} PRIVATE _WIN32_WINNT=0x0A00 NOMINMAX WIN32_LEAN_AND_MEAN)
        target_link_libraries(${target} PRIVATE echo_pull)
    endif ()
    echo_warnings(${target})
endfunction()

echo_add_app(elm)

if (WIN32)
    enable_language(RC)
    configure_file(elm.rc.in elm.rc @ONLY)
    target_sources(elm PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/elm.rc")
endif ()

add_custom_target(
    elm_resources
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:elm>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${PROJECT_SOURCE_DIR}/model_list.json"
        "${PROJECT_SOURCE_DIR}/model_info.json"
        "$<TARGET_FILE_DIR:elm>"
    VERBATIM
)
add_dependencies(elm elm_resources)

if (ECHO_WITH_OPENVINO)
    target_compile_definitions(elm PRIVATE ECHO_WITH_OPENVINO=1)
    target_link_libraries(elm PRIVATE echo_openvino)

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
            TARGET elm_resources POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${genai_dlls}
                ${tbb_dlls}
                "$<TARGET_FILE_DIR:elm>"
            VERBATIM
        )
        install(FILES ${genai_dlls} ${tbb_dlls} DESTINATION bin)
    endif ()
endif ()

install(TARGETS elm RUNTIME DESTINATION bin)
install(FILES "${PROJECT_SOURCE_DIR}/model_list.json" "${PROJECT_SOURCE_DIR}/model_info.json"
    DESTINATION bin)
