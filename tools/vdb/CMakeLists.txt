cmake_minimum_required(VERSION 3.20)
project(vork_vdb LANGUAGES CXX)
# Integrator supplies matching patched OpenVDB 13.1 and NanoVDB headers. No downloads.
find_package(OpenVDB 13.1 REQUIRED)
find_package(ZLIB REQUIRED)
find_path(BLOSC_INCLUDE_DIR blosc.h REQUIRED)
find_library(BLOSC_LIBRARY NAMES blosc REQUIRED)
find_path(NANOVDB_INCLUDE_DIR nanovdb/NanoVDB.h REQUIRED)

include(CMakePushCheckState)
include(CheckCXXSourceCompiles)
cmake_push_check_state(RESET)
if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(_vork_saved_cxx_standard_unset TRUE)
    set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT DEFINED CMAKE_TRY_COMPILE_CONFIGURATION AND CMAKE_BUILD_TYPE)
    set(_vork_saved_try_compile_config_unset TRUE)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${CMAKE_BUILD_TYPE}")
endif()
set(CMAKE_REQUIRED_LIBRARIES OpenVDB::openvdb ${BLOSC_LIBRARY} ZLIB::ZLIB)
unset(VORK_OPENVDB_HAS_STREAM_BOUNDS)
unset(VORK_OPENVDB_HAS_STREAM_BOUNDS CACHE)
check_cxx_source_compiles("
#include <openvdb/io/io.h>
#include <cstdint>
#include <sstream>
int main(int argc, char**) {
    if (argc > 1) {
        std::istringstream is;
        openvdb::io::checkStreamAvailable(is, uint64_t{0});
    }
    return 0;
}
" VORK_OPENVDB_HAS_STREAM_BOUNDS)
if(_vork_saved_try_compile_config_unset)
    unset(CMAKE_TRY_COMPILE_CONFIGURATION)
    unset(_vork_saved_try_compile_config_unset)
endif()
if(_vork_saved_cxx_standard_unset)
    unset(CMAKE_CXX_STANDARD)
    unset(_vork_saved_cxx_standard_unset)
endif()
cmake_pop_check_state()
set(_vork_openvdb_has_stream_bounds "${VORK_OPENVDB_HAS_STREAM_BOUNDS}")
unset(VORK_OPENVDB_HAS_STREAM_BOUNDS CACHE)
if(NOT _vork_openvdb_has_stream_bounds)
    message(FATAL_ERROR
        "OpenVDB ${OpenVDB_VERSION} is missing vork's stream-bounds patch "
        "(openvdb::io::checkStreamAvailable). Build patched OpenVDB via "
        "scripts/build-vdb or apply dist/vdb/patches before building vork-vdb.")
endif()
unset(_vork_openvdb_has_stream_bounds)
add_executable(vork-vdb main.cc)
target_compile_features(vork-vdb PRIVATE cxx_std_17)
target_compile_definitions(vork-vdb PRIVATE NANOVDB_USE_OPENVDB NANOVDB_USE_ZIP NANOVDB_USE_BLOSC)
target_include_directories(vork-vdb PRIVATE ${NANOVDB_INCLUDE_DIR} ${BLOSC_INCLUDE_DIR})
target_link_libraries(vork-vdb PRIVATE OpenVDB::openvdb ${BLOSC_LIBRARY} ZLIB::ZLIB)
install(TARGETS vork-vdb RUNTIME DESTINATION bin)
add_executable(vork-vdb-fixture EXCLUDE_FROM_ALL fixture.cc)
target_compile_features(vork-vdb-fixture PRIVATE cxx_std_17)
target_link_libraries(vork-vdb-fixture PRIVATE OpenVDB::openvdb ${BLOSC_LIBRARY} ZLIB::ZLIB)

add_executable(vork-vdb-witness EXCLUDE_FROM_ALL witness.cc)
target_compile_features(vork-vdb-witness PRIVATE cxx_std_17)
target_compile_definitions(vork-vdb-witness PRIVATE NANOVDB_USE_OPENVDB)
target_include_directories(vork-vdb-witness PRIVATE ${NANOVDB_INCLUDE_DIR})
target_link_libraries(vork-vdb-witness PRIVATE OpenVDB::openvdb ${BLOSC_LIBRARY} ZLIB::ZLIB)

include(CTest)
if(BUILD_TESTING)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/empty.nvdb" "")
    add_test(NAME reject_empty_nvdb COMMAND vork-vdb
        "${CMAKE_CURRENT_BINARY_DIR}/empty.nvdb" density f32)
    set_tests_properties(reject_empty_nvdb PROPERTIES WILL_FAIL TRUE TIMEOUT 5)

    add_executable(vork-vdb-testgen test_vdb.cc)
    target_compile_features(vork-vdb-testgen PRIVATE cxx_std_17)
    target_link_libraries(vork-vdb-testgen PRIVATE OpenVDB::openvdb ${BLOSC_LIBRARY} ZLIB::ZLIB)

    set(_vdb_cases "${CMAKE_CURRENT_BINARY_DIR}/test-cases")
    add_test(NAME generate_vdb_cases COMMAND vork-vdb-testgen "${_vdb_cases}")
    set_tests_properties(generate_vdb_cases PROPERTIES FIXTURES_SETUP vdb_cases TIMEOUT 10)

    add_test(NAME convert_valid_vdb COMMAND vork-vdb "${_vdb_cases}/valid.vdb" density f32)
    set_tests_properties(convert_valid_vdb PROPERTIES FIXTURES_REQUIRED vdb_cases TIMEOUT 5)

    add_test(NAME convert_instanced_vdb COMMAND vork-vdb "${_vdb_cases}/valid.vdb" density_inst f32)
    set_tests_properties(convert_instanced_vdb PROPERTIES FIXTURES_REQUIRED vdb_cases TIMEOUT 5)

    add_test(NAME convert_multileaf_vdb COMMAND vork-vdb "${_vdb_cases}/multileaf.vdb" density f32)
    set_tests_properties(convert_multileaf_vdb PROPERTIES FIXTURES_REQUIRED vdb_cases TIMEOUT 5)

    add_test(NAME convert_stream_vdb COMMAND vork-vdb "${_vdb_cases}/stream-valid.vdb" density f32)
    set_tests_properties(convert_stream_vdb PROPERTIES FIXTURES_REQUIRED vdb_cases TIMEOUT 5)

    add_test(NAME convert_unread_sibling_vdb COMMAND vork-vdb "${_vdb_cases}/unread-sibling.vdb" density f32)
    set_tests_properties(convert_unread_sibling_vdb PROPERTIES FIXTURES_REQUIRED vdb_cases TIMEOUT 5)

    add_test(NAME reject_corrupt_requested_sibling COMMAND vork-vdb "${_vdb_cases}/unread-sibling.vdb" unused f32)
    set_tests_properties(reject_corrupt_requested_sibling PROPERTIES
        FIXTURES_REQUIRED vdb_cases WILL_FAIL TRUE TIMEOUT 5)

    foreach(_case
        oom-issue-5711
        meta-count-oom
        meta-string-oom
        meta-value-oom
        grid-count-oom
        grid-backward-offset
        delayed-load-oom
        blosc-chunk-oom
        root-children-oom
        stream-second-grid-oom)
        add_test(NAME "reject_${_case}" COMMAND vork-vdb "${_vdb_cases}/${_case}.vdb" density f32)
        set_tests_properties("reject_${_case}" PROPERTIES
            FIXTURES_REQUIRED vdb_cases WILL_FAIL TRUE TIMEOUT 5)
    endforeach()
endif()
