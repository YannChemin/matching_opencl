# libmatchcl: learned image matching (RoMa, RoMa v2's refiners, Efficient
# LoFTR, MatchAnything, DISK + AdaLAM) and robust estimation with OpenCL.
# SPDX-License-Identifier: Unlicense
cmake_minimum_required(VERSION 3.16)
project(matchcl VERSION 0.1.2 LANGUAGES C)

include(GNUInstallDirs)
set(SOVERSION 0)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(OpenCL REQUIRED)
find_package(CURL REQUIRED)
find_package(OpenMP COMPONENTS C)
option(MATCHCL_BUILD_TESTS "Build the check programs and the API test" ON)
option(MATCHCL_BUILD_CLI "Build the matchcl command (needs GDAL)" ON)

# Embed the OpenCL kernels as C string literals at build time (the
# addon's generated *_cl.h headers are build products, not sources).
set(KERNELS ops disk_kernels eloftr_kernels roma_kernels)
set(GENERATED_KERNELS)
foreach(k IN LISTS KERNELS)
  set(OUT ${CMAKE_CURRENT_BINARY_DIR}/${k}_cl.h)
  add_custom_command(
    OUTPUT ${OUT}
    COMMAND ${CMAKE_COMMAND}
            -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${k}.cl
            -DOUT=${OUT} -DNAME=${k}_cl
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
    DEPENDS src/kernels/${k}.cl cmake/embed_kernels.cmake
    COMMENT "Embedding ${k}.cl")
  list(APPEND GENERATED_KERNELS ${OUT})
endforeach()

# One object library: the shared library links it, and the check programs
# (which call the internal ops and OpenCL helpers directly) link it too,
# so nothing but the matchcl_* API needs to be exported.
add_library(matchcl_obj OBJECT
  src/api.c src/ctx.c src/image.c src/matcher_api.c src/run.c src/write.c
  src/log.c src/ocl.c src/ops.c src/pth.c src/download.c
  src/progress.c src/sha256.c src/mm.c src/weights.c
  src/roma.c src/eloftr.c src/disk.c src/adalam.c
  src/matcher.c src/matcher_roma.c src/matcher_eloftr.c src/matcher_disk.c
  src/models.c src/robust.c src/maxflow.c src/sample.c src/tiles.c
  src/search.c src/estimate.c
  ${GENERATED_KERNELS})
target_include_directories(matchcl_obj PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(matchcl_obj PRIVATE _GNU_SOURCE MATCHCL_BUILDING)
target_compile_options(matchcl_obj PRIVATE -Wall -Wextra)
target_link_libraries(matchcl_obj PRIVATE OpenCL::OpenCL CURL::libcurl m)
if(OpenMP_C_FOUND)
  target_link_libraries(matchcl_obj PRIVATE OpenMP::OpenMP_C)
endif()
set_target_properties(matchcl_obj PROPERTIES C_VISIBILITY_PRESET hidden
                          POSITION_INDEPENDENT_CODE ON)

add_library(matchcl SHARED $<TARGET_OBJECTS:matchcl_obj>)
target_include_directories(matchcl PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(matchcl PRIVATE OpenCL::OpenCL CURL::libcurl m)
if(OpenMP_C_FOUND)
  target_link_libraries(matchcl PRIVATE OpenMP::OpenMP_C)
endif()
set_target_properties(matchcl PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${SOVERSION})

# The command: it parses arguments and calls the library; the GeoTIFF
# reading and writing live here (they need GDAL), the library writes
# JSON and NPZ only.
if(MATCHCL_BUILD_CLI)
  find_package(GDAL REQUIRED)
  add_executable(matchcl-cli cli/matchcl.c)
  target_link_libraries(matchcl-cli PRIVATE matchcl GDAL::GDAL m)
  target_compile_definitions(matchcl-cli PRIVATE _GNU_SOURCE
                             MATCHCL_SELFDATA_DIR="${CMAKE_INSTALL_FULL_DATADIR}/matchcl/selftest")
  target_compile_options(matchcl-cli PRIVATE -Wall -Wextra
                         -Wno-unused-parameter)
  set_target_properties(matchcl-cli PROPERTIES OUTPUT_NAME matchcl)
endif()

if(MATCHCL_BUILD_TESTS)
  # The generic kernel check (tests/ops_check.c) and its comparison
  # (tests/ops_compare.py), and the robust estimation check
  # (tests/robust_check.c, tests/robust_compare.py). They call the
  # internal helpers, so they link the object library, not the .so.
  add_executable(ops_check tests/ops_check.c)
  target_include_directories(ops_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(ops_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(ops_check PRIVATE _GNU_SOURCE)

  # The P3 kernel-variant benchmark (tests/ops_bench.c): the real
  # shapes of the three matchers, timed per kernel with
  # MATCHCL_PROFILE_KERNELS=1.
  add_executable(ops_bench tests/ops_bench.c)
  target_include_directories(ops_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(ops_bench PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(ops_bench PRIVATE _GNU_SOURCE)

  add_executable(robust_check tests/robust_check.c)
  target_include_directories(robust_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(robust_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(robust_check PRIVATE _GNU_SOURCE)

  # The P4 tile loop and sampler (tests/tiles_check.c, and
  # tests/sample_check.c with tests/sample_compare.py for the KDE).
  add_executable(tiles_check tests/tiles_check.c)
  target_include_directories(tiles_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(tiles_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(tiles_check PRIVATE _GNU_SOURCE)

  # The P13 search window plan, the option defaults and the searches'
  # validations (tests/search_check.c); the end-to-end search over a
  # synthetic pair lives in tests/api_check.c, which needs a device and
  # weights and skips without them.
  add_executable(search_check tests/search_check.c)
  target_include_directories(search_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(search_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(search_check PRIVATE _GNU_SOURCE)

  add_executable(sample_check tests/sample_check.c)
  target_include_directories(sample_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(sample_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(sample_check PRIVATE _GNU_SOURCE)

  # The P5 public estimation (src/estimate.c): the unit checks and the
  # replay of the addon's golden point tables (tests/golden, the
  # estimates the addon logged per tile).
  add_executable(estimate_check tests/estimate_check.c)
  target_include_directories(estimate_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(estimate_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(estimate_check PRIVATE _GNU_SOURCE)

  # The weight layer (sha256, lookup, offline fetch) and the
  # checkpoint readers. pth_check's four fixtures are checked in under
  # tests/golden/pth; tests/pth_make.py writes them again with torch.
  add_executable(weights_check tests/weights_check.c)
  target_include_directories(weights_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(weights_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(weights_check PRIVATE _GNU_SOURCE)

  add_executable(pth_check tests/pth_check.c)
  target_include_directories(pth_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(pth_check PRIVATE matchcl_obj OpenCL::OpenCL m)
  target_compile_definitions(pth_check PRIVATE _GNU_SOURCE)

  # The public API test: links the shared library and may only use
  # matchcl_* symbols, which is the check that the hidden-visibility
  # build exports nothing else.
  add_executable(test_api tests/test_api.c)
  target_link_libraries(test_api PRIVATE matchcl)

  # The P6 public API check (tests/api_check.c): contexts, images,
  # matcher load and info, an end-to-end match, the writers and the
  # estimate over the matches. Public symbols only, like test_api.
  add_executable(api_check tests/api_check.c)
  target_link_libraries(api_check PRIVATE matchcl m)

  # The real-imagery search golden (tests/golden_check.c): a chip of a real
  # orthophoto searched inside the scene around it, checked against ground
  # truth from the two files' own geotransforms. Public symbols only, like
  # api_check. The pair is derived from licensed imagery and stays out of
  # git, so without it the check says NOT RUN and exits 2; it is rebuilt
  # with tests/pairs/build_real_pair.py.
  add_executable(golden_check tests/golden_check.c)
  target_link_libraries(golden_check PRIVATE matchcl m)
  target_compile_definitions(golden_check PRIVATE _GNU_SOURCE
    MATCHCL_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/pairs/ortho_chip")
endif()

configure_file(matchcl.pc.in matchcl.pc @ONLY)

install(TARGETS matchcl EXPORT matchclTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(MATCHCL_BUILD_CLI)
  install(TARGETS matchcl-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  # The selftest data (P7): the pairs and the per-matcher goldens,
  # where `matchcl selftest` looks by default.
  install(DIRECTORY tests/golden/selftest
          DESTINATION ${CMAKE_INSTALL_DATADIR}/matchcl)
endif()
include(CMakePackageConfigHelpers)
set(MATCHCL_CMAKEDIR ${CMAKE_INSTALL_LIBDIR}/cmake/matchcl)
install(EXPORT matchclTargets NAMESPACE matchcl:: DESTINATION
        ${MATCHCL_CMAKEDIR})
configure_package_config_file(cmake/matchclConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/matchclConfig.cmake
  INSTALL_DESTINATION ${MATCHCL_CMAKEDIR})
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/matchclConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/matchclConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/matchclConfigVersion.cmake
        DESTINATION ${MATCHCL_CMAKEDIR})
install(FILES include/matchcl.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/matchcl.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)