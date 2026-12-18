cmake_minimum_required(VERSION 3.15)
project(maptrv2_deploy VERSION 0.0.1)

# Common setup
include("${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake/common_setup.cmake")

add_executable(maptrv2-infer ${sources})
# No stdc++fs: the runner must not use std::filesystem (see src/main.cpp).
target_link_libraries(maptrv2-infer ${OpenCV_LIBS} ${BSNN_LIB} ${BSRPC_LIB} pthread dl)
target_link_opencv_sysroot_math(maptrv2-infer)
target_link_options(maptrv2-infer PRIVATE $<$<CONFIG:Release>:-s>)

install(TARGETS maptrv2-infer DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/prebuild/app)
