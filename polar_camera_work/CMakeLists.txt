cmake_minimum_required(VERSION 3.16)
project(PolarizationDemo)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ========================== 路径 ==========================
set(ARENA_SDK_PATH "$ENV{HOME}/Desktop/camera/ArenaSDK_Linux_ARM64")

set(ARENA_LIB_PATH "${ARENA_SDK_PATH}/lib")
set(GENICAM_LIB_PATH "${ARENA_SDK_PATH}/GenICam/library/lib/Linux64_ARM")  # ✅ 这里改对！

# ========================== 头文件 ==========================
include_directories(
    ${ARENA_SDK_PATH}/include
    ${ARENA_SDK_PATH}/include/Arena
    ${ARENA_SDK_PATH}/include/Save
    ${ARENA_SDK_PATH}/GenICam/library/CPP/include
)

# 系统 OpenCV
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# ========================== 编译 ==========================
add_executable(polarization_angles Cpp_Polarization_Angles.cpp)

target_link_libraries(polarization_angles
    ${ARENA_LIB_PATH}/libarena.so
    ${ARENA_LIB_PATH}/libsave.so

    ${GENICAM_LIB_PATH}/libGCBase_gcc54_v3_3_LUCID.so
    ${GENICAM_LIB_PATH}/libGenApi_gcc54_v3_3_LUCID.so
    ${GENICAM_LIB_PATH}/liblog4cpp_gcc54_v3_3_LUCID.so
    ${GENICAM_LIB_PATH}/libLog_gcc54_v3_3_LUCID.so
    ${GENICAM_LIB_PATH}/libMathParser_gcc54_v3_3_LUCID.so
    ${GENICAM_LIB_PATH}/libNodeMapData_gcc54_v3_3_LUCID.so
    ${GENICAM_LIB_PATH}/libXmlParser_gcc54_v3_3_LUCID.so

    ${OpenCV_LIBS}

    pthread
    dl
    rt
)

# ========================== 运行时库 ==========================
set_target_properties(polarization_angles PROPERTIES
    INSTALL_RPATH "${ARENA_LIB_PATH}:${GENICAM_LIB_PATH}"
    BUILD_WITH_INSTALL_RPATH TRUE
)

file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/Images/Cpp_Polarization_Angles)
target_compile_options(polarization_angles PRIVATE -Wall -g -O2)
