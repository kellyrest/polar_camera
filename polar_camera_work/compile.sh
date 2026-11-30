#!/bin/bash

# Arena SDK路径（根据你的实际路径设置）
ARENA_SDK_PATH="$HOME/Desktop/camera/ArenaSDK_Linux_ARM64"

# 检查路径是否存在
if [ ! -d "$ARENA_SDK_PATH" ]; then
    echo "错误: 未找到Arena SDK路径: $ARENA_SDK_PATH"
    echo "请确认路径是否正确"
    exit 1
fi

echo "使用 Arena SDK: $ARENA_SDK_PATH"

# 创建构建目录
mkdir -p build
cd build

# 运行CMake配置
echo "配置CMake..."
cmake -DARENA_SDK_PATH=${ARENA_SDK_PATH} ..

# 编译
echo "开始编译..."
make -j$(nproc)

# 检查编译结果
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 编译成功！"
    echo "可执行文件位置: $(pwd)/polarization_angles"
    echo ""
    echo "运行命令:"
    echo "  sudo ./polarization_angles"
    echo ""
    echo "注意: 请确保已创建输出目录:"
    echo "  mkdir -p ../Images/Cpp_Polarization_Angles"
else
    echo ""
    echo "❌ 编译失败，请检查错误信息"
    exit 1
fi
