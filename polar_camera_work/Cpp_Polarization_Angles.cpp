/***************************************************************************************
 ***  Copyright (c) 2025, Lucid Vision Labs, Inc.                                    ***
 ***  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR     ***
 ***  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,       ***
 ***  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE    ***
 ***  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER         ***
 ***  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,  ***
 ***  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE  ***
 ***  SOFTWARE.                                                                      ***
 ***************************************************************************************/

#include "ArenaApi.h"
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <math.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <signal.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>

#define TAB1 "  "
#define TAB2 "    "

// 适配 Ubuntu 的超时设置
#define IMAGE_TIMEOUT 8000
#define SYSTEM_TIMEOUT 1000

// 子图像尺寸定义
#define SUB_IMG_WIDTH 256
#define SUB_IMG_HEIGHT 256

// 共享内存配置 - 改为RGB格式（3通道）
#define SHARED_MEM_NAME "/polarization_shm"
#define SHARED_MEM_SIZE (SUB_IMG_WIDTH * SUB_IMG_HEIGHT * 4 * 3 + 128)  // 4路RGB图像 + 数据头空间

// 共享内存数据头（与Python端严格同步）
struct ShmHeader {
    int width;          // 图像宽度
    int height;         // 图像高度
    double fps;         // 帧率
    uint64_t timestamp; // 时间戳（毫秒）
    bool is_valid;      // 数据是否有效
};

// 全局指针 + 流状态标记
Arena::IDevice* g_pDevice = nullptr;
Arena::ISystem* g_pSystem = nullptr;
bool g_isStreaming = false;
bool g_shouldQuit = false;
// 共享内存相关全局变量
int g_shm_fd = -1;
void* g_shm_ptr = nullptr;
ShmHeader* g_shm_header = nullptr;
uint8_t* g_shm_img_data = nullptr;

// ============================================
// 新增：相机参数配置函数（参考 py_test.py）
// ============================================

// 配置白平衡参数 - 确保颜色真实
void ConfigureWhiteBalance(Arena::IDevice* pDevice)
{
    try {
        GenApi::INodeMap* pNodeMap = pDevice->GetNodeMap();
        
        // 1. 关闭自动白平衡 (BalanceWhiteAuto = Off)
        Arena::SetNodeValue<GenICam::gcstring>(pNodeMap, "BalanceWhiteAuto", "Off");
        std::cout << TAB1 << "✓ 自动白平衡已关闭 (BalanceWhiteAuto = Off)\n";
        
        // 2. 分别设置三个颜色通道的白平衡比率（与Python一致）
        // Red通道: 1.981201
        Arena::SetNodeValue<GenICam::gcstring>(pNodeMap, "BalanceRatioSelector", "Red");
        GenApi::CFloatPtr pBalanceRatioRed = pNodeMap->GetNode("BalanceRatio");
        if (GenApi::IsAvailable(pBalanceRatioRed) && GenApi::IsWritable(pBalanceRatioRed)) {
            double targetRatioRed = 1.981201;
            double minRatio = pBalanceRatioRed->GetMin();
            double maxRatio = pBalanceRatioRed->GetMax();
            
            if (targetRatioRed < minRatio) targetRatioRed = minRatio;
            if (targetRatioRed > maxRatio) targetRatioRed = maxRatio;
            
            pBalanceRatioRed->SetValue(targetRatioRed);
            std::cout << TAB1 << "✓ 白平衡 Red 设置为: " << targetRatioRed 
                      << " (范围: [" << minRatio << ", " << maxRatio << "])\n";
        }
        
        // Green通道: 1.0
        Arena::SetNodeValue<GenICam::gcstring>(pNodeMap, "BalanceRatioSelector", "Green");
        GenApi::CFloatPtr pBalanceRatioGreen = pNodeMap->GetNode("BalanceRatio");
        if (GenApi::IsAvailable(pBalanceRatioGreen) && GenApi::IsWritable(pBalanceRatioGreen)) {
            double targetRatioGreen = 1.0;
            double minRatio = pBalanceRatioGreen->GetMin();
            double maxRatio = pBalanceRatioGreen->GetMax();
            
            if (targetRatioGreen < minRatio) targetRatioGreen = minRatio;
            if (targetRatioGreen > maxRatio) targetRatioGreen = maxRatio;
            
            pBalanceRatioGreen->SetValue(targetRatioGreen);
            std::cout << TAB1 << "✓ 白平衡 Green 设置为: " << targetRatioGreen 
                      << " (范围: [" << minRatio << ", " << maxRatio << "])\n";
        }
        
        // Blue通道: 1.657227
        Arena::SetNodeValue<GenICam::gcstring>(pNodeMap, "BalanceRatioSelector", "Blue");
        GenApi::CFloatPtr pBalanceRatioBlue = pNodeMap->GetNode("BalanceRatio");
        if (GenApi::IsAvailable(pBalanceRatioBlue) && GenApi::IsWritable(pBalanceRatioBlue)) {
            double targetRatioBlue = 1.657227;
            double minRatio = pBalanceRatioBlue->GetMin();
            double maxRatio = pBalanceRatioBlue->GetMax();
            
            if (targetRatioBlue < minRatio) targetRatioBlue = minRatio;
            if (targetRatioBlue > maxRatio) targetRatioBlue = maxRatio;
            
            pBalanceRatioBlue->SetValue(targetRatioBlue);
            std::cout << TAB1 << "✓ 白平衡 Blue 设置为: " << targetRatioBlue 
                      << " (范围: [" << minRatio << ", " << maxRatio << "])\n";
        }
        
    } catch (GenICam::GenericException& e) {
        std::cerr << TAB1 << "✗ 白平衡配置失败: " << e.what() << "\n";
    } catch (std::exception& e) {
        std::cerr << TAB1 << "✗ 白平衡配置异常: " << e.what() << "\n";
    }
}

// 配置曝光和增益参数
void ConfigureExposureAndGain(Arena::IDevice* pDevice)
{
    try {
        GenApi::INodeMap* pNodeMap = pDevice->GetNodeMap();
        
        // 1. 配置曝光
        // 关闭自动曝光
        Arena::SetNodeValue<GenICam::gcstring>(pNodeMap, "ExposureAuto", "Off");
        std::cout << TAB1 << "✓ 自动曝光已关闭 (ExposureAuto = Off)\n";
        
        // 设置曝光时间为 47178.6 µs（与Python一致）
        GenApi::CFloatPtr pExposureTime = pNodeMap->GetNode("ExposureTime");
        if (GenApi::IsAvailable(pExposureTime) && GenApi::IsWritable(pExposureTime)) {
            double minExp = pExposureTime->GetMin();
            double maxExp = pExposureTime->GetMax();
            double targetExp = 47178.6;  // 与Python文件一致：47.1786ms
            
            // 确保值在有效范围内
            if (targetExp < minExp) targetExp = minExp;
            if (targetExp > maxExp) targetExp = maxExp;
            
            pExposureTime->SetValue(targetExp);
            std::cout << TAB1 << "✓ 曝光时间设置为: " << targetExp << " μs"
                      << " (范围: [" << minExp << ", " << maxExp << "])\n";
        }
        
        // 2. 配置增益
        // 关闭自动增益
        Arena::SetNodeValue<GenICam::gcstring>(pNodeMap, "GainAuto", "Off");
        std::cout << TAB1 << "✓ 自动增益已关闭 (GainAuto = Off)\n";
        
        // 设置增益为 0（与Python一致）
        GenApi::CFloatPtr pGain = pNodeMap->GetNode("Gain");
        if (GenApi::IsAvailable(pGain) && GenApi::IsWritable(pGain)) {
            double targetGain = 0.0;  // 与Python文件一致
            double minGain = pGain->GetMin();
            double maxGain = pGain->GetMax();
            
            // 确保值在有效范围内
            if (targetGain < minGain) targetGain = minGain;
            if (targetGain > maxGain) targetGain = maxGain;
            
            pGain->SetValue(targetGain);
            std::cout << TAB1 << "✓ 增益设置为: " << targetGain << " dB"
                      << " (范围: [" << minGain << ", " << maxGain << "])\n";
        }
        
    } catch (GenICam::GenericException& e) {
        std::cerr << TAB1 << "✗ 曝光/增益配置失败: " << e.what() << "\n";
    } catch (std::exception& e) {
        std::cerr << TAB1 << "✗ 曝光/增益配置异常: " << e.what() << "\n";
    }
}

// 安全释放共享内存
void SafeReleaseSharedMem() {
    if (g_shm_ptr != nullptr) {
        munmap(g_shm_ptr, SHARED_MEM_SIZE);
        g_shm_ptr = nullptr;
        std::cout << TAB1 << "共享内存已解除映射\n";
    }
    if (g_shm_fd >= 0) {
        close(g_shm_fd);
        shm_unlink(SHARED_MEM_NAME);
        g_shm_fd = -1;
        std::cout << TAB1 << "共享内存已关闭并删除\n";
    }
}

// 安全释放资源函数
void SafeReleaseResources()
{
    std::cout << "\n开始安全释放资源...\n";
    
    // 1. 停止流
    if (g_pDevice != nullptr && g_isStreaming)
    {
        try {
            g_pDevice->StopStream();
            g_isStreaming = false;
            std::cout << TAB1 << "相机流已停止\n";
        } catch (...) {
            std::cerr << TAB1 << "停止流时出现异常（忽略）\n";
        }
    }

    // 2. 销毁设备
    if (g_pDevice != nullptr && g_pSystem != nullptr)
    {
        try {
            g_pSystem->DestroyDevice(g_pDevice);
            g_pDevice = nullptr;
            std::cout << TAB1 << "设备已销毁\n";
        } catch (...) {
            std::cerr << TAB1 << "销毁设备时出现异常（忽略）\n";
        }
    }

    // 3. 关闭系统
    if (g_pSystem != nullptr)
    {
        try {
            Arena::CloseSystem(g_pSystem);
            g_pSystem = nullptr;
            std::cout << TAB1 << "系统已关闭\n";
        } catch (...) {
            std::cerr << TAB1 << "关闭系统时出现异常（忽略）\n";
        }
    }

    // 4. 释放共享内存
    SafeReleaseSharedMem();

    std::cout << "资源释放完成\n";
}

// 信号处理函数
void SignalHandler(int signal)
{
    std::cout << "\n收到退出信号（" << signal << "），准备优雅退出...\n";
    g_shouldQuit = true;
}

// 初始化共享内存
bool InitSharedMem() {
    // 创建共享内存
    g_shm_fd = shm_open(SHARED_MEM_NAME, O_CREAT | O_RDWR, 0666);
    if (g_shm_fd < 0) {
        perror("shm_open 失败");
        return false;
    }

    // 设置共享内存大小
    if (ftruncate(g_shm_fd, SHARED_MEM_SIZE) < 0) {
        perror("ftruncate 失败");
        close(g_shm_fd);
        shm_unlink(SHARED_MEM_NAME);
        g_shm_fd = -1;
        return false;
    }

    // 映射共享内存到进程地址空间
    g_shm_ptr = mmap(nullptr, SHARED_MEM_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, g_shm_fd, 0);
    if (g_shm_ptr == MAP_FAILED) {
        perror("mmap 失败");
        close(g_shm_fd);
        shm_unlink(SHARED_MEM_NAME);
        g_shm_fd = -1;
        g_shm_ptr = nullptr;
        return false;
    }

    // 分割数据头和图像数据区域
    g_shm_header = (ShmHeader*)g_shm_ptr;
    g_shm_img_data = (uint8_t*)(g_shm_header + 1);  // 数据头之后是图像数据

    // 初始化数据头
    g_shm_header->width = SUB_IMG_WIDTH;
    g_shm_header->height = SUB_IMG_HEIGHT;
    g_shm_header->fps = 0.0;
    g_shm_header->timestamp = 0;
    g_shm_header->is_valid = false;

    std::cout << "共享内存初始化完成，名称：" << SHARED_MEM_NAME << "，大小：" << SHARED_MEM_SIZE << " 字节\n";
    return true;
}

// Arena图像转OpenCV Mat（确保输出RGB格式）
// 修复：拆分Mat构造和clone()调用，解决编译错误
cv::Mat ArenaImageToCvMat(Arena::IImage* pImage)
{
    if (pImage == nullptr) {
        std::cerr << "错误：传入的Arena图像指针为空！" << std::endl;
        return cv::Mat();
    }

    size_t width = pImage->GetWidth();
    size_t height = pImage->GetHeight();
    uint64_t pixelFormat = pImage->GetPixelFormat();
    const uint8_t* pData = pImage->GetData();

    if (pData == nullptr) {
        std::cerr << "错误：图像数据指针为空！" << std::endl;
        return cv::Mat();
    }

    cv::Mat mat;
    // 统一转换为BGR格式（OpenCV默认RGB存储为BGR）
    if (pixelFormat == 0x01080001) { // Mono8（单通道）
        cv::Mat grayMat(height, width, CV_8UC1, (void*)pData); // 先构造Mat
        grayMat = grayMat.clone(); // 单独调用clone()
        cv::cvtColor(grayMat, mat, cv::COLOR_GRAY2BGR); // 单通道转BGR
    } else if (pixelFormat == 0x01080009) { // BayerRG8
        cv::Mat bayerMat(height, width, CV_8UC1, (void*)pData);
        cv::cvtColor(bayerMat, mat, cv::COLOR_BayerRG2BGR); // 转BGR
    } else if (pixelFormat == 0x01080130) { // PolarizedAngles_Mono8
        cv::Mat grayMat(height, width, CV_8UC1, (void*)pData); // 先构造Mat
        grayMat = grayMat.clone(); // 单独调用clone()
        cv::cvtColor(grayMat, mat, cv::COLOR_GRAY2BGR); // 转BGR
    } else if (pixelFormat == 0x01080131) { // PolarizedAngles_BayerRG8
        cv::Mat bayerMat(height, width, CV_8UC1, (void*)pData);
        cv::cvtColor(bayerMat, mat, cv::COLOR_BayerRG2BGR); // 转BGR
    } else {
        std::cout << "警告：未识别的像素格式（数值：0x" << std::hex << pixelFormat << "），默认转BGR" << std::endl;
        cv::Mat grayMat(height, width, CV_8UC1, (void*)pData); // 先构造Mat
        grayMat = grayMat.clone(); // 单独调用clone()
        cv::cvtColor(grayMat, mat, cv::COLOR_GRAY2BGR);
    }

    return mat;
}

// 将4路RGB偏振图像写入共享内存（核心修改：不再转灰度）
void WritePolarizationToSharedMem(std::vector<cv::Mat>& subImgs, double fps) {
    if (subImgs.size() != 4) {
        std::cerr << "错误：偏振图像数量不为4，无法写入共享内存！" << std::endl;
        return;
    }

    // RGB单帧数据长度（640*480*3）
    int single_img_size = SUB_IMG_WIDTH * SUB_IMG_HEIGHT * 3;

    // 加锁（保证数据完整性）
    g_shm_header->is_valid = false;

    // 更新数据头
    g_shm_header->fps = fps;
    g_shm_header->timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()
    ).count();

    // 写入4通道RGB图像数据（按0°、45°、90°、135°顺序）
    for (int i = 0; i < 4; i++) {
        cv::Mat rgb_mat;
        // 确保图像是BGR格式（OpenCV标准）
        if (subImgs[i].channels() == 1) {
            cv::cvtColor(subImgs[i], rgb_mat, cv::COLOR_GRAY2BGR);
        } else {
            rgb_mat = subImgs[i].clone();
        }
        // 调整尺寸到目标大小
        cv::resize(rgb_mat, rgb_mat, cv::Size(SUB_IMG_WIDTH, SUB_IMG_HEIGHT));
        
        // 拷贝RGB数据到共享内存
        memcpy(g_shm_img_data + i * single_img_size, rgb_mat.data, single_img_size);
    }

    // 解锁（标记数据有效）
    g_shm_header->is_valid = true;
}

// 核心实时流逻辑
void ConvertAnglesPixelFormat_RealTime(Arena::IDevice* pDevice)
{
    GenApi::INode* pNode = pDevice->GetNodeMap()->GetNode("PixelFormat");
    GenApi::CEnumerationPtr pEnumeration = pNode;
    GenApi::NodeList_t entries;
    pEnumeration->GetEntries(entries);

    // 关键修复：移除Arena::前缀，直接使用全局作用域的PfncFormat
    PfncFormat pixelFormat = InvalidPixelFormat;
    for (auto& entry : entries)
    {
        GenApi::CEnumEntryPtr pEntry = entry;
        if (GenApi::IsAvailable(pEntry) && pEntry->GetSymbolic() == "PolarizedAngles_0d_45d_90d_135d_BayerRG8")
        {
            pixelFormat = PolarizedAngles_0d_45d_90d_135d_BayerRG8;
        }
        else if (GenApi::IsAvailable(pEntry) && pEntry->GetSymbolic() == "PolarizedAngles_0d_45d_90d_135d_Mono8")
        {
            pixelFormat = PolarizedAngles_0d_45d_90d_135d_Mono8;
        }
    }

    if (pixelFormat == InvalidPixelFormat)
    {
        throw GenICam::GenericException("This example requires PolarizedAngles_0d_45d_90d_135d_* pixel formats", __FILE__, __LINE__);
    }

    GenICam::gcstring pixelFormatInitial = Arena::GetNodeValue<GenICam::gcstring>(pDevice->GetNodeMap(), "PixelFormat");
    // 关键修复：直接调用全局的GetPixelFormatName函数
    Arena::SetNodeValue<GenICam::gcstring>(pDevice->GetNodeMap(), "PixelFormat", GetPixelFormatName(pixelFormat));

    // ============================================
    // 新增：在启动流之前配置白平衡和曝光参数
    // ============================================
    std::cout << "\n" << TAB1 << "开始配置相机参数（参考Python设置）...\n";
    ConfigureExposureAndGain(pDevice);
    ConfigureWhiteBalance(pDevice);
    std::cout << TAB1 << "相机参数配置完成\n\n";

    // 配置流参数
    Arena::SetNodeValue<bool>(pDevice->GetTLStreamNodeMap(), "StreamAutoNegotiatePacketSize", true);
    Arena::SetNodeValue<bool>(pDevice->GetTLStreamNodeMap(), "StreamPacketResendEnable", true);

    // 开始流
    pDevice->StartStream();
    g_isStreaming = true;
    std::cout << TAB1 << "正在获取实时流并写入共享内存（RGB格式），按Ctrl+C退出...\n";

    // 帧率计算变量
    auto startTime = std::chrono::steady_clock::now();
    int frameCount = 0;
    double fps = 0.0;

    // 实时流循环
    while (!g_shouldQuit)
    {
        try {
            Arena::IImage* pImage = pDevice->GetImage(IMAGE_TIMEOUT);
            std::vector<Arena::IImage*> polarizedImages = Arena::ImageFactory::SplitChannels(pImage);

            // 计算帧率
            frameCount++;
            auto currentTime = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(currentTime - startTime).count();
            if (elapsed >= 1000)
            {
                fps = frameCount / (elapsed / 1000.0);
                frameCount = 0;
                startTime = currentTime;
                std::cout << TAB1 << "当前帧率：" << fps << " FPS\n";
            }

            // 转换为OpenCV Mat（RGB格式）并写入共享内存
            std::vector<cv::Mat> subImgs(4);
            for (size_t i = 0; i < 4; i++) {
                subImgs[i] = ArenaImageToCvMat(polarizedImages[i]);
            }
            WritePolarizationToSharedMem(subImgs, fps);

            // 清理单帧资源
            for (auto pImg : polarizedImages) Arena::ImageFactory::Destroy(pImg);
            pDevice->RequeueBuffer(pImage);

            // 轻微延迟降低CPU占用
            usleep(1000);

        } catch (GenICam::TimeoutException& te) {
            std::cerr << TAB1 << "图像获取超时：" << te.what() << "（继续尝试）\n";
            continue;
        } catch (std::exception& e) {
            std::cerr << TAB1 << "帧处理异常：" << e.what() << "（退出流循环）\n";
            g_shouldQuit = true;
            break;
        }
    }

    // 停止流并恢复参数
    if (g_isStreaming)
    {
        pDevice->StopStream();
        g_isStreaming = false;
    }
    Arena::SetNodeValue<GenICam::gcstring>(pDevice->GetNodeMap(), "PixelFormat", pixelFormatInitial);
}

// 设备选择函数
Arena::DeviceInfo SelectDevice(std::vector<Arena::DeviceInfo>& deviceInfos)
{
    if (deviceInfos.size() == 1)
    {
        std::cout << "\n"
                  << TAB1 << "Only one device detected: " << deviceInfos[0].ModelName() << TAB1 << deviceInfos[0].SerialNumber() << TAB1 << deviceInfos[0].IpAddressStr() << ".\n";
        std::cout << TAB1 << "Automatically selecting this device.\n";
        return deviceInfos[0];
    }

    std::cout << "\nSelect device:\n";
    for (size_t i = 0; i < deviceInfos.size(); i++)
    {
        std::cout << TAB1 << i + 1 << ". " << deviceInfos[i].ModelName() << TAB1 << deviceInfos[i].SerialNumber() << TAB1 << deviceInfos[i].IpAddressStr() << "\n";
    }
    size_t selection = 0;

    do
    {
        std::cout << TAB1 << "Make selection (1-" << deviceInfos.size() << "): ";
        std::cin >> selection;

        if (std::cin.fail())
        {
            std::cin.clear();
            while (std::cin.get() != '\n');
            std::cout << TAB1 << "Invalid input. Please enter a number.\n";
        }
        else if (selection <= 0 || selection > deviceInfos.size())
        {
            std::cout << TAB1 << "Invalid device selected. Please select a device in the range (1-" << deviceInfos.size() << ").\n";
        }

    } while (selection <= 0 || selection > deviceInfos.size());

    return deviceInfos[selection - 1];
}

// 主函数
int main()
{
    bool exceptionThrown = false;
    std::cout << "Cpp_Polarization_Angles_SharedMem (RGB格式) (Jetson Ubuntu 22.04)\n";

    // 注册信号处理
    signal(SIGINT, SignalHandler);
    signal(SIGTERM, SignalHandler);

    try
    {
        // 初始化共享内存
        if (!InitSharedMem()) {
            std::cerr << "共享内存初始化失败，程序退出！\n";
            return -1;
        }

        // 初始化Arena系统
        g_pSystem = Arena::OpenSystem();
        g_pSystem->UpdateDevices(SYSTEM_TIMEOUT);
        
        std::vector<Arena::DeviceInfo> deviceInfos = g_pSystem->GetDevices();

        if (deviceInfos.size() == 0)
        {
            std::cout << "\nNo camera connected\nPress enter to complete\n";
            std::cin.ignore();
            std::cin.get();
            SafeReleaseResources();
            return 0;
        }

        Arena::DeviceInfo selectedDeviceInfo = SelectDevice(deviceInfos);
        g_pDevice = g_pSystem->CreateDevice(selectedDeviceInfo);

        std::cout << "Commence example\n\n";
        ConvertAnglesPixelFormat_RealTime(g_pDevice);
        std::cout << "\nExample complete\n";

    }
    catch (GenICam::GenericException& ge)
    {
        std::cout << "\nGenICam exception thrown: " << ge.what() << "\n";
        exceptionThrown = true;
    }
    catch (std::exception& ex)
    {
        std::cout << "\nStandard exception thrown: " << ex.what() << "\n";
        exceptionThrown = true;
    }
    catch (...)
    {
        std::cout << "\nUnexpected exception thrown\n";
        exceptionThrown = true;
    }

    // 释放资源
    SafeReleaseResources();

    std::cout << "Press enter to exit\n";
    std::cin.ignore();
    std::cin.get();

    return exceptionThrown ? -1 : 0;
}
