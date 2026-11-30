#include "GxIAPI.h"
#include "DxImageProc.h"

#include <opencv2/opencv.hpp>

#include <iostream>
#include <vector>
#include <chrono>
#include <signal.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>

#define IMAGE_TIMEOUT 1000

#define SUB_IMG_WIDTH 256
#define SUB_IMG_HEIGHT 256

#define SHARED_MEM_NAME "/polarization_shm"
#define SHARED_MEM_SIZE (SUB_IMG_WIDTH * SUB_IMG_HEIGHT * 4 * 3 + 128)

struct ShmHeader
{
    int width;
    int height;
    double fps;
    uint64_t timestamp;
    bool is_valid;
};

GX_DEV_HANDLE g_hDevice = nullptr;

bool g_isStreaming = false;
bool g_shouldQuit = false;

int g_shm_fd = -1;
void* g_shm_ptr = nullptr;

ShmHeader* g_shm_header = nullptr;
uint8_t* g_shm_img_data = nullptr;

void SignalHandler(int signal)
{
    std::cout << "\nExit signal received: " << signal << std::endl;
    g_shouldQuit = true;
}

bool InitSharedMem()
{
    g_shm_fd = shm_open(
        SHARED_MEM_NAME,
        O_CREAT | O_RDWR,
        0666
    );

    if (g_shm_fd < 0)
    {
        perror("shm_open failed");
        return false;
    }

    if (ftruncate(g_shm_fd, SHARED_MEM_SIZE) < 0)
    {
        perror("ftruncate failed");

        close(g_shm_fd);
        shm_unlink(SHARED_MEM_NAME);

        return false;
    }

    g_shm_ptr = mmap(
        nullptr,
        SHARED_MEM_SIZE,
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        g_shm_fd,
        0
    );

    if (g_shm_ptr == MAP_FAILED)
    {
        perror("mmap failed");

        close(g_shm_fd);
        shm_unlink(SHARED_MEM_NAME);

        return false;
    }

    g_shm_header = (ShmHeader*)g_shm_ptr;

    g_shm_img_data =
        (uint8_t*)(g_shm_header + 1);

    g_shm_header->width = SUB_IMG_WIDTH;
    g_shm_header->height = SUB_IMG_HEIGHT;
    g_shm_header->fps = 0.0;
    g_shm_header->timestamp = 0;
    g_shm_header->is_valid = false;

    std::cout << "Shared memory initialized" << std::endl;

    return true;
}

void SafeReleaseSharedMem()
{
    if (g_shm_ptr)
    {
        munmap(g_shm_ptr, SHARED_MEM_SIZE);
        g_shm_ptr = nullptr;
    }

    if (g_shm_fd >= 0)
    {
        close(g_shm_fd);
        shm_unlink(SHARED_MEM_NAME);
        g_shm_fd = -1;
    }
}

bool InitCamera()
{
    GX_STATUS status = GX_STATUS_SUCCESS;

    uint32_t nDeviceNum = 0;

    status = GXInitLib();

    if (status != GX_STATUS_SUCCESS)
    {
        std::cout << "GXInitLib failed" << std::endl;
        return false;
    }

    status = GXUpdateDeviceList(
        &nDeviceNum,
        1000
    );

    if (status != GX_STATUS_SUCCESS)
    {
        std::cout << "GXUpdateDeviceList failed" << std::endl;
        return false;
    }

    if (nDeviceNum == 0)
    {
        std::cout << "No Daheng camera found" << std::endl;
        return false;
    }

    GX_OPEN_PARAM openParam;

    openParam.accessMode = GX_ACCESS_EXCLUSIVE;
    openParam.openMode = GX_OPEN_INDEX;
    openParam.pszContent = "1";

    status = GXOpenDevice(
        &openParam,
        &g_hDevice
    );

    if (status != GX_STATUS_SUCCESS)
    {
        std::cout << "GXOpenDevice failed" << std::endl;
        return false;
    }

    std::cout << "Daheng camera opened successfully" << std::endl;

    return true;
}

void ConfigureCamera()
{
    GX_STATUS status;

    status = GXSetAcqusitionBufferNumber(
        g_hDevice,
        1
    );

    status = GXSetEnum(
        g_hDevice,
        GX_ENUM_ACQUISITION_MODE,
        GX_ACQ_MODE_CONTINUOUS
    );

    status = GXSetEnum(
        g_hDevice,
        GX_ENUM_TRIGGER_MODE,
        GX_TRIGGER_MODE_OFF
    );

    status = GXSetEnum(
        g_hDevice,
        GX_ENUM_EXPOSURE_AUTO,
        GX_EXPOSURE_AUTO_OFF
    );

    status = GXSetFloat(
        g_hDevice,
        GX_FLOAT_EXPOSURE_TIME,
        47178.6
    );

    status = GXSetEnum(
        g_hDevice,
        GX_ENUM_GAIN_AUTO,
        GX_GAIN_AUTO_OFF
    );

    status = GXSetFloat(
        g_hDevice,
        GX_FLOAT_GAIN,
        0.0
    );

    std::cout << "Camera configured" << std::endl;
}

void ExtractPolarizedImages(
    uint8_t* raw,
    int width,
    int height,
    cv::Mat& img0,
    cv::Mat& img45,
    cv::Mat& img90,
    cv::Mat& img135)
{
    int subWidth = width / 2;
    int subHeight = height / 2;

    img0 = cv::Mat(
        subHeight,
        subWidth,
        CV_8UC1
    );

    img45 = cv::Mat(
        subHeight,
        subWidth,
        CV_8UC1
    );

    img90 = cv::Mat(
        subHeight,
        subWidth,
        CV_8UC1
    );

    img135 = cv::Mat(
        subHeight,
        subWidth,
        CV_8UC1
    );

    for (int y = 0; y < subHeight; y++)
    {
        for (int x = 0; x < subWidth; x++)
        {
            int srcRow = y * 2;
            int srcCol = x * 2;

            img135.at<uint8_t>(y, x) =
                raw[srcRow * width + srcCol];

            img0.at<uint8_t>(y, x) =
                raw[srcRow * width + srcCol + 1];

            img90.at<uint8_t>(y, x) =
                raw[(srcRow + 1) * width + srcCol];

            img45.at<uint8_t>(y, x) =
                raw[(srcRow + 1) * width + srcCol + 1];
        }
    }
}

cv::Mat RawToRGB(
    uint8_t* raw,
    int width,
    int height,
    GX_PIXEL_COLOR_FILTER colorFilter)
{
    cv::Mat rgb(
        height,
        width,
        CV_8UC3
    );

    DxRaw8toRGB24(
        raw,
        rgb.data,
        width,
        height,
        RAW2RGB_NEIGHBOUR,
        DX_PIXEL_COLOR_FILTER(colorFilter),
        false
    );

    return rgb;
}

void WritePolarizationToSharedMem(
    std::vector<cv::Mat>& subImgs,
    double fps)
{
    if (subImgs.size() != 4)
    {
        return;
    }

    int single_img_size =
        SUB_IMG_WIDTH * SUB_IMG_HEIGHT * 3;

    g_shm_header->is_valid = false;

    g_shm_header->fps = fps;

    g_shm_header->timestamp =
        std::chrono::duration_cast<
            std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()
        ).count();

    for (int i = 0; i < 4; i++)
    {
        cv::Mat resized;

        cv::resize(
            subImgs[i],
            resized,
            cv::Size(
                SUB_IMG_WIDTH,
                SUB_IMG_HEIGHT
            )
        );

        memcpy(
            g_shm_img_data + i * single_img_size,
            resized.data,
            single_img_size
        );
    }

    g_shm_header->is_valid = true;
}

void StreamLoop()
{
    GX_STATUS status;

    GX_FRAME_DATA frameData;

    memset(
        &frameData,
        0,
        sizeof(GX_FRAME_DATA)
    );

    status = GXSendCommand(
        g_hDevice,
        GX_COMMAND_ACQUISITION_START
    );

    if (status != GX_STATUS_SUCCESS)
    {
        std::cout << "Failed to start acquisition" << std::endl;
        return;
    }

    g_isStreaming = true;

    auto startTime =
        std::chrono::steady_clock::now();

    int frameCount = 0;

    double fps = 0.0;

    std::cout << "Streaming started" << std::endl;

    while (!g_shouldQuit)
    {
        status = GXGetImage(
            g_hDevice,
            &frameData,
            IMAGE_TIMEOUT
        );

        if (status != GX_STATUS_SUCCESS)
        {
            continue;
        }

        if (frameData.nStatus != GX_FRAME_STATUS_SUCCESS)
        {
            continue;
        }

        uint8_t* raw =
            (uint8_t*)frameData.pImgBuf;

        int width = frameData.nWidth;
        int height = frameData.nHeight;

        cv::Mat img0;
        cv::Mat img45;
        cv::Mat img90;
        cv::Mat img135;

        ExtractPolarizedImages(
            raw,
            width,
            height,
            img0,
            img45,
            img90,
            img135
        );

        GX_PIXEL_COLOR_FILTER colorFilter =
            GX_COLOR_FILTER_RG;

        cv::Mat rgb0 = RawToRGB(
            img0.data,
            width / 2,
            height / 2,
            colorFilter
        );

        cv::Mat rgb45 = RawToRGB(
            img45.data,
            width / 2,
            height / 2,
            colorFilter
        );

        cv::Mat rgb90 = RawToRGB(
            img90.data,
            width / 2,
            height / 2,
            colorFilter
        );

        cv::Mat rgb135 = RawToRGB(
            img135.data,
            width / 2,
            height / 2,
            colorFilter
        );

        std::vector<cv::Mat> imgs =
        {
            rgb0,
            rgb45,
            rgb90,
            rgb135
        };

        frameCount++;

        auto now =
            std::chrono::steady_clock::now();

        double elapsed =
            std::chrono::duration<double>(
                now - startTime
            ).count();

        if (elapsed >= 1.0)
        {
            fps = frameCount / elapsed;

            std::cout
                << "FPS: "
                << fps
                << std::endl;

            frameCount = 0;
            startTime = now;
        }

        WritePolarizationToSharedMem(
            imgs,
            fps
        );
    }

    GXSendCommand(
        g_hDevice,
        GX_COMMAND_ACQUISITION_STOP
    );

    g_isStreaming = false;
}

void SafeReleaseResources()
{
    if (g_isStreaming)
    {
        GXSendCommand(
            g_hDevice,
            GX_COMMAND_ACQUISITION_STOP
        );
    }

    if (g_hDevice)
    {
        GXCloseDevice(g_hDevice);
        g_hDevice = nullptr;
    }

    GXCloseLib();

    SafeReleaseSharedMem();

    std::cout << "Resources released" << std::endl;
}

int main()
{
    signal(SIGINT, SignalHandler);

    if (!InitSharedMem())
    {
        return -1;
    }

    if (!InitCamera())
    {
        SafeReleaseSharedMem();
        return -1;
    }

    ConfigureCamera();

    StreamLoop();

    SafeReleaseResources();

    return 0;
}
