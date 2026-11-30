#!/usr/bin/env python3
import os
import subprocess
import sys
import time

def run_command(cmd, desc="执行命令"):
    """执行系统命令并返回结果"""
    print(f"\n📌 {desc}: {cmd}")
    try:
        result = subprocess.run(
            cmd, shell=True, check=True, capture_output=True, text=True
        )
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"⚠️  命令执行失败: {e.stderr}")
        return None

def clear_jetson_resources():
    """一键清理Jetson资源"""
    print("="*50)
    print("🔧 Jetson 资源清理 & 性能优化")
    print("="*50)

    # 1. 终止常见的高资源占用进程（按需调整）
    print("\n1️⃣  终止高资源占用进程...")
    processes = ["python", "python3", "nvpmodel", "tegrastats"]
    for proc in processes:
        run_command(f"pkill -f {proc} || echo '无{proc}进程需要终止'", f"终止{proc}进程")

    # 2. 清理系统缓存
    print("\n2️⃣  清理系统缓存...")
    run_command("sudo sync && sudo echo 3 > /proc/sys/vm/drop_caches", "释放页缓存/目录项/Inodes")
    run_command("rm -rf /tmp/* /var/tmp/*", "清理临时文件")
    run_command("rm -rf ~/.cache/tensorrt/*", "清理TensorRT缓存")

    # 3. 设置Jetson性能模式（适配不同型号）
    print("\n3️⃣  设置最大性能模式...")
    # 检测Jetson型号
    jetson_model = run_command("cat /proc/device-tree/model | cut -d' ' -f2", "检测Jetson型号")
    if jetson_model:
        jetson_model = jetson_model.strip()
        if "Orin" in jetson_model:
            run_command("sudo nvpmodel -m 0", "Orin系列 - 最大性能模式")
        elif "NX" in jetson_model:
            run_command("sudo nvpmodel -m 0", "NX系列 - 最大性能模式")
        elif "Nano" in jetson_model:
            run_command("sudo nvpmodel -m 0", "Nano系列 - 最大性能模式")
    
    # 应用时钟配置
    run_command("sudo jetson_clocks", "应用最大时钟频率")

    # 4. 显示当前资源状态
    print("\n4️⃣  当前系统资源状态:")
    # 内存状态
    mem_info = run_command("free -h", "内存信息")
    if mem_info:
        print("内存占用:")
        print(mem_info)
    
    # GPU显存状态
    gpu_mem = run_command("tegrastats | grep -o 'GPU .*MiB' | head -1", "GPU显存")
    if gpu_mem:
        print(f"GPU显存: {gpu_mem}")
    
    print("\n✅ 资源清理完成！建议立即运行TensorRT引擎构建脚本")
    print("="*50)

def monitor_resources(interval=2):
    """实时监控显存/CPU占用（另开终端运行）"""
    print("\n📊 实时资源监控 (按Ctrl+C退出)")
    print("时间       | CPU% | GPU% | 内存(GB) | GPU显存(MiB)")
    print("-"*50)
    try:
        while True:
            # 获取时间
            timestamp = time.strftime("%H:%M:%S")
            
            # CPU使用率
            cpu = run_command("top -bn1 | grep 'Cpu(s)' | sed 's/.*, *\\([0-9.]*\\)%* id.*/\\1/' | awk '{print 100 - $1}'")
            cpu = f"{float(cpu):.1f}" if cpu else "?"
            
            # GPU使用率
            gpu = run_command("tegrastats | grep -o 'GR3D [0-9]*%' | cut -d' ' -f2")
            gpu = gpu if gpu else "?"
            
            # 内存使用
            mem = run_command("free -g | grep Mem | awk '{print $3}'")
            mem = mem if mem else "?"
            
            # GPU显存
            gpu_mem = run_command("tegrastats | grep -o 'GPU [0-9]*MiB' | cut -d' ' -f2")
            gpu_mem = gpu_mem if gpu_mem else "?"
            
            print(f"{timestamp} | {cpu}% | {gpu}% |     {mem}     |      {gpu_mem}")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n🛑 监控结束")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "monitor":
        # 实时监控模式
        monitor_resources()
    else:
        # 一键清理模式
        clear_jetson_resources()
