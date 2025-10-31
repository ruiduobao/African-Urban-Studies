#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化的LEI计算测试脚本
测试GPU加速的LEI计算核心功能
"""

import numpy as np
import time
import sys
import os

# 添加当前目录到路径
sys.path.append('.')

try:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndi
    GPU_AVAILABLE = True
    print("✅ GPU环境可用")
except ImportError:
    print("❌ GPU环境不可用")
    GPU_AVAILABLE = False

def create_test_data():
    """创建测试数据"""
    print("\n=== 创建测试数据 ===")
    
    # 创建模拟的城市ID数组 (100x100)
    city_id_array = np.zeros((100, 100), dtype=np.int16)
    city_id_array[20:40, 20:40] = 1  # 城市1
    city_id_array[60:80, 60:80] = 2  # 城市2
    
    # 创建模拟的增长数组
    growth_array = np.zeros((100, 100), dtype=np.uint8)
    growth_array[25:35, 25:35] = 1  # 城市1的增长区域
    growth_array[65:75, 65:75] = 1  # 城市2的增长区域
    
    # 创建模拟的起始年份建成区数组
    start_year_urban_array = np.zeros((100, 100), dtype=np.uint8)
    start_year_urban_array[22:28, 22:28] = 1  # 城市1的原有建成区
    start_year_urban_array[62:68, 62:68] = 1  # 城市2的原有建成区
    
    print(f"城市ID数组形状: {city_id_array.shape}")
    print(f"增长数组形状: {growth_array.shape}")
    print(f"起始建成区数组形状: {start_year_urban_array.shape}")
    print(f"增长像素总数: {np.sum(growth_array)}")
    
    return city_id_array, growth_array, start_year_urban_array

def test_gpu_buffer_creation(growth_array):
    """测试GPU缓冲区创建"""
    print("\n=== 测试GPU缓冲区创建 ===")
    
    if not GPU_AVAILABLE:
        print("❌ GPU不可用，跳过测试")
        return False
    
    try:
        # GPU版本
        start_time = time.time()
        growth_gpu = cp.asarray(growth_array)
        structure = cp_ndi.generate_binary_structure(2, 2)
        dilated_patches = cp_ndi.binary_dilation(growth_gpu, structure=structure)
        buffer_zone = dilated_patches & ~growth_gpu
        buffer_pixels_gpu = int(cp.sum(buffer_zone))
        gpu_time = time.time() - start_time
        
        # CPU版本对比
        from scipy import ndimage as ndi
        start_time = time.time()
        cpu_structure = ndi.generate_binary_structure(2, 2)
        cpu_dilated = ndi.binary_dilation(growth_array, structure=cpu_structure)
        cpu_buffer = cpu_dilated & ~growth_array
        buffer_pixels_cpu = np.sum(cpu_buffer)
        cpu_time = time.time() - start_time
        
        print(f"GPU缓冲区像素数: {buffer_pixels_gpu}")
        print(f"CPU缓冲区像素数: {buffer_pixels_cpu}")
        print(f"GPU处理时间: {gpu_time:.4f}秒")
        print(f"CPU处理时间: {cpu_time:.4f}秒")
        
        if buffer_pixels_gpu == buffer_pixels_cpu:
            print("✅ GPU缓冲区创建测试通过")
            return True
        else:
            print("❌ GPU和CPU结果不一致")
            return False
            
    except Exception as e:
        print(f"❌ GPU缓冲区创建测试失败: {e}")
        return False

def test_gpu_patch_identification(growth_array):
    """测试GPU斑块识别"""
    print("\n=== 测试GPU斑块识别 ===")
    
    if not GPU_AVAILABLE:
        print("❌ GPU不可用，跳过测试")
        return False
    
    try:
        # GPU版本
        start_time = time.time()
        growth_gpu = cp.asarray(growth_array)
        structure = cp_ndi.generate_binary_structure(2, 2)
        labeled_patches_gpu, num_patches_gpu = cp_ndi.label(growth_gpu, structure=structure)
        gpu_time = time.time() - start_time
        
        # CPU版本对比
        from scipy import ndimage as ndi
        start_time = time.time()
        cpu_structure = ndi.generate_binary_structure(2, 2)
        labeled_patches_cpu, num_patches_cpu = ndi.label(growth_array, structure=cpu_structure)
        cpu_time = time.time() - start_time
        
        print(f"GPU检测到斑块数: {num_patches_gpu}")
        print(f"CPU检测到斑块数: {num_patches_cpu}")
        print(f"GPU处理时间: {gpu_time:.4f}秒")
        print(f"CPU处理时间: {cpu_time:.4f}秒")
        
        if num_patches_gpu == num_patches_cpu:
            print("✅ GPU斑块识别测试通过")
            return True
        else:
            print("❌ GPU和CPU结果不一致")
            return False
            
    except Exception as e:
        print(f"❌ GPU斑块识别测试失败: {e}")
        return False

def test_basic_array_operations():
    """测试基本数组操作"""
    print("\n=== 测试基本数组操作 ===")
    
    if not GPU_AVAILABLE:
        print("❌ GPU不可用，跳过测试")
        return False
    
    try:
        # 创建测试数组
        test_array = np.random.randint(0, 10, (50, 50), dtype=np.int32)
        
        # GPU操作
        gpu_array = cp.asarray(test_array)
        gpu_sum = int(cp.sum(gpu_array))
        gpu_max = int(cp.max(gpu_array))
        gpu_min = int(cp.min(gpu_array))
        
        # CPU操作
        cpu_sum = int(np.sum(test_array))
        cpu_max = int(np.max(test_array))
        cpu_min = int(np.min(test_array))
        
        print(f"GPU结果 - 求和: {gpu_sum}, 最大值: {gpu_max}, 最小值: {gpu_min}")
        print(f"CPU结果 - 求和: {cpu_sum}, 最大值: {cpu_max}, 最小值: {cpu_min}")
        
        if gpu_sum == cpu_sum and gpu_max == cpu_max and gpu_min == cpu_min:
            print("✅ 基本数组操作测试通过")
            return True
        else:
            print("❌ GPU和CPU结果不一致")
            return False
            
    except Exception as e:
        print(f"❌ 基本数组操作测试失败: {e}")
        return False

def test_memory_transfer():
    """测试内存传输"""
    print("\n=== 测试内存传输 ===")
    
    if not GPU_AVAILABLE:
        print("❌ GPU不可用，跳过测试")
        return False
    
    try:
        # 创建测试数据
        cpu_data = np.random.rand(100, 100).astype(np.float32)
        
        # CPU到GPU
        start_time = time.time()
        gpu_data = cp.asarray(cpu_data)
        cpu_to_gpu_time = time.time() - start_time
        
        # GPU到CPU
        start_time = time.time()
        cpu_data_back = gpu_data.get()
        gpu_to_cpu_time = time.time() - start_time
        
        # 验证数据完整性
        diff = np.max(np.abs(cpu_data - cpu_data_back))
        
        print(f"CPU->GPU传输时间: {cpu_to_gpu_time:.4f}秒")
        print(f"GPU->CPU传输时间: {gpu_to_cpu_time:.4f}秒")
        print(f"数据差异: {diff:.6f}")
        
        if diff < 1e-6:
            print("✅ 内存传输测试通过")
            return True
        else:
            print("❌ 数据传输有误")
            return False
            
    except Exception as e:
        print(f"❌ 内存传输测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 LEI计算GPU功能简化测试")
    print("=" * 50)
    
    # 创建测试数据
    city_id_array, growth_array, start_year_urban_array = create_test_data()
    
    # 运行测试
    tests = [
        lambda: test_memory_transfer(),
        lambda: test_basic_array_operations(),
        lambda: test_gpu_buffer_creation(growth_array),
        lambda: test_gpu_patch_identification(growth_array)
    ]
    
    test_names = [
        "内存传输",
        "基本数组操作", 
        "GPU缓冲区创建",
        "GPU斑块识别"
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for i, test_func in enumerate(tests):
        try:
            print(f"\n--- 测试 {i+1}/{total_tests}: {test_names[i]} ---")
            if test_func():
                passed_tests += 1
                print(f"✅ {test_names[i]} 测试通过")
            else:
                print(f"❌ {test_names[i]} 测试失败")
        except Exception as e:
            print(f"❌ {test_names[i]} 测试异常: {e}")
    
    print("\n" + "=" * 50)
    print(f"🎯 测试结果: {passed_tests}/{total_tests} 通过")
    
    if passed_tests == total_tests:
        print("🎉 所有LEI核心功能测试通过！")
        print("✅ GPU加速的LEI计算环境配置成功！")
        print("\n💡 建议：")
        print("   1. 可以开始运行完整的LEI计算脚本")
        print("   2. 对于大规模数据，GPU加速效果会更明显")
        print("   3. 如果遇到内存不足，脚本会自动回退到CPU模式")
    elif passed_tests >= total_tests * 0.75:
        print("⚠️ 大部分功能正常，可以尝试运行LEI计算脚本")
        print("💡 如果遇到问题，脚本会自动回退到CPU模式")
    else:
        print("❌ 多项测试失败，建议检查GPU环境配置")
        print("💡 可以尝试重新安装CuPy或使用CPU模式")
    
    return passed_tests >= total_tests * 0.75

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🚀 准备就绪！可以运行GPU加速的LEI计算脚本了！")
    else:
        print("\n⚠️ 建议使用CPU模式运行LEI计算脚本")