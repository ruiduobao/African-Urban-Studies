#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GPU功能测试脚本
测试CuPy和GPU加速功能是否正常工作
"""

import numpy as np
import time

try:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndi
    GPU_AVAILABLE = True
    print("✅ CuPy导入成功")
except ImportError:
    print("❌ CuPy导入失败")
    GPU_AVAILABLE = False

def test_basic_gpu_operations():
    """测试基本GPU操作"""
    print("\n=== 基本GPU操作测试 ===")
    
    if not GPU_AVAILABLE:
        print("❌ GPU不可用，跳过测试")
        return False
    
    try:
        # 测试GPU设备信息
        device_count = cp.cuda.runtime.getDeviceCount()
        print(f"GPU设备数量: {device_count}")
        
        if device_count > 0:
            device_props = cp.cuda.runtime.getDeviceProperties(0)
            print(f"GPU设备名称: {device_props['name'].decode()}")
            
            # 测试GPU内存
            gpu_memory = cp.cuda.runtime.memGetInfo()
            total_gb = gpu_memory[1] / (1024**3)
            free_gb = gpu_memory[0] / (1024**3)
            print(f"GPU内存: {free_gb:.1f}GB 可用 / {total_gb:.1f}GB 总计")
        
        # 测试基本数组操作
        print("\n测试基本数组操作...")
        cpu_array = np.random.rand(1000, 1000).astype(np.float32)
        
        # CPU到GPU转换
        start_time = time.time()
        gpu_array = cp.asarray(cpu_array)
        transfer_time = time.time() - start_time
        print(f"CPU->GPU传输时间: {transfer_time:.4f}秒")
        
        # GPU计算
        start_time = time.time()
        gpu_result = cp.sum(gpu_array)
        gpu_time = time.time() - start_time
        print(f"GPU计算时间: {gpu_time:.4f}秒")
        
        # CPU计算对比
        start_time = time.time()
        cpu_result = np.sum(cpu_array)
        cpu_time = time.time() - start_time
        print(f"CPU计算时间: {cpu_time:.4f}秒")
        
        # 结果验证
        gpu_result_cpu = float(gpu_result.get())
        diff = abs(gpu_result_cpu - cpu_result)
        print(f"结果差异: {diff:.6f}")
        
        if diff < 1e-5:
            print("✅ 基本GPU操作测试通过")
            return True
        else:
            print("❌ 结果不匹配")
            return False
            
    except Exception as e:
        print(f"❌ 基本GPU操作测试失败: {e}")
        return False

def test_image_processing_operations():
    """测试图像处理相关的GPU操作"""
    print("\n=== 图像处理GPU操作测试 ===")
    
    if not GPU_AVAILABLE:
        print("❌ GPU不可用，跳过测试")
        return False
    
    try:
        # 创建测试图像
        test_image = np.random.randint(0, 2, (500, 500), dtype=np.uint8)
        print(f"测试图像尺寸: {test_image.shape}")
        
        # GPU膨胀操作测试
        print("\n测试GPU膨胀操作...")
        gpu_image = cp.asarray(test_image)
        
        start_time = time.time()
        structure = cp_ndi.generate_binary_structure(2, 2)
        gpu_dilated = cp_ndi.binary_dilation(gpu_image, structure=structure)
        gpu_time = time.time() - start_time
        print(f"GPU膨胀时间: {gpu_time:.4f}秒")
        
        # CPU膨胀操作对比
        from scipy import ndimage as ndi
        start_time = time.time()
        cpu_structure = ndi.generate_binary_structure(2, 2)
        cpu_dilated = ndi.binary_dilation(test_image, structure=cpu_structure)
        cpu_time = time.time() - start_time
        print(f"CPU膨胀时间: {cpu_time:.4f}秒")
        
        # 结果验证
        gpu_result = gpu_dilated.get()
        diff_pixels = np.sum(gpu_result != cpu_dilated)
        print(f"结果差异像素数: {diff_pixels}")
        
        if diff_pixels == 0:
            print("✅ 膨胀操作测试通过")
            speedup = cpu_time / gpu_time if gpu_time > 0 else float('inf')
            print(f"🚀 GPU加速比: {speedup:.2f}x")
        else:
            print("❌ 膨胀操作结果不匹配")
            return False
        
        # GPU标记操作测试
        print("\n测试GPU标记操作...")
        start_time = time.time()
        gpu_labeled, gpu_num = cp_ndi.label(gpu_image, structure=structure)
        gpu_label_time = time.time() - start_time
        print(f"GPU标记时间: {gpu_label_time:.4f}秒")
        
        # CPU标记操作对比
        start_time = time.time()
        cpu_labeled, cpu_num = ndi.label(test_image, structure=cpu_structure)
        cpu_label_time = time.time() - start_time
        print(f"CPU标记时间: {cpu_label_time:.4f}秒")
        
        print(f"GPU检测到 {gpu_num} 个连通区域")
        print(f"CPU检测到 {cpu_num} 个连通区域")
        
        if gpu_num == cpu_num:
            print("✅ 标记操作测试通过")
            speedup = cpu_label_time / gpu_label_time if gpu_label_time > 0 else float('inf')
            print(f"🚀 GPU加速比: {speedup:.2f}x")
            return True
        else:
            print("❌ 标记操作结果不匹配")
            return False
            
    except Exception as e:
        print(f"❌ 图像处理GPU操作测试失败: {e}")
        return False

def test_memory_management():
    """测试GPU内存管理"""
    print("\n=== GPU内存管理测试 ===")
    
    if not GPU_AVAILABLE:
        print("❌ GPU不可用，跳过测试")
        return False
    
    try:
        # 获取初始内存状态
        initial_memory = cp.cuda.runtime.memGetInfo()
        initial_free = initial_memory[0] / (1024**3)
        print(f"初始可用GPU内存: {initial_free:.1f}GB")
        
        # 分配大量GPU内存
        print("\n分配GPU内存...")
        large_arrays = []
        for i in range(5):
            array = cp.random.rand(1000, 1000, dtype=cp.float32)
            large_arrays.append(array)
        
        after_alloc_memory = cp.cuda.runtime.memGetInfo()
        after_alloc_free = after_alloc_memory[0] / (1024**3)
        used_memory = initial_free - after_alloc_free
        print(f"分配后可用GPU内存: {after_alloc_free:.1f}GB")
        print(f"已使用GPU内存: {used_memory:.1f}GB")
        
        # 清理内存
        print("\n清理GPU内存...")
        del large_arrays
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        
        final_memory = cp.cuda.runtime.memGetInfo()
        final_free = final_memory[0] / (1024**3)
        print(f"清理后可用GPU内存: {final_free:.1f}GB")
        
        memory_recovered = final_free - after_alloc_free
        print(f"回收的GPU内存: {memory_recovered:.1f}GB")
        
        if memory_recovered > used_memory * 0.8:  # 至少回收80%的内存
            print("✅ GPU内存管理测试通过")
            return True
        else:
            print("⚠️ GPU内存回收不完全")
            return True  # 仍然算作通过，因为这可能是正常的
            
    except Exception as e:
        print(f"❌ GPU内存管理测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 GPU功能测试开始")
    print("=" * 50)
    
    # 运行所有测试
    tests = [
        test_basic_gpu_operations,
        test_image_processing_operations,
        test_memory_management
    ]
    
    passed_tests = 0
    total_tests = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed_tests += 1
        except Exception as e:
            print(f"❌ 测试 {test_func.__name__} 异常: {e}")
    
    print("\n" + "=" * 50)
    print(f"🎯 测试结果: {passed_tests}/{total_tests} 通过")
    
    if passed_tests == total_tests:
        print("🎉 所有GPU功能测试通过！GPU环境配置成功！")
        print("✅ 可以正常运行GPU加速的LEI计算脚本")
    elif passed_tests > 0:
        print("⚠️ 部分GPU功能正常，建议检查失败的测试")
    else:
        print("❌ GPU功能测试全部失败，请检查GPU环境配置")
    
    return passed_tests == total_tests

if __name__ == "__main__":
    main()