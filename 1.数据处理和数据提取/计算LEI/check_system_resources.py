#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统资源检查工具
用于在运行LEI计算前评估系统内存和CPU资源，提供处理模式建议

作者：锐多宝 (ruiduobao)
日期：2025-07-16
"""

import psutil
from multiprocessing import cpu_count

def check_system_resources():
    """
    检查系统资源并提供处理模式建议
    """
    print("="*60)
    print("🔍 系统资源检查工具")
    print("="*60)
    
    # 内存信息
    memory = psutil.virtual_memory()
    total_memory_gb = memory.total / (1024 ** 3)
    available_memory_gb = memory.available / (1024 ** 3)
    used_memory_gb = memory.used / (1024 ** 3)
    memory_percent = memory.percent
    
    print(f"\n💾 内存信息:")
    print(f"  总内存: {total_memory_gb:.1f} GB")
    print(f"  已使用: {used_memory_gb:.1f} GB ({memory_percent:.1f}%)")
    print(f"  可用内存: {available_memory_gb:.1f} GB")
    
    # CPU信息
    cpu_cores = cpu_count()
    cpu_percent = psutil.cpu_percent(interval=1)
    
    print(f"\n🖥️  CPU信息:")
    print(f"  CPU核心数: {cpu_cores}")
    print(f"  当前CPU使用率: {cpu_percent:.1f}%")
    
    # LEI计算资源需求评估
    print(f"\n📊 LEI计算资源需求评估:")
    
    # 计算建议的进程数
    estimated_memory_per_process = 8  # GB
    max_workers_by_memory = max(1, int(available_memory_gb * 0.7 / estimated_memory_per_process))
    max_workers = min(cpu_cores - 2, max_workers_by_memory, 16)
    
    print(f"  每进程预估内存需求: {estimated_memory_per_process} GB")
    print(f"  基于内存的最大进程数: {max_workers_by_memory}")
    print(f"  建议进程数: {max_workers}")
    
    # 处理模式建议
    print(f"\n🎯 处理模式建议:")
    
    if available_memory_gb < 32:
        print(f"  ⚠️  内存较少 ({available_memory_gb:.1f} GB)")
        print(f"  📝 建议: 使用单进程模式")
        print(f"  💡 命令: python step1_single_period.py <end_year> <start_year>")
        
    elif available_memory_gb < 64:
        print(f"  ⚡ 内存适中 ({available_memory_gb:.1f} GB)")
        print(f"  📝 建议: 可尝试多进程模式，但建议先用单进程测试")
        print(f"  💡 命令: python step1_single_period.py <end_year> <start_year> --multiprocess")
        
    else:
        print(f"  🚀 内存充足 ({available_memory_gb:.1f} GB)")
        print(f"  📝 建议: 推荐使用多进程模式以提高处理速度")
        print(f"  💡 命令: python step1_single_period.py <end_year> <start_year> --multiprocess")
    
    # 内存安全检查
    estimated_multiprocess_memory = max_workers * estimated_memory_per_process
    
    print(f"\n🛡️  内存安全评估:")
    print(f"  多进程模式预估内存需求: {estimated_multiprocess_memory:.1f} GB")
    
    if estimated_multiprocess_memory > available_memory_gb * 0.8:
        print(f"  ❌ 多进程模式可能导致内存不足")
        print(f"  💡 建议: 使用单进程模式或等待系统内存释放")
    else:
        print(f"  ✅ 多进程模式内存安全")
    
    # 磁盘空间检查
    disk_usage = psutil.disk_usage('/')
    free_space_gb = disk_usage.free / (1024 ** 3)
    
    print(f"\n💿 磁盘空间:")
    print(f"  可用空间: {free_space_gb:.1f} GB")
    
    if free_space_gb < 10:
        print(f"  ⚠️  磁盘空间不足，可能影响处理结果保存")
    else:
        print(f"  ✅ 磁盘空间充足")
    
    print(f"\n" + "="*60)
    print(f"💡 提示: 运行前请确保关闭不必要的程序以释放内存")
    print(f"📖 详细说明请参考: README_优化版LEI计算.md")
    print("="*60)

if __name__ == "__main__":
    check_system_resources()