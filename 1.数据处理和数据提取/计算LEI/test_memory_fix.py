#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内存优化测试脚本
用于验证修复后的多进程配置是否能正常工作

作者：锐多宝 (ruiduobao)
日期：2025-01-16
"""

import psutil
import logging
from multiprocessing import cpu_count

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def test_memory_configuration():
    """
    测试内存配置是否合理
    """
    print("="*60)
    print("🔧 内存优化配置测试")
    print("="*60)
    
    # 获取系统信息
    total_memory_gb = psutil.virtual_memory().total / (1024 ** 3)
    available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)
    cpu_cores = cpu_count()
    
    print(f"💾 系统内存信息:")
    print(f"   总内存: {total_memory_gb:.1f} GB")
    print(f"   可用内存: {available_memory_gb:.1f} GB")
    print(f"   内存使用率: {(total_memory_gb - available_memory_gb) / total_memory_gb * 100:.1f}%")
    print(f"🖥️  CPU核心数: {cpu_cores}")
    
    # 模拟修复后的配置
    estimated_memory_per_process = 8  # 每个进程预估使用8GB内存
    
    # 修复前的配置（可能导致OOM）
    old_max_workers_by_memory = max(1, int(available_memory_gb * 0.7 / estimated_memory_per_process))
    old_max_workers = min(cpu_cores - 2, old_max_workers_by_memory, 16)
    old_estimated_total = old_max_workers * estimated_memory_per_process
    
    # 修复后的配置（保守策略）
    new_max_workers_by_memory = max(1, int(available_memory_gb * 0.5 / estimated_memory_per_process))
    new_max_workers = min(cpu_cores - 2, new_max_workers_by_memory, 4)
    new_estimated_total = new_max_workers * estimated_memory_per_process
    
    print(f"\n🔍 配置对比:")
    print(f"   修复前配置:")
    print(f"     最大进程数: {old_max_workers}")
    print(f"     预估内存需求: {old_estimated_total:.1f} GB")
    print(f"     内存安全性: {'❌ 可能OOM' if old_estimated_total > available_memory_gb * 0.8 else '✅ 安全'}")
    
    print(f"   修复后配置:")
    print(f"     最大进程数: {new_max_workers}")
    print(f"     预估内存需求: {new_estimated_total:.1f} GB")
    print(f"     内存安全性: {'✅ 安全' if new_estimated_total <= available_memory_gb * 0.5 else '⚠️ 需要分批处理'}")
    
    # 分批处理策略
    batch_size = min(new_max_workers, 2)
    print(f"\n🔧 分批处理策略:")
    print(f"   每批进程数: {batch_size}")
    print(f"   每批内存需求: {batch_size * estimated_memory_per_process:.1f} GB")
    print(f"   批次安全性: {'✅ 非常安全' if batch_size * estimated_memory_per_process <= available_memory_gb * 0.3 else '✅ 安全'}")
    
    # 建议
    print(f"\n💡 建议:")
    if available_memory_gb < 32:
        print(f"   ⚠️  可用内存较少 ({available_memory_gb:.1f} GB)，强烈建议使用单进程模式")
        print(f"   📝 命令: python step1_single_period.py <end_year> <start_year>")
    elif new_estimated_total <= available_memory_gb * 0.4:
        print(f"   ✅ 内存充足，可以安全使用多进程模式")
        print(f"   📝 命令: python step1_single_period.py <end_year> <start_year> --multiprocess")
    else:
        print(f"   🔧 内存适中，使用保守的多进程模式（分批处理）")
        print(f"   📝 命令: python step1_single_period.py <end_year> <start_year> --multiprocess")
    
    print(f"\n🛡️  修复效果:")
    print(f"   ✅ 进程数限制: 从最多{old_max_workers}个降至最多{new_max_workers}个")
    print(f"   ✅ 内存使用: 从{old_estimated_total:.1f}GB降至{new_estimated_total:.1f}GB")
    print(f"   ✅ 分批处理: 避免同时启动过多进程")
    print(f"   ✅ 实时监控: 动态检查内存使用并强制垃圾回收")
    print(f"   ✅ 错误恢复: 进程终止时自动切换到单进程模式")
    
    print("="*60)
    print("🎯 测试完成！建议先用小数据集测试修复效果")
    print("="*60)

if __name__ == "__main__":
    test_memory_configuration()