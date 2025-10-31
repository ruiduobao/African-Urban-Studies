#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
修改Step1.驱动力最终代码.py文件，添加缺失的模型配置

目标：在target_configs中添加两个缺失的模型组合：
1. expansion_no_temporal: 扩张量（95%截断）无时间效应
2. log_expansion_no_temporal: 对数扩张量（无时间效应）

作者：锐多宝 (ruiduobao)
日期：2025年1月
"""

import os
import re
import shutil
from datetime import datetime

def modify_target_configs():
    """修改target_configs配置，添加缺失的模型组合"""
    
    # 文件路径
    original_file = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\Step1.驱动力最终代码.py"
    backup_file = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\Step1.驱动力最终代码_backup.py"
    
    # 创建备份
    print(f"创建备份文件: {backup_file}")
    shutil.copy2(original_file, backup_file)
    
    # 读取原文件
    with open(original_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 定义新的target_configs配置
    new_target_configs = '''        target_configs = {
            'expansion': {
                'name': '扩张量（95%截断）',
                'target': 'expansion',
                'description': '95%分位数截断后的扩张量'
            },
            'expansion_no_temporal': {
                'name': '扩张量（95%截断）无时间效应',
                'target': 'expansion',
                'description': '95%分位数截断后的扩张量（不包含时间效应特征）',
                'exclude_temporal': True
            },
            'log_expansion': {
                'name': '对数扩张量', 
                'target': 'log_expansion',
                'description': '对数变换后的扩张量'
            },
            'log_expansion_no_temporal': {
                'name': '对数扩张量（无时间效应）',
                'target': 'log_expansion',
                'description': '对数变换后的扩张量（不包含时间效应特征）',
                'exclude_temporal': True
            },
            'expansion_normalized': {
                'name': '标准化扩张量',
                'target': 'expansion_normalized', 
                'description': '按年份标准化的扩张量'
            },
            'expansion_normalized_no_temporal': {
                'name': '标准化扩张量（无时间效应）',
                'target': 'expansion_normalized',
                'description': '按年份标准化的扩张量（不包含时间效应特征）',
                'exclude_temporal': True
            }
        }'''
    
    # 查找并替换target_configs部分
    pattern = r'(\s+)target_configs = \{[\s\S]*?\n\s+\}'
    
    match = re.search(pattern, content)
    if match:
        print("找到target_configs配置，正在替换...")
        content = re.sub(pattern, new_target_configs, content)
        print("✓ target_configs配置已更新")
    else:
        print("❌ 未找到target_configs配置")
        return False
    
    # 写入修改后的内容
    with open(original_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✓ 文件已更新: {original_file}")
    print("\n新增的模型配置:")
    print("1. expansion_no_temporal: 扩张量（95%截断）无时间效应")
    print("2. log_expansion_no_temporal: 对数扩张量（无时间效应）")
    print("\n完整的6个模型配置:")
    print("1. expansion: 扩张量（95%截断）")
    print("2. expansion_no_temporal: 扩张量（95%截断）无时间效应")
    print("3. log_expansion: 对数扩张量")
    print("4. log_expansion_no_temporal: 对数扩张量（无时间效应）")
    print("5. expansion_normalized: 标准化扩张量")
    print("6. expansion_normalized_no_temporal: 标准化扩张量（无时间效应）")
    
    return True

def explain_model_meanings():
    """解释各种模型的含义"""
    print("\n" + "="*80)
    print("模型配置含义解释")
    print("="*80)
    
    explanations = {
        "扩张量（95%截断）": {
            "含义": "原始年度扩张量经过95%分位数截断处理，去除极端异常值",
            "用途": "保持数据原始分布特征的同时控制异常值影响",
            "时间效应": "包含时间趋势、累积扩张等时间相关特征"
        },
        "扩张量（95%截断）无时间效应": {
            "含义": "95%截断的扩张量，但排除所有时间效应特征",
            "用途": "分析纯粹的空间和环境驱动因子对扩张的影响",
            "时间效应": "排除year_trend、cumulative_expansion等时间特征"
        },
        "对数扩张量": {
            "含义": "对扩张量进行log(1+x)变换，压缩数据分布",
            "用途": "处理数据的偏态分布，提高模型稳定性",
            "时间效应": "包含时间趋势、累积扩张等时间相关特征"
        },
        "对数扩张量（无时间效应）": {
            "含义": "对数变换的扩张量，但排除时间效应特征",
            "用途": "在压缩分布的基础上分析非时间驱动因子",
            "时间效应": "排除year_trend、cumulative_expansion等时间特征"
        },
        "标准化扩张量": {
            "含义": "按年份对扩张量进行标准化：(x-μ_t)/σ_t",
            "用途": "消除年际差异，提高不同年份数据的可比性",
            "时间效应": "包含时间趋势、累积扩张等时间相关特征"
        },
        "标准化扩张量（无时间效应）": {
            "含义": "标准化的扩张量，但排除时间效应特征",
            "用途": "在消除年际差异的基础上分析非时间驱动因子",
            "时间效应": "排除year_trend、cumulative_expansion等时间特征"
        }
    }
    
    for model_name, details in explanations.items():
        print(f"\n【{model_name}】")
        print(f"  含义：{details['含义']}")
        print(f"  用途：{details['用途']}")
        print(f"  时间效应：{details['时间效应']}")
    
    print("\n" + "="*80)
    print("为什么需要这6种模型配置？")
    print("="*80)
    print("1. 【数据处理维度】：原始截断 vs 对数变换 vs 标准化")
    print("   - 原始截断：保持数据原始特征")
    print("   - 对数变换：处理偏态分布")
    print("   - 标准化：消除年际差异")
    print("\n2. 【时间效应维度】：包含时间效应 vs 排除时间效应")
    print("   - 包含时间效应：分析完整的驱动机制")
    print("   - 排除时间效应：分析纯粹的空间环境驱动力")
    print("\n3. 【分析目的】：")
    print("   - 全面性：覆盖不同的数据处理方法")
    print("   - 对比性：量化时间效应的贡献")
    print("   - 稳健性：验证结果的一致性")

if __name__ == "__main__":
    print("开始修改Step1.驱动力最终代码.py文件...")
    print(f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 执行修改
    success = modify_target_configs()
    
    if success:
        print("\n✓ 文件修改完成！")
        
        # 解释模型含义
        explain_model_meanings()
        
        print("\n" + "="*80)
        print("下一步操作建议：")
        print("="*80)
        print("1. 运行修改后的代码验证功能")
        print("2. 更新LaTeX文档，添加新模型的说明")
        print("3. 将LaTeX转换为Word文档")
        print("4. 检查所有6个模型的运行结果")
        
    else:
        print("\n❌ 文件修改失败！")
        print("请检查文件路径和内容格式")