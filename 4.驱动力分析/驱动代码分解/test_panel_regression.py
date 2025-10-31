#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试面板回归功能
"""

import pandas as pd
import numpy as np
from panel_data_builder import PanelDataBuilder
from config import Config
import traceback

def test_panel_regression():
    """测试面板回归功能"""
    try:
        # 初始化配置和构建器
        config = Config()
        panel_builder = PanelDataBuilder(config)
        
        # 加载处理后的数据
        data_path = "F:\\BaiduSyncdisk\\论文\\非洲城市发展和驱动力分析\\代码\\基于GISA不透水面分析_2025.07.16\\4.驱动力分析\\分析结果\\processed_data.csv"
        print(f"加载数据: {data_path}")
        
        data = pd.read_csv(data_path)
        print(f"数据形状: {data.shape}")
        print(f"数据列: {list(data.columns)}")
        
        # 构建面板数据
        print("\n构建面板数据...")
        panel_data = panel_builder.build_panel_data(data)
        print(f"面板数据形状: {panel_data.shape}")
        
        # 设置面板数据
        panel_builder.panel_data = panel_data
        
        # 测试面板回归
        print("\n开始面板回归测试...")
        
        # 选择目标变量
        target = 'expansion'
        if target not in panel_data.columns:
            print(f"目标变量 {target} 不存在，可用列: {list(panel_data.columns)}")
            return
        
        # 准备自变量
        exclude_cols = [target, 'City_ID', 'city_id', 'Year', 'year', 'fid_1', 'ORIG_FID', 'old_fid']
        independent_vars = [col for col in panel_data.columns 
                          if col not in exclude_cols and 
                          panel_data[col].dtype in ['int64', 'float64']]
        
        print(f"目标变量: {target}")
        print(f"自变量数量: {len(independent_vars)}")
        print(f"前10个自变量: {independent_vars[:10]}")
        
        # 运行面板回归
        result = panel_builder.run_panel_regression(
            dependent_var=target,
            independent_vars=independent_vars[:10]  # 限制变量数量
        )
        
        print("\n面板回归成功完成!")
        print(f"结果类型: {type(result)}")
        if isinstance(result, dict):
            print(f"结果键: {list(result.keys())}")
        
    except Exception as e:
        print(f"\n面板回归测试失败: {e}")
        print(f"错误详情: {traceback.format_exc()}")

if __name__ == "__main__":
    test_panel_regression()