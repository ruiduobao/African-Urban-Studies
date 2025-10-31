#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试时间范围功能
验证自定义起始和结束年份的功能是否正常工作
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import Config
from data_processor import DataProcessor
from utils import setup_logging

def test_time_range_functionality():
    """测试时间范围功能"""
    
    # 设置日志
    config_temp = Config()
    logger = setup_logging(config_temp)
    logger.info("开始测试时间范围功能")
    
    try:
        # 测试1: 默认时间范围（全部年份）
        logger.info("\n=== 测试1: 默认时间范围 ===")
        config_default = Config()
        processor_default = DataProcessor(config_default)
        
        # 加载和预处理数据
        raw_data = processor_default.load_data()
        processor_default.process_data(raw_data)
        
        default_data = processor_default.processed_data
        default_years = sorted(default_data['year'].unique())
        logger.info(f"默认时间范围: {default_years[0]}-{default_years[-1]}")
        logger.info(f"数据形状: {default_data.shape}")
        
        # 测试2: 自定义起始年份（1986年开始）
        logger.info("\n=== 测试2: 1986年开始 ===")
        config_1986 = Config()
        config_1986.start_year = 1986
        processor_1986 = DataProcessor(config_1986)
        
        # 加载和预处理数据
        raw_data = processor_1986.load_data()
        processor_1986.process_data(raw_data)
        
        data_1986 = processor_1986.processed_data
        years_1986 = sorted(data_1986['year'].unique())
        logger.info(f"1986年开始时间范围: {years_1986[0]}-{years_1986[-1]}")
        logger.info(f"数据形状: {data_1986.shape}")
        
        # 验证1986年的数据是否使用了1985年的特征
        sample_1986 = data_1986[data_1986['year'] == 1986].iloc[0]
        logger.info(f"1986年样本的expansion: {sample_1986['expansion']}")
        
        # 测试3: 自定义结束年份（2015年结束）
        logger.info("\n=== 测试3: 2015年结束 ===")
        config_2015 = Config()
        config_2015.end_year = 2015
        processor_2015 = DataProcessor(config_2015)
        
        # 加载和预处理数据
        raw_data = processor_2015.load_data()
        processor_2015.process_data(raw_data)
        
        data_2015 = processor_2015.processed_data
        years_2015 = sorted(data_2015['year'].unique())
        logger.info(f"2015年结束时间范围: {years_2015[0]}-{years_2015[-1]}")
        logger.info(f"数据形状: {data_2015.shape}")
        
        # 测试4: 自定义起始和结束年份（1990-2010）
        logger.info("\n=== 测试4: 1990-2010年 ===")
        config_custom = Config()
        config_custom.start_year = 1990
        config_custom.end_year = 2010
        processor_custom = DataProcessor(config_custom)
        
        # 加载和预处理数据
        raw_data = processor_custom.load_data()
        processor_custom.process_data(raw_data)
        
        data_custom = processor_custom.processed_data
        years_custom = sorted(data_custom['year'].unique())
        logger.info(f"自定义时间范围: {years_custom[0]}-{years_custom[-1]}")
        logger.info(f"数据形状: {data_custom.shape}")
        
        # 验证结果
        logger.info("\n=== 验证结果 ===")
        
        # 验证年份范围
        assert years_1986[0] == 1986, f"1986年开始测试失败: 实际开始年份 {years_1986[0]}"
        assert years_2015[-1] == 2015, f"2015年结束测试失败: 实际结束年份 {years_2015[-1]}"
        assert years_custom[0] == 1990 and years_custom[-1] == 2010, f"自定义范围测试失败: 实际范围 {years_custom[0]}-{years_custom[-1]}"
        
        # 验证数据量
        assert len(data_1986) < len(default_data), "1986年开始的数据量应该少于默认数据量"
        assert len(data_2015) < len(default_data), "2015年结束的数据量应该少于默认数据量"
        assert len(data_custom) < len(default_data), "自定义范围的数据量应该少于默认数据量"
        
        logger.info("✅ 所有测试通过！")
        
        # 保存测试结果
        test_results = {
            'default_years': f"{default_years[0]}-{default_years[-1]}",
            'default_shape': default_data.shape,
            'start_1986_years': f"{years_1986[0]}-{years_1986[-1]}",
            'start_1986_shape': data_1986.shape,
            'end_2015_years': f"{years_2015[0]}-{years_2015[-1]}",
            'end_2015_shape': data_2015.shape,
            'custom_1990_2010_years': f"{years_custom[0]}-{years_custom[-1]}",
            'custom_1990_2010_shape': data_custom.shape
        }
        
        results_df = pd.DataFrame([test_results])
        output_path = project_root / "outputs" / "time_range_test_results.csv"
        output_path.parent.mkdir(exist_ok=True)
        results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"测试结果已保存到: {output_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"测试失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = test_time_range_functionality()
    if success:
        print("\n🎉 时间范围功能测试成功！")
        print("\n使用方法:")
        print("1. 在config.py中设置 start_year = 1986 来从1986年开始")
        print("2. 在config.py中设置 end_year = 2015 来到2015年结束")
        print("3. 同时设置两个参数来自定义完整的时间范围")
        print("4. 设置为None或不设置则使用全部年份数据")
    else:
        print("\n❌ 时间范围功能测试失败！")
        sys.exit(1)