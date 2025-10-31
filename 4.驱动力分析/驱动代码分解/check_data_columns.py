# -*- coding: utf-8 -*-
"""
检查数据列名
查看实际数据中包含哪些列名，以便正确配置特征分类

作者: 锐多宝 (ruiduobao)
创建时间: 2025年
"""

import sys
import pandas as pd
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入自定义模块
from config import config
from utils import load_data_safely

def check_data_columns():
    """检查数据列名"""
    print("检查数据列名...")
    print("=" * 80)
    
    try:
        # 加载数据
        data_file = config.data_file_path
        print(f"数据文件路径: {data_file}")
        
        raw_data = load_data_safely(data_file)
        if raw_data is None or raw_data.empty:
            print("❌ 数据加载失败")
            return
        
        print(f"✓ 数据加载成功，形状: {raw_data.shape}")
        
        # 显示所有列名
        print("\n所有列名:")
        print("=" * 80)
        for i, col in enumerate(raw_data.columns, 1):
            print(f"{i:3d}. {col}")
        
        # 按类型分析列名
        print("\n" + "=" * 80)
        print("按模式分析列名:")
        print("=" * 80)
        
        # 地形相关
        terrain_cols = [col for col in raw_data.columns if any(keyword in col.upper() for keyword in ['DEM', 'SLOPE', 'ASPECT', 'ELEVATION', 'TERRAIN'])]
        print(f"\n地形相关列 ({len(terrain_cols)} 个):")
        for col in terrain_cols:
            print(f"  - {col}")
        
        # 区位相关
        location_cols = [col for col in raw_data.columns if any(keyword in col.upper() for keyword in ['LONGITUDE', 'LATITUDE', 'DISTANCE', 'OCEAN', 'RIVER', 'COAST'])]
        print(f"\n区位相关列 ({len(location_cols)} 个):")
        for col in location_cols:
            print(f"  - {col}")
        
        # 气候相关
        climate_cols = [col for col in raw_data.columns if any(keyword in col.upper() for keyword in ['TEMP', 'PRECIP', 'CLIMATE', 'SOLAR', 'RADIATION'])]
        print(f"\n气候相关列 ({len(climate_cols)} 个):")
        for col in climate_cols:
            print(f"  - {col}")
        
        # 制度环境相关
        institutional_cols = [col for col in raw_data.columns if any(keyword in col.upper() for keyword in ['COUNTRY', 'COLONIAL', 'CAPITAL', 'ISO'])]
        print(f"\n制度环境相关列 ({len(institutional_cols)} 个):")
        for col in institutional_cols:
            print(f"  - {col}")
        
        # 人口相关
        population_cols = [col for col in raw_data.columns if any(keyword in col.upper() for keyword in ['LANDSCAN', 'POPULATION', 'POP'])]
        print(f"\n人口相关列 ({len(population_cols)} 个):")
        for col in population_cols:
            print(f"  - {col}")
        
        # 夜光相关
        nightlight_cols = [col for col in raw_data.columns if any(keyword in col.upper() for keyword in ['NTL', 'NIGHTLIGHT', 'LIGHT'])]
        print(f"\n夜光相关列 ({len(nightlight_cols)} 个):")
        for col in nightlight_cols:
            print(f"  - {col}")
        
        # 不透水面相关
        imperv_cols = [col for col in raw_data.columns if any(keyword in col.upper() for keyword in ['IMPERV', 'IMPERVIOUS'])]
        print(f"\n不透水面相关列 ({len(imperv_cols)} 个):")
        for col in imperv_cols[:10]:  # 只显示前10个
            print(f"  - {col}")
        if len(imperv_cols) > 10:
            print(f"  ... 还有 {len(imperv_cols) - 10} 个")
        
        # 其他列
        all_categorized = terrain_cols + location_cols + climate_cols + institutional_cols + population_cols + nightlight_cols + imperv_cols
        other_cols = [col for col in raw_data.columns if col not in all_categorized]
        print(f"\n其他列 ({len(other_cols)} 个):")
        for col in other_cols:
            print(f"  - {col}")
        
        print("\n" + "=" * 80)
        print("检查完成")
        print("=" * 80)
        
        return raw_data.columns.tolist()
        
    except Exception as e:
        print(f"❌ 检查失败: {e}")
        import traceback
        print(f"错误详情: {traceback.format_exc()}")
        return None

if __name__ == "__main__":
    columns = check_data_columns()