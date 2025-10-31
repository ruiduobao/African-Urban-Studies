# -*- coding: utf-8 -*-
"""
配置文件模块
包含所有分析所需的配置参数和路径设置

作者: 驱动力分析系统
创建时间: 2025年
"""

import os
from pathlib import Path
from datetime import datetime

class Config:
    """配置类，包含所有分析参数和路径设置"""
    
    def __init__(self):
        # 基础路径设置
        self.base_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析")
        self.data_dir = self.base_dir / "数据"
        self.output_dir = self.base_dir / "分析结果"
        self.visualization_dir = self.output_dir / "visualizations"
        
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.visualization_dir.mkdir(parents=True, exist_ok=True)
        
        # 当前运行的时间戳（用于创建唯一的输出目录）
        self.current_timestamp = None
        
        # 数据文件路径 - 使用原始代码中的数据文件
        # 驱动要素数据（包含固定和时变驱动因子）
        self.base_data_path = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\要素提取值_2025.05.21\总共提取到的要素值\cities_with_dem_ntl_coords_ocean_distance_cal_landscan_OceanDistance_ERA5_coordinates_RiverDistance_Countries_addname.csv")
        
        # 不透水面增长数据
        self.time_series_path = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv")
        
        # 主数据文件路径（兼容性属性）
        self.data_file_path = self.time_series_path
        
        self.data_files = {
            'base_data': self.base_data_path,  # 驱动要素数据
            'time_series': self.time_series_path,  # 不透水面增长数据
            'main_data': self.time_series_path  # 向后兼容
        }
        
        # 目标变量配置
        self.target_variables = {
            'expansion': '年度扩张量',
            'log_expansion': '对数扩张量', 
            'expansion_normalized': '标准化扩张量',
            'expansion_95': '95%截断扩张量',
            'cumulative_expansion': '累积扩张量'
        }
        
        # 特征分类配置 - 使用具体特征名称而非通配符模式
        self.feature_categories = {
            '时间效应': ['year_trend', 'year_trend_sq'],
            '地形因子': ['DEM_MEAN', 'DEM_STD', 'SLOPE_MEAN', 'SLOPE_STD', 'DEM_std', 'ASPECT_MEA'],
            '区位因子': ['longitude', 'latitude', 'distance_to_coast', 'distance_to_capital', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
            '气候因子': ['TEMP_MEAN', 'TEMP_STD', 'PREC_MEAN', 'PREC_STD', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
            '制度环境因子': ['COUNTRY_ISO', 'COUNTRY_ISO_encoded', 'FORMER_COLONIAL_POWER', 'FORMER_COLONIAL_POWER_encoded'],
            '人口因子': ['landscan_sum', 'landscan_sum_lag1', '*landscan_sum*'],  # 时变人口因子，包含通配符匹配
            '夜光因子': ['NTL', 'NTL_lag1', '*NTL*']  # 时变夜光因子，包含通配符匹配
        }
        
        # 数据处理配置
        self.missing_value_strategy = 'keep_nan'  # 缺失值处理策略: 'mean', 'median', 'mode', 'drop', 'forward_fill', 'zero_fill', 'keep_nan'
        
        # 时间范围配置
        self.start_year = 2000  # 模型起始年份，None表示使用数据中的最早年份
        self.end_year = 2021   # 模型结束年份，None表示使用数据中的最晚年份
        
        # 模型参数配置
        self.model_params = {
            'xgboost': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            },
            'cross_validation': {
                'cv_folds': 5,
                'test_size': 0.2,
                'random_state': 42
            }
        }
        
        # 可视化配置
        self.visualization_config = {
            'figure_size': (12, 8),
            'dpi': 300,
            'font_family': 'SimHei',  # 支持中文
            'color_palette': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'],
            'save_format': 'png'
        }
        
        # SHAP分析配置
        self.shap_config = {
            'max_display': 20,
            'sample_size': None,  # 用于SHAP计算的样本数量，None表示使用全部数据
            'save_values': True
        }
        
        # 面板回归配置
        self.panel_config = {
            'entity_effects': True,
            'time_effects': True,
            'cluster_entity': True,
            'cluster_time': True
        }
        
        # 输出文件名配置
        self.output_files = {
            'feature_importance': 'feature_importance_{}.csv',
            'model_performance': 'model_performance_summary.txt',
            'shap_values': 'shap_values_by_city_{}.csv',
            'panel_results': 'panel_regression_results.txt',
            'analysis_report': 'analysis_report_{}.txt'
        }
        
        # 日志配置
        self.logging_config = {
            'level': 'INFO',
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'file': self.output_dir / 'analysis.log'
        }
    
    def get_output_path(self, filename_key, *args):
        """获取输出文件的完整路径"""
        filename_template = self.output_files.get(filename_key, filename_key)
        filename = filename_template.format(*args) if args else filename_template
        return self.output_dir / filename
    
    def get_visualization_path(self, filename):
        """获取可视化文件的完整路径"""
        return self.get_timestamped_visualization_dir() / filename
    
    def get_timestamped_visualization_dir(self):
        """获取带时间戳的可视化目录"""
        if self.current_timestamp is None:
            self.current_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        timestamped_dir = self.visualization_dir / f"run_{self.current_timestamp}"
        timestamped_dir.mkdir(parents=True, exist_ok=True)
        return timestamped_dir
    
    def reset_timestamp(self):
        """重置时间戳，用于新的分析运行"""
        self.current_timestamp = None
    
    def validate_paths(self):
        """验证所有必要的路径是否存在"""
        missing_paths = []
        
        # 检查数据文件
        for key, path in self.data_files.items():
            if not path.exists():
                missing_paths.append(f"数据文件 {key}: {path}")
        
        if missing_paths:
            print("警告：以下路径不存在：")
            for path in missing_paths:
                print(f"  - {path}")
        
        return len(missing_paths) == 0

# 创建全局配置实例
config = Config()