# -*- coding: utf-8 -*-
"""
数据处理模块
负责数据加载、清洗、预处理和特征工程

作者: 驱动力分析系统
创建时间: 2025年
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from config import config
from utils import (
    load_data_safely, handle_missing_values, detect_outliers,
    calculate_statistics, validate_data_quality, categorize_features
)

class DataProcessor:
    """数据处理类，负责数据的加载、清洗和预处理"""
    
    def __init__(self, config_obj=None):
        """初始化数据处理器
        
        Args:
            config_obj: 配置对象，默认使用全局配置
        """
        self.config = config_obj or config
        self.logger = logging.getLogger(__name__)
        
        # 数据存储
        self.raw_data = None
        self.processed_data = None
        self.feature_categories = {}
        self.data_quality_report = {}
        
        # 预处理器
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        
    def load_data(self, data_path: Optional[Path] = None) -> pd.DataFrame:
        """加载驱动要素数据和不透水面增长数据并合并
        
        Args:
            data_path: 数据文件路径，默认使用配置中的主数据文件
        
        Returns:
            合并后的数据框
        """
        self.logger.info("开始加载驱动要素数据和不透水面增长数据...")
        
        # 尝试不同的编码格式
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
        
        # 加载驱动要素数据（包含固定和时变驱动因子）
        base_data = None
        base_data_path = self.config.data_files['base_data']
        self.logger.info(f"正在加载驱动要素数据: {base_data_path}")
        
        for encoding in encodings:
            try:
                base_data = load_data_safely(base_data_path, encoding=encoding)
                if base_data is not None:
                    self.logger.info(f"驱动要素数据加载成功，使用编码: {encoding}")
                    self.logger.info(f"驱动要素数据形状: {base_data.shape}")
                    break
            except Exception as e:
                self.logger.warning(f"使用编码 {encoding} 加载驱动要素数据失败: {e}")
                continue
        
        if base_data is None:
            raise ValueError(f"无法加载驱动要素数据文件: {base_data_path}")
        
        # 加载不透水面增长数据
        time_series_data = None
        time_series_path = self.config.data_files['time_series']
        self.logger.info(f"正在加载不透水面增长数据: {time_series_path}")
        
        for encoding in encodings:
            try:
                time_series_data = load_data_safely(time_series_path, encoding=encoding)
                if time_series_data is not None:
                    self.logger.info(f"不透水面增长数据加载成功，使用编码: {encoding}")
                    self.logger.info(f"不透水面增长数据形状: {time_series_data.shape}")
                    break
            except Exception as e:
                self.logger.warning(f"使用编码 {encoding} 加载不透水面增长数据失败: {e}")
                continue
        
        if time_series_data is None:
            raise ValueError(f"无法加载不透水面增长数据文件: {time_series_path}")
        
        # 检查必要字段
        # 驱动要素数据使用old_fid字段
        if 'old_fid' not in base_data.columns:
            raise ValueError("驱动要素数据缺少必要字段: old_fid")
        
        # 不透水面数据使用City_ID字段
        if 'City_ID' not in time_series_data.columns:
            raise ValueError("不透水面增长数据缺少必要字段: City_ID")
        
        # 统一ID字段名称，将City_ID重命名为old_fid以便匹配
        time_series_data = time_series_data.rename(columns={'City_ID': 'old_fid'})
        
        # 数据匹配检查
        base_cities = set(base_data['old_fid'])
        time_cities = set(time_series_data['old_fid'])
        common_cities = base_cities & time_cities
        
        self.logger.info(f"数据匹配检查:")
        self.logger.info(f"  驱动要素数据城市: {len(base_cities)} 个")
        self.logger.info(f"  不透水面数据城市: {len(time_cities)} 个")
        self.logger.info(f"  共同城市: {len(common_cities)} 个")
        
        # 合并数据
        self.logger.info("合并驱动要素数据和不透水面增长数据...")
        self.raw_data = pd.merge(base_data, time_series_data, on='old_fid', how='inner')
        self.logger.info(f"合并后数据形状: {self.raw_data.shape}")
        
        if len(common_cities) < 100:
            self.logger.warning(f"⚠️ 共同城市数量较少，可能影响分析结果")
        
        return self.raw_data
    
    def validate_data(self, required_columns: List[str] = None) -> Dict:
        """验证数据质量
        
        Args:
            required_columns: 必需的列名列表
        
        Returns:
            数据质量报告
        """
        if self.raw_data is None:
            raise ValueError("请先加载数据")
        
        self.logger.info("开始数据质量验证")
        
        self.data_quality_report = validate_data_quality(
            self.raw_data, required_columns
        )
        
        # 记录关键信息
        self.logger.info(f"数据行数: {self.data_quality_report['total_rows']}")
        self.logger.info(f"数据列数: {self.data_quality_report['total_columns']}")
        self.logger.info(f"重复行数: {self.data_quality_report['duplicate_rows']}")
        
        # 检查缺失值
        missing_summary = {k: v for k, v in self.data_quality_report['missing_values'].items() if v > 0}
        if missing_summary:
            self.logger.warning(f"发现缺失值: {missing_summary}")
        
        # 检查异常值
        outlier_summary = {k: v for k, v in self.data_quality_report['outliers'].items() if v > 0}
        if outlier_summary:
            self.logger.warning(f"发现异常值: {outlier_summary}")
        
        return self.data_quality_report
    
    def clean_data(self, 
                   remove_duplicates: bool = True,
                   handle_missing: str = None,
                   handle_outliers: bool = False,
                   outlier_method: str = 'iqr',
                   outlier_threshold: float = 1.5) -> pd.DataFrame:
        """清洗数据
        
        Args:
            remove_duplicates: 是否移除重复行
            handle_missing: 缺失值处理策略，如果为None则使用配置中的策略
            handle_outliers: 是否处理异常值
            outlier_method: 异常值检测方法
            outlier_threshold: 异常值阈值
        
        Returns:
            清洗后的数据框
        """
        if self.raw_data is None:
            raise ValueError("请先加载数据")
        
        self.logger.info("开始数据清洗")
        
        # 复制数据
        cleaned_data = self.raw_data.copy()
        
        # 移除重复行
        if remove_duplicates:
            initial_rows = len(cleaned_data)
            cleaned_data = cleaned_data.drop_duplicates()
            removed_rows = initial_rows - len(cleaned_data)
            if removed_rows > 0:
                self.logger.info(f"移除重复行: {removed_rows}")
        
        # 处理缺失值
        # 如果没有指定策略，使用配置中的策略
        if handle_missing is None:
            handle_missing = getattr(self.config, 'missing_value_strategy', 'mean')
        
        if handle_missing != 'none' and handle_missing != 'keep_nan':
            self.logger.info(f"处理缺失值，策略: {handle_missing}")
            cleaned_data = handle_missing_values(cleaned_data, strategy=handle_missing)
        elif handle_missing == 'keep_nan':
            self.logger.info("保留缺失值，不进行填充")
            # 对于keep_nan策略，我们仍然需要对时变特征进行特殊处理
            # 因为原始代码中对NTL和人口数据使用了fillna(0)
            self._handle_time_varying_missing_values(cleaned_data)
        else:
            self.logger.info("跳过缺失值处理")
        
        # 处理异常值
        if handle_outliers:
            self.logger.info(f"处理异常值，方法: {outlier_method}")
            numeric_columns = cleaned_data.select_dtypes(include=[np.number]).columns
            
            for col in numeric_columns:
                outlier_mask = detect_outliers(
                    cleaned_data[col], 
                    method=outlier_method, 
                    threshold=outlier_threshold
                )
                outlier_count = outlier_mask.sum()
                
                if outlier_count > 0:
                    self.logger.info(f"列 {col} 发现 {outlier_count} 个异常值")
                    # 使用中位数替换异常值
                    median_value = cleaned_data[col].median()
                    cleaned_data.loc[outlier_mask, col] = median_value
        
        self.processed_data = cleaned_data
        self.logger.info(f"数据清洗完成，最终数据形状: {cleaned_data.shape}")
        
        return cleaned_data
    
    def _handle_time_varying_missing_values(self, data: pd.DataFrame):
        """处理时变特征的缺失值
        
        对于keep_nan策略，我们仍然需要对时变特征（NTL和人口数据）进行特殊处理，
        因为缺失值在这些情况下通常意味着没有观测值，应该用0填充。
        
        Args:
            data: 数据框
        """
        # 识别时变特征列
        time_varying_patterns = ['NTL_', 'landscan_sum_', 'landscan_mean_']
        
        for pattern in time_varying_patterns:
            matching_cols = [col for col in data.columns if col.startswith(pattern)]
            
            for col in matching_cols:
                if data[col].isnull().any():
                    missing_count = data[col].isnull().sum()
                    self.logger.info(f"时变特征 {col} 的缺失值用0填充: {missing_count} 个")
                    data[col] = data[col].fillna(0)
    
    def create_features(self, 
                       target_columns: List[str] = None,
                       create_ratios: bool = True,
                       create_lags: bool = True,
                       lag_periods: List[int] = [1, 2, 3],
                       create_interactions: bool = False) -> pd.DataFrame:
        """特征工程
        
        Args:
            target_columns: 目标变量列名
            create_ratios: 是否创建比率特征
            create_lags: 是否创建滞后特征
            lag_periods: 滞后期数列表
            create_interactions: 是否创建交互特征
        
        Returns:
            包含新特征的数据框
        """
        if self.processed_data is None:
            raise ValueError("请先清洗数据")
        
        self.logger.info("开始特征工程")
        
        # 首先计算expansion相关的目标变量
        self._calculate_expansion_variables()
        
        feature_data = self.processed_data.copy()
        
        # 获取数值列
        numeric_columns = feature_data.select_dtypes(include=[np.number]).columns.tolist()
        
        # 排除目标变量
        if target_columns:
            feature_columns = [col for col in numeric_columns if col not in target_columns]
        else:
            feature_columns = numeric_columns
        
        # 创建比率特征
        if create_ratios and len(feature_columns) >= 2:
            self.logger.info("创建比率特征")
            ratio_features = []
            
            for i, col1 in enumerate(feature_columns[:5]):  # 限制数量避免特征爆炸
                for col2 in feature_columns[i+1:6]:
                    if col1 != col2:
                        ratio_name = f"{col1}_to_{col2}_ratio"
                        feature_data[ratio_name] = feature_data[col1] / (feature_data[col2] + 1e-8)
                        ratio_features.append(ratio_name)
            
            self.logger.info(f"创建了 {len(ratio_features)} 个比率特征")
        
        # 创建滞后特征（如果有时间序列数据）
        if create_lags and 'year' in feature_data.columns:
            self.logger.info("创建滞后特征")
            lag_features = []
            
            # 按城市ID分组创建滞后特征
            if 'city_id' in feature_data.columns or 'City_ID' in feature_data.columns:
                city_col = 'city_id' if 'city_id' in feature_data.columns else 'City_ID'
                
                for col in feature_columns[:10]:  # 限制特征数量
                    for lag in lag_periods:
                        lag_name = f"{col}_lag_{lag}"
                        feature_data[lag_name] = feature_data.groupby(city_col)[col].shift(lag)
                        lag_features.append(lag_name)
                
                self.logger.info(f"创建了 {len(lag_features)} 个滞后特征")
        
        # 创建交互特征
        if create_interactions and len(feature_columns) >= 2:
            self.logger.info("创建交互特征")
            interaction_features = []
            
            # 选择重要特征进行交互
            important_features = feature_columns[:5]  # 取前5个特征
            
            for i, col1 in enumerate(important_features):
                for col2 in important_features[i+1:]:
                    interaction_name = f"{col1}_x_{col2}"
                    feature_data[interaction_name] = feature_data[col1] * feature_data[col2]
                    interaction_features.append(interaction_name)
            
            self.logger.info(f"创建了 {len(interaction_features)} 个交互特征")
        
        # 创建统计特征（如果有分组变量）
        if 'city_id' in feature_data.columns or 'City_ID' in feature_data.columns:
            self.logger.info("创建统计特征")
            city_col = 'city_id' if 'city_id' in feature_data.columns else 'City_ID'
            
            for col in feature_columns[:5]:  # 限制特征数量
                # 城市级别的统计特征
                city_stats = feature_data.groupby(city_col)[col].agg(['mean', 'std', 'min', 'max'])
                city_stats.columns = [f"{col}_city_{stat}" for stat in city_stats.columns]
                
                # 合并回原数据
                feature_data = feature_data.merge(
                    city_stats, left_on=city_col, right_index=True, how='left'
                )
        
        self.processed_data = feature_data
        self.logger.info(f"特征工程完成，最终特征数: {feature_data.shape[1]}")
        
        return feature_data
    
    def _calculate_expansion_variables(self):
        """计算expansion相关的目标变量"""
        self.logger.info("计算expansion相关目标变量")
        
        # 识别不透水面像素数列（格式：Imperv_Pixels_年份）
        imperv_columns = [col for col in self.processed_data.columns 
                         if col.startswith('Imperv_Pixels_') and col.split('_')[-1].isdigit()]
        
        if not imperv_columns:
            self.logger.warning("未找到Imperv_Pixels_年份格式的列，跳过expansion计算")
            return
        
        # 提取年份并排序
        all_years = sorted([int(col.split('_')[-1]) for col in imperv_columns])
        self.logger.info(f"发现不透水面数据年份: {all_years[0]}-{all_years[-1]}")
        
        # 根据配置过滤年份范围
        start_year = self.config.start_year if self.config.start_year is not None else all_years[0]
        end_year = self.config.end_year if self.config.end_year is not None else all_years[-1]
        
        # 过滤年份，确保在可用数据范围内
        start_year = max(start_year, all_years[0])
        end_year = min(end_year, all_years[-1])
        
        years = [year for year in all_years if start_year <= year <= end_year]
        
        if not years:
            self.logger.error(f"指定的时间范围 {start_year}-{end_year} 没有可用数据")
            return
        
        self.logger.info(f"使用时间范围: {years[0]}-{years[-1]} (配置: start_year={self.config.start_year}, end_year={self.config.end_year})")
        
        # 检查是否需要前一年的数据用于计算expansion
        if years[0] > all_years[0]:
            # 如果起始年份不是数据的第一年，需要前一年的数据来计算expansion
            prev_year = years[0] - 1
            if prev_year in all_years:
                self.logger.info(f"包含前一年 {prev_year} 的数据用于计算 {years[0]} 年的expansion")
            else:
                self.logger.warning(f"缺少前一年 {prev_year} 的数据，{years[0]} 年的expansion将设为0")
        
        # 确定城市ID列
        city_id_col = None
        for col in ['old_fid', 'fid_1', 'ORIG_FID', 'city_id', 'City_ID']:
            if col in self.processed_data.columns:
                city_id_col = col
                break
        
        if city_id_col is None:
            self.logger.error("未找到城市ID列，无法计算expansion")
            return
        
        self.logger.info(f"使用城市ID列: {city_id_col}")
        
        # 为每个城市计算expansion
        expansion_data = []
        
        for _, row in self.processed_data.iterrows():
            city_id = row[city_id_col]
            
            for year in years:
                # 创建面板数据记录
                record = {
                    'city_id': city_id,
                    'year': year,
                    'time_id': year - years[0]  # 时间索引从0开始
                }
                
                # 添加固定特征（非时变）
                # 定义时变特征的模式和需要排除的模式
                time_varying_patterns = [
                    'Imperv_Pixels_', 'NTL_', 'landscan_sum_', 'landscan_mean_'
                ]
                
                # 定义需要排除的特征模式（避免数据泄露）
                exclude_patterns = [
                    'Imperv_Ratio_'  # 排除所有不透水面比例数据
                ]
                
                for col in self.processed_data.columns:
                    # 跳过已处理的列
                    if col in ['city_id', 'year', 'time_id']:
                        continue
                    
                    # 检查是否为需要排除的特征
                    should_exclude = any(col.startswith(pattern) for pattern in exclude_patterns)
                    if should_exclude:
                        continue
                    
                    # 检查是否为时变特征
                    is_time_varying = any(col.startswith(pattern) for pattern in time_varying_patterns)
                    
                    # 如果不是时变特征，则添加为固定特征
                    if not is_time_varying:
                        record[col] = row[col]
                
                # 计算expansion（年度扩张量）
                current_imperv_col = f'Imperv_Pixels_{year}'
                prev_imperv_col = f'Imperv_Pixels_{year-1}'
                
                # 检查是否有前一年的数据来计算expansion
                if year == years[0] and year == all_years[0]:
                    # 数据的第一年，expansion设为0
                    record['expansion'] = 0
                    # cumulative_expansion从0开始累积
                    record['cumulative_expansion'] = 0
                elif prev_imperv_col in row.index and current_imperv_col in row.index:
                    # 有前一年数据，计算expansion
                    current_imperv = row[current_imperv_col] if not pd.isna(row[current_imperv_col]) else 0
                    prev_imperv = row[prev_imperv_col] if not pd.isna(row[prev_imperv_col]) else 0
                    record['expansion'] = max(0, current_imperv - prev_imperv)  # 确保非负
                    # cumulative_expansion是从基准年开始的累积扩张量，不是当年的绝对像素数
                    # 这里暂时设为0，稍后在所有记录创建完成后统一计算
                    record['cumulative_expansion'] = 0
                else:
                    # 没有前一年数据或当前年数据缺失
                    if year == years[0]:
                        # 如果是时间范围的第一年但缺少前一年数据，expansion设为0
                        record['expansion'] = 0
                        self.logger.debug(f"城市 {city_id} 年份 {year}: 缺少前一年数据，expansion设为0")
                    else:
                        record['expansion'] = 0
                    record['cumulative_expansion'] = 0
                
                # 添加特征：使用前一年的时变特征来预测当年的扩张量
                feature_year = year - 1  # 使用前一年的特征
                
                # NTL数据
                ntl_col = f'NTL_{feature_year}'
                if ntl_col in row.index:
                    record['NTL'] = row[ntl_col]
                else:
                    # 如果前一年特征不存在，尝试使用当年特征（向前填充）
                    current_ntl_col = f'NTL_{year}'
                    if current_ntl_col in row.index:
                        record['NTL'] = row[current_ntl_col]
                        self.logger.debug(f"城市 {city_id} 年份 {year}: NTL使用当年数据（前一年缺失）")
                    else:
                        record['NTL'] = np.nan
                
                # Landscan数据
                landscan_col = f'landscan_sum_{feature_year}'
                if landscan_col in row.index:
                    record['landscan_sum'] = row[landscan_col]
                else:
                    # 如果前一年特征不存在，尝试使用当年特征（向前填充）
                    current_landscan_col = f'landscan_sum_{year}'
                    if current_landscan_col in row.index:
                        record['landscan_sum'] = row[current_landscan_col]
                        self.logger.debug(f"城市 {city_id} 年份 {year}: landscan_sum使用当年数据（前一年缺失）")
                    else:
                        record['landscan_sum'] = np.nan
                
                # 添加滞后变量（相对于特征年份的滞后）
                lag_year = feature_year - 1  # 前一年的前一年
                if lag_year >= all_years[0]:  # 确保滞后年份在数据范围内
                    # NTL滞后1期
                    ntl_lag_col = f'NTL_{lag_year}'
                    if ntl_lag_col in row.index:
                        record['NTL_lag1'] = row[ntl_lag_col]
                    
                    # Landscan滞后1期
                    landscan_lag_col = f'landscan_sum_{lag_year}'
                    if landscan_lag_col in row.index:
                        record['landscan_sum_lag1'] = row[landscan_lag_col]
                
                # 添加年度趋势
                record['year_trend'] = year - years[0]
                record['year_trend_sq'] = (year - years[0]) ** 2
                
                expansion_data.append(record)
        
        # 转换为DataFrame
        panel_df = pd.DataFrame(expansion_data)
        
        # 正确计算cumulative_expansion：按城市分组，计算截止到前一年的累积扩张量（不包含当年）
        if 'expansion' in panel_df.columns:
            self.logger.info("计算真正的累积扩张量（cumulative_expansion）- 截止到前一年")
            panel_df = panel_df.sort_values(['city_id', 'year'])
            # 计算截止到前一年的累积扩张量，避免数据泄露
            panel_df['cumulative_expansion'] = panel_df.groupby('city_id')['expansion'].cumsum().shift(1, fill_value=0)
            
            # 对数变换
            panel_df['log_expansion'] = np.log(panel_df['expansion'] + 1)
            
            # 按年份标准化
            panel_df['expansion_normalized'] = panel_df.groupby('year')['expansion'].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )
            
            # 95%截断版本
            expansion_95 = panel_df['expansion'].quantile(0.95)
            panel_df['expansion_95'] = np.minimum(panel_df['expansion'], expansion_95)
            
            self.logger.info(f"计算了expansion变量的多个版本")
            self.logger.info(f"  - expansion: 原始年度扩张量")
            self.logger.info(f"  - log_expansion: 对数变换版本")
            self.logger.info(f"  - expansion_normalized: 按年份标准化版本")
            self.logger.info(f"  - expansion_95: 95%截断版本")
            self.logger.info(f"  - cumulative_expansion: 真正的累积扩张量（从基准年开始累积）")
            
            # 验证cumulative_expansion的计算结果
            sample_city = panel_df['city_id'].iloc[0]
            sample_data = panel_df[panel_df['city_id'] == sample_city].head(5)
            self.logger.info(f"样本城市 {sample_city} 的expansion和cumulative_expansion:")
            for _, row in sample_data.iterrows():
                self.logger.info(f"  年份 {row['year']}: expansion={row['expansion']:.2f}, cumulative_expansion={row['cumulative_expansion']:.2f}")
        
        # 更新processed_data为面板数据格式
        self.processed_data = panel_df
        self.logger.info(f"转换为面板数据格式，形状: {panel_df.shape}")
        self.logger.info(f"时间跨度: {panel_df['year'].min()}-{panel_df['year'].max()}")
        self.logger.info(f"城市数量: {panel_df['city_id'].nunique()}")
    
    def categorize_features_by_type(self, feature_names: List[str] = None) -> Dict[str, List[str]]:
        """按类型对特征进行分类
        
        Args:
            feature_names: 特征名称列表，默认使用所有列名
        
        Returns:
            分类后的特征字典
        """
        if self.processed_data is None:
            raise ValueError("请先处理数据")
        
        if feature_names is None:
            feature_names = self.processed_data.columns.tolist()
        
        self.feature_categories = categorize_features(
            feature_names, 
            self.config.feature_categories
        )
        
        self.logger.info("特征分类完成:")
        for category, features in self.feature_categories.items():
            self.logger.info(f"  {category}: {len(features)} 个特征")
        
        return self.feature_categories
    
    def prepare_model_data(self, 
                          target_column: str,
                          exclude_columns: List[str] = None,
                          standardize: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """准备建模数据
        
        Args:
            target_column: 目标变量列名
            exclude_columns: 要排除的列名列表
            standardize: 是否标准化特征
        
        Returns:
            特征矩阵和目标变量
        """
        if self.processed_data is None:
            raise ValueError("请先处理数据")
        
        self.logger.info(f"准备建模数据，目标变量: {target_column}")
        
        # 准备特征和目标变量
        y = self.processed_data[target_column].copy()
        
        # 排除不需要的列
        exclude_cols = [target_column]
        if exclude_columns:
            exclude_cols.extend(exclude_columns)
        
        # 选择数值特征
        numeric_columns = self.processed_data.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_columns if col not in exclude_cols]
        
        X = self.processed_data[feature_columns].copy()
        
        # 处理无穷大值和NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        # 标准化特征
        if standardize:
            scaler_name = f"scaler_{target_column}"
            self.scalers[scaler_name] = StandardScaler()
            X_scaled = pd.DataFrame(
                self.scalers[scaler_name].fit_transform(X),
                columns=X.columns,
                index=X.index
            )
            X = X_scaled
        
        self.logger.info(f"建模数据准备完成，特征数: {X.shape[1]}, 样本数: {X.shape[0]}")
        
        return X, y
    
    def get_feature_summary(self) -> pd.DataFrame:
        """获取特征摘要信息
        
        Returns:
            特征摘要数据框
        """
        if self.processed_data is None:
            raise ValueError("请先处理数据")
        
        summary_list = []
        
        for column in self.processed_data.columns:
            col_data = self.processed_data[column]
            
            summary = {
                'feature': column,
                'dtype': str(col_data.dtype),
                'non_null_count': col_data.count(),
                'null_count': col_data.isnull().sum(),
                'null_percentage': col_data.isnull().sum() / len(col_data) * 100
            }
            
            # 数值列的统计信息
            if pd.api.types.is_numeric_dtype(col_data):
                stats = calculate_statistics(col_data)
                summary.update(stats)
            
            # 分类信息
            for category, features in self.feature_categories.items():
                if column in features:
                    summary['category'] = category
                    break
            else:
                summary['category'] = '未分类'
            
            summary_list.append(summary)
        
        return pd.DataFrame(summary_list)
    
    def save_processed_data(self, filepath: Path = None):
        """保存处理后的数据
        
        Args:
            filepath: 保存路径，默认使用配置路径
        """
        if self.processed_data is None:
            raise ValueError("没有处理后的数据可保存")
        
        if filepath is None:
            filepath = self.config.output_dir / "processed_data.csv"
        
        self.processed_data.to_csv(filepath, index=False, encoding='utf-8-sig')
        self.logger.info(f"处理后的数据已保存到: {filepath}")
    
    def process_data(self, raw_data: pd.DataFrame) -> pd.DataFrame:
        """完整的数据处理流程
        
        Args:
            raw_data: 原始数据框
        
        Returns:
            处理后的数据框
        """
        self.logger.info("开始完整数据处理流程")
        
        # 设置原始数据
        self.raw_data = raw_data
        
        # 1. 数据质量验证
        self.logger.info("步骤1: 数据质量验证")
        self.validate_data()
        
        # 2. 数据清洗
        self.logger.info("步骤2: 数据清洗")
        cleaned_data = self.clean_data(
            remove_duplicates=True,
            handle_missing=self.config.missing_value_strategy,
            handle_outliers=False  # 暂时不处理异常值，避免过度处理
        )
        
        # 3. 特征工程
        self.logger.info("步骤3: 特征工程")
        processed_data = self.create_features(
            create_ratios=True,
            create_lags=False,  # 暂时不创建滞后特征
            create_interactions=False  # 暂时不创建交互特征
        )
        
        # 4. 特征分类
        self.logger.info("步骤4: 特征分类")
        self.categorize_features_by_type()
        
        self.logger.info(f"数据处理完成，最终数据形状: {processed_data.shape}")
        
        return processed_data
    
    def get_data_info(self) -> Dict:
        """获取数据信息摘要
        
        Returns:
            数据信息字典
        """
        info = {
            'raw_data_shape': self.raw_data.shape if self.raw_data is not None else None,
            'processed_data_shape': self.processed_data.shape if self.processed_data is not None else None,
            'feature_categories': {k: len(v) for k, v in self.feature_categories.items()},
            'data_quality_report': self.data_quality_report
        }
        
        return info