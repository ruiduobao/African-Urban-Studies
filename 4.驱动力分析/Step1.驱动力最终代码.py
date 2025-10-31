#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
目的：基于时间序列面板数据的城市扩张驱动力分析
功能：
1. 构建城市-年份面板数据结构
2. 分析时变驱动因子对年度城市扩张的影响
3. 使用滞后变量和固定效应模型
4. 避免传统方法的时间序列逻辑问题
5. 提供动态驱动机制分析
6. 去掉首都

作者：锐多宝 (ruiduobao)
日期：2025年7月
"""

import os
import sys
import warnings
import time
import logging
import multiprocessing as mp
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from scipy import stats
from scipy.stats import pearsonr

# 面板数据分析工具
try:
    import linearmodels as lm
    from linearmodels.panel import PanelOLS, RandomEffects, FirstDifferenceOLS
    panel_models_available = True
except ImportError:
    panel_models_available = False
    print("⚠️ 警告：linearmodels未安装，将使用替代方法进行面板数据分析")

warnings.filterwarnings('ignore')

def setup_logging(output_dir):
    """设置日志系统"""
    log_file = os.path.join(output_dir, f"timeseries_panel_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)

def set_plot_style():
    """设置中文绘图样式"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.figsize'] = (14, 10)
    plt.rcParams['figure.dpi'] = 300
    sns.set_style("whitegrid")
    sns.set_palette("husl")

class TimeSeriesPanelDriverAnalysis:
    """时间序列面板数据驱动力分析类"""
    
    def __init__(self, base_data_path, time_series_path, output_dir):
        """
        初始化面板数据分析
        
        Args:
            base_data_path: 基础数据路径（包含固定驱动因子）
            time_series_path: 时间序列数据路径
            output_dir: 输出目录
        """
        self.base_data_path = base_data_path
        self.time_series_path = time_series_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志和绘图
        self.logger = setup_logging(output_dir)
        set_plot_style()
        
        # 数据容器
        self.base_data = None
        self.time_series_data = None
        self.panel_data = None
        
        # 时间范围设置（基于不透水面数据可用性）
        self.start_year = 1985  # 不透水面数据起始年
        self.end_year = 2021    # 不透水面数据结束年
        self.years = list(range(self.start_year, self.end_year + 1))
        
        # 分析结果容器
        self.models = {}
        self.results = {}
        self.shap_values = {}
        
        # 特征分类和编码器（借鉴step4.3和step4.7）
        self.feature_categories = {}
        self.country_encoder = None
        self.feature_importance_df = {}
        
        self.logger.info("=" * 80)
        self.logger.info("时间序列面板数据驱动力分析系统初始化完成")
        self.logger.info(f"分析时间窗口: {self.start_year}-{self.end_year}年 ({len(self.years)} 年)")
        self.logger.info(f"输出目录: {self.output_dir}")
        self.logger.info("=" * 80)

    def load_data(self):
        """加载驱动要素数据和不透水面增长数据"""
        self.logger.info("开始加载数据...")
        
        try:
            # 加载驱动要素数据（包含固定和时变驱动因子）
            self.base_data = pd.read_csv(self.base_data_path, encoding='utf-8')
            self.logger.info(f"✓ 驱动要素数据: {len(self.base_data)} 条记录，{len(self.base_data.columns)} 个字段")
            
            # 加载不透水面增长数据
            self.time_series_data = pd.read_csv(self.time_series_path, encoding='utf-8')
            self.logger.info(f"✓ 不透水面增长数据: {len(self.time_series_data)} 条记录，{len(self.time_series_data.columns)} 个字段")
            
            # 检查必要字段
            # 驱动要素数据使用old_fid字段
            if 'old_fid' not in self.base_data.columns:
                raise ValueError("驱动要素数据缺少必要字段: old_fid")
            
            # 不透水面数据使用City_ID字段
            if 'City_ID' not in self.time_series_data.columns:
                raise ValueError("不透水面增长数据缺少必要字段: City_ID")
            
            # 统一ID字段名称，将City_ID重命名为old_fid以便匹配
            self.time_series_data = self.time_series_data.rename(columns={'City_ID': 'old_fid'})
            
            # 数据匹配检查
            base_cities = set(self.base_data['old_fid'])
            time_cities = set(self.time_series_data['old_fid'])
            common_cities = base_cities & time_cities
            
            self.logger.info(f"✓ 数据匹配检查:")
            self.logger.info(f"  驱动要素数据城市: {len(base_cities)} 个")
            self.logger.info(f"  不透水面数据城市: {len(time_cities)} 个")
            self.logger.info(f"  共同城市: {len(common_cities)} 个")
            
            # 保留所有城市数据
            self.logger.info("保留所有城市数据进行分析...")
            
            if len(common_cities) < 100:
                self.logger.warning(f"⚠️ 共同城市数量较少，可能影响分析结果")
            
        except Exception as e:
            self.logger.error(f"数据加载失败: {e}")
            raise

    def define_variables(self):
        """定义变量类型"""
        self.logger.info("定义变量类型...")
        
        # 固定驱动因子（时间不变）- 借鉴step4.3和step4.7的特征分类体系
        self.fixed_factors = {
            '地形因子': ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA'],
            '区位因子': ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
            '气候因子': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
            '制度环境因子': ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER']  # 新增宗主国因子，移除is_capital
        }
        
        # 时变因子模式（借鉴step4.3和step4.7的分类）
        # 去掉人口密度变量landscan_mean_pixel，保留人口总量landscan_sum
        self.time_varying_patterns = {
            '人口因子': ['landscan_sum_{}'],
            '夜光因子': ['NTL_{}']
        }
        
        # 检查可用的时变因子
        available_time_varying = {}
        for category, patterns in self.time_varying_patterns.items():
            available_vars = []
            for pattern in patterns:
                for year in self.years:
                    var_name = pattern.format(year)
                    if var_name in self.base_data.columns:
                        available_vars.append(var_name)
            available_time_varying[category] = available_vars
        
        self.time_varying_factors = available_time_varying
        
        # 检查可用的固定因子
        available_fixed = {}
        for category, vars_list in self.fixed_factors.items():
            available_vars = [var for var in vars_list if var in self.base_data.columns]
            available_fixed[category] = available_vars
        
        self.fixed_factors = available_fixed
        
        # 汇总所有变量
        self.all_fixed_vars = []
        for vars_list in self.fixed_factors.values():
            self.all_fixed_vars.extend(vars_list)
        
        self.all_time_varying_vars = []
        for vars_list in self.time_varying_factors.values():
            self.all_time_varying_vars.extend(vars_list)
        
        # 日志输出
        self.logger.info("✓ 变量定义完成:")
        self.logger.info(f"  固定因子: {len(self.all_fixed_vars)} 个")
        for category, vars_list in self.fixed_factors.items():
            self.logger.info(f"    {category}: {len(vars_list)} 个")
        
        self.logger.info(f"  时变因子: {len(self.all_time_varying_vars)} 个")
        for category, vars_list in self.time_varying_factors.items():
            self.logger.info(f"    {category}: {len(vars_list)} 个")

    def construct_panel_data(self):
        """构建面板数据结构"""
        self.logger.info("构建面板数据结构...")
        
        # 合并基础数据和时间序列数据
        merged_data = pd.merge(self.base_data, self.time_series_data, on='old_fid', how='inner')
        self.logger.info(f"✓ 合并后数据: {len(merged_data)} 个城市")
        
        # 构建面板数据
        panel_records = []
        
        for idx, row in merged_data.iterrows():
            city_id = row['old_fid']
            
            # 为每个年份创建一条记录（从1986年开始，因为1985年无法计算扩张量）
            for year in self.years:
                record = {
                    'city_id': city_id,
                    'year': year,
                    'time_id': year - self.start_year,  # 时间索引（从0开始）
                }
                
                # 添加目标变量（当年扩张量 = 当年不透水面 - 前一年不透水面）
                # 1985年不计算扩张量，因为没有前一年数据
                if year == 1985:
                    record['expansion'] = 0  # 1985年扩张量设为0
                else:
                    current_imperv_field = f'Imperv_Pixels_{year}'
                    prev_imperv_field = f'Imperv_Pixels_{year-1}'
                    
                    if current_imperv_field in row.index and prev_imperv_field in row.index:
                        current_imperv = row[current_imperv_field] if not pd.isna(row[current_imperv_field]) else 0
                        prev_imperv = row[prev_imperv_field] if not pd.isna(row[prev_imperv_field]) else 0
                        record['expansion'] = max(0, current_imperv - prev_imperv)  # 确保非负
                    elif current_imperv_field in row.index:
                        # 如果没有前一年数据，扩张量设为0
                        record['expansion'] = 0
                    else:
                        record['expansion'] = 0
                
                # 添加固定因子
                for var in self.all_fixed_vars:
                    if var in row.index:
                        record[var] = row[var]
                
                # 添加当年时变因子
                for category, vars_list in self.time_varying_factors.items():
                    for var_template in ['landscan_sum_{}', 'NTL_{}']:  # 去掉landscan_mean_pixel
                        var_name = var_template.format(year)
                        if var_name in row.index:
                            record[var_name.replace(f'_{year}', '')] = row[var_name]
                
                # 添加滞后变量（前一年的时变因子）
                if year > self.start_year:
                    lag_year = year - 1
                    for var_template in ['landscan_sum_{}', 'NTL_{}']:  # 去掉landscan_mean_pixel
                        var_name = var_template.format(lag_year)
                        if var_name in row.index:
                            record[var_name.replace(f'_{lag_year}', '') + '_lag1'] = row[var_name]
                
                # 添加累积扩张量（截至上一年的总不透水面）
                if year > self.start_year:
                    prev_year_field = f'Imperv_Pixels_{year-1}'
                    if prev_year_field in row.index:
                        record['cumulative_expansion'] = row[prev_year_field] if not pd.isna(row[prev_year_field]) else 0
                    else:
                        record['cumulative_expansion'] = 0
                else:
                    record['cumulative_expansion'] = 0
                
                panel_records.append(record)
        
        # 转换为DataFrame
        self.panel_data = pd.DataFrame(panel_records)
        
        # 处理缺失值
        numeric_columns = self.panel_data.select_dtypes(include=[np.number]).columns
        self.panel_data[numeric_columns] = self.panel_data[numeric_columns].fillna(0)
        
        # 处理分类变量
        categorical_columns = ['COUNTRY_ISO']
        for col in categorical_columns:
            if col in self.panel_data.columns:
                self.panel_data[col] = self.panel_data[col].fillna('UNKNOWN')
        
        # 设置多重索引
        self.panel_data = self.panel_data.set_index(['city_id', 'year'])
        
        self.logger.info("✓ 面板数据构建完成:")
        self.logger.info(f"  观测数量: {len(self.panel_data):,} 个（城市×年份）")
        self.logger.info(f"  城市数量: {len(self.panel_data.index.get_level_values(0).unique())} 个")
        self.logger.info(f"  时间跨度: {len(self.years)} 年")
        self.logger.info(f"  变量数量: {len(self.panel_data.columns)} 个")
        
        # 显示目标变量统计
        expansion_stats = self.panel_data['expansion'].describe()
        self.logger.info(f"  目标变量统计:")
        self.logger.info(f"    均值: {expansion_stats['mean']:.4f}")
        self.logger.info(f"    标准差: {expansion_stats['std']:.4f}")
        self.logger.info(f"    非零观测: {(self.panel_data['expansion'] > 0).sum():,} 个")

    def prepare_analysis_data(self):
        """准备分析数据"""
        self.logger.info("准备分析数据...")
        
        # 重置索引以便处理
        analysis_data = self.panel_data.reset_index()
        
        # 异常值检测和处理
        self.logger.info("开始异常值检测和处理...")
        
        # 1. 年度扩张量统计
        yearly_stats = analysis_data.groupby('year')['expansion'].agg(['sum', 'mean', 'median', 'std', 'count'])
        self.logger.info("年度扩张量统计:")
        for year, stats in yearly_stats.iterrows():
            self.logger.info(f"  {year}年: 总量={stats['sum']:,.0f}, 均值={stats['mean']:.1f}, 中位数={stats['median']:.1f}")
        
        # 2. 识别异常年份
        yearly_total = yearly_stats['sum']
        q75 = yearly_total.quantile(0.75)
        q25 = yearly_total.quantile(0.25)
        iqr = q75 - q25
        outlier_threshold = q75 + 1.5 * iqr
        
        outlier_years = yearly_total[yearly_total > outlier_threshold].index.tolist()
        self.logger.info(f"检测到异常年份: {outlier_years}")
        self.logger.info(f"异常阈值: {outlier_threshold:,.0f}")
        
        # 3. 处理异常值 - 分位数截断
        self.logger.info("应用分位数截断处理...")
        
        # 计算全局95%分位数
        global_95_percentile = analysis_data['expansion'].quantile(0.95)
        global_99_percentile = analysis_data['expansion'].quantile(0.99)
        
        self.logger.info(f"全局95%分位数: {global_95_percentile:.1f}")
        self.logger.info(f"全局99%分位数: {global_99_percentile:.1f}")
        
        # 保存原始数据用于对比
        analysis_data['expansion_original'] = analysis_data['expansion'].copy()
        
        # 截断处理
        analysis_data['expansion_clipped_95'] = analysis_data['expansion'].clip(upper=global_95_percentile)
        analysis_data['expansion_clipped_99'] = analysis_data['expansion'].clip(upper=global_99_percentile)
        
        # 选择截断版本作为主要目标变量
        analysis_data['expansion'] = analysis_data['expansion_clipped_95']
        
        # 统计截断效果
        clipped_count = (analysis_data['expansion_original'] > global_95_percentile).sum()
        self.logger.info(f"截断的观测数量: {clipped_count:,} ({clipped_count/len(analysis_data)*100:.1f}%)")
        
        # 4. 对数变换
        analysis_data['log_expansion'] = np.log1p(analysis_data['expansion'])  # log(1+x)
        analysis_data['log_expansion_original'] = np.log1p(analysis_data['expansion_original'])
        
        # 5. 标准化处理（按年份）
        self.logger.info("按年份标准化处理...")
        analysis_data['expansion_normalized'] = analysis_data.groupby('year')['expansion'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        
        # 6. 创建二元变量
        analysis_data['expansion_binary'] = (analysis_data['expansion'] > 0).astype(int)
        
        # 7. 时间趋势变量
        analysis_data['year_trend'] = analysis_data['year'] - self.start_year
        analysis_data['year_trend_sq'] = analysis_data['year_trend'] ** 2
        
        # 8. 年度扩张强度分类
        analysis_data['expansion_intensity'] = pd.cut(
            analysis_data['expansion'], 
            bins=[0, 10, 100, 1000, np.inf], 
            labels=['低', '中', '高', '极高']
        )
        
        # 准备特征变量（借鉴step4.3和step4.7的特征分类管理）
        feature_columns = []
        
        # 初始化特征分类字典
        self.feature_categories = {}
        
        # 需要进行LabelEncoder编码的分类变量
        categorical_vars = ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER']
        
        # 固定因子（排除分类变量）
        for category, vars_list in self.fixed_factors.items():
            for var in vars_list:
                if var in analysis_data.columns and var not in categorical_vars:
                    feature_columns.append(var)
                    self.feature_categories[var] = category
        
        # 当年时变因子（添加特征分类）
        # 去掉人口密度变量landscan_mean_pixel，保留人口总量landscan_sum
        current_year_vars = {
            'landscan_sum': '人口因子', 
            'NTL': '夜光因子'
        }
        for var, category in current_year_vars.items():
            if var in analysis_data.columns:
                feature_columns.append(var)
                self.feature_categories[var] = category
        
        # 滞后因子（添加特征分类）
        # 去掉人口密度变量landscan_mean_pixel_lag1，保留人口总量landscan_sum_lag1
        lag_vars = {
            'landscan_sum_lag1': '人口因子',
            'NTL_lag1': '夜光因子'
        }
        for var, category in lag_vars.items():
            if var in analysis_data.columns:
                feature_columns.append(var)
                self.feature_categories[var] = category
        
        # 累积扩张和时间趋势（添加特征分类）
        if 'cumulative_expansion' in analysis_data.columns:
            feature_columns.append('cumulative_expansion')
            self.feature_categories['cumulative_expansion'] = '时间效应'
        
        # 时间趋势
        time_trend_vars = ['year_trend', 'year_trend_sq']
        for var in time_trend_vars:
            feature_columns.append(var)
            self.feature_categories[var] = '时间效应'
        
        # 处理分类变量 - 使用LabelEncoder（借鉴step4.3和step4.7）
        if 'COUNTRY_ISO' in analysis_data.columns:
            self.logger.info(f"🌍 处理国别特征：发现 {analysis_data['COUNTRY_ISO'].nunique()} 个国家")
            
            # 显示国家分布
            country_counts = analysis_data['COUNTRY_ISO'].value_counts()
            self.logger.info(f"   Top 5 国家：{dict(country_counts.head().items())}")
            
            # 使用LabelEncoder进行编码
            self.country_encoder = LabelEncoder()
            analysis_data['COUNTRY_ISO_encoded'] = self.country_encoder.fit_transform(analysis_data['COUNTRY_ISO'])
            
            # 添加到特征列表
            feature_columns.append('COUNTRY_ISO_encoded')
            self.feature_categories['COUNTRY_ISO_encoded'] = '制度环境因子'
            
            self.logger.info("✅ 国别编码完成：COUNTRY_ISO → COUNTRY_ISO_encoded")
        
        # 处理宗主国变量（如果存在）
        if 'FORMER_COLONIAL_POWER' in analysis_data.columns:
            self.logger.info(f"🏛️ 处理宗主国特征：发现 {analysis_data['FORMER_COLONIAL_POWER'].nunique()} 个宗主国")
            
            # 显示宗主国分布
            colonial_counts = analysis_data['FORMER_COLONIAL_POWER'].value_counts()
            self.logger.info(f"   Top 5 宗主国：{dict(colonial_counts.head().items())}")
            
            # 使用LabelEncoder进行编码
            colonial_encoder = LabelEncoder()
            analysis_data['FORMER_COLONIAL_POWER_encoded'] = colonial_encoder.fit_transform(analysis_data['FORMER_COLONIAL_POWER'])
            
            # 添加到特征列表
            feature_columns.append('FORMER_COLONIAL_POWER_encoded')
            self.feature_categories['FORMER_COLONIAL_POWER_encoded'] = '制度环境因子'
            
            self.logger.info("✅ 宗主国编码完成：FORMER_COLONIAL_POWER → FORMER_COLONIAL_POWER_encoded")
        
        # is_capital变量已从分析中移除
        
        # 移除缺失值过多的观测
        analysis_data = analysis_data.dropna(subset=['expansion'])
        
        # 过滤扩张量为0的观测（只保留有增量的数据用于模型训练）
        self.logger.info("过滤扩张量为0的观测...")
        before_filter = len(analysis_data)
        analysis_data = analysis_data[analysis_data['expansion'] > 0]
        after_filter = len(analysis_data)
        filtered_count = before_filter - after_filter
        
        self.logger.info(f"✓ 过滤完成:")
        self.logger.info(f"  过滤前观测: {before_filter:,} 个")
        self.logger.info(f"  过滤后观测: {after_filter:,} 个")
        self.logger.info(f"  移除观测: {filtered_count:,} 个 ({filtered_count/before_filter*100:.1f}%)")
        
        # 显示过滤后的年度统计
        yearly_stats_filtered = analysis_data.groupby('year')['expansion'].agg(['sum', 'mean', 'count'])
        self.logger.info("过滤后年度扩张量统计:")
        for year, stats in yearly_stats_filtered.iterrows():
            self.logger.info(f"  {year}年: 总量={stats['sum']:,.0f}, 均值={stats['mean']:.1f}, 观测数={stats['count']:,}")
        
        # 确保所有特征列都是数值类型
        for col in feature_columns:
            if col in analysis_data.columns:
                if analysis_data[col].dtype == 'object':
                    self.logger.warning(f"⚠️ 发现非数值特征 {col}，尝试转换为数值类型")
                    analysis_data[col] = pd.to_numeric(analysis_data[col], errors='coerce').fillna(0)
        
        # 检查特征列的数据类型
        self.logger.info("检查特征数据类型...")
        for col in feature_columns:
            if col in analysis_data.columns:
                dtype = analysis_data[col].dtype
                if dtype == 'object':
                    self.logger.error(f"❌ 特征 {col} 仍为object类型")
                    # 移除有问题的列
                    feature_columns.remove(col)
                    self.logger.warning(f"⚠️ 移除有问题的特征列: {col}")
        
        # 存储分析数据
        self.analysis_data = analysis_data
        self.feature_columns = feature_columns
        
        # 输出处理后的统计信息
        self.logger.info("✓ 异常值处理完成:")
        self.logger.info(f"  原始扩张量 - 均值: {analysis_data['expansion_original'].mean():.1f}, 最大值: {analysis_data['expansion_original'].max():.1f}")
        self.logger.info(f"  处理后扩张量 - 均值: {analysis_data['expansion'].mean():.1f}, 最大值: {analysis_data['expansion'].max():.1f}")
        self.logger.info(f"  对数扩张量 - 均值: {analysis_data['log_expansion'].mean():.3f}, 标准差: {analysis_data['log_expansion'].std():.3f}")
        
        self.logger.info("✓ 分析数据准备完成:")
        self.logger.info(f"  有效观测: {len(analysis_data):,} 个")
        self.logger.info(f"  特征变量: {len(feature_columns)} 个")
        
        # 显示前几个特征列用于调试
        self.logger.info(f"  前10个特征: {feature_columns[:10]}")
        
        # 检查是否有缺失的特征列
        missing_features = [col for col in feature_columns if col not in analysis_data.columns]
        if missing_features:
            self.logger.warning(f"⚠️ 缺失的特征列: {missing_features}")
            # 移除缺失的特征
            self.feature_columns = [col for col in feature_columns if col in analysis_data.columns]

    def run_xgboost_analysis(self):
        """运行XGBoost时间序列分析"""
        self.logger.info("开始XGBoost时间序列分析...")
        
        # 准备训练数据
        self.logger.info("准备训练数据...")
        X = self.analysis_data[self.feature_columns].fillna(0)
        
        # 定义多个目标变量和特征配置
        target_configs = {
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
        }
        
        # 定义时间效应特征
        temporal_features = ['year_trend', 'cumulative_expansion', 'year_sin', 'year_cos']
        
        # 为每个目标变量准备特征集
        feature_sets = {}
        for target_key, target_config in target_configs.items():
            if target_config.get('exclude_temporal', False):
                # 排除时间效应特征
                feature_sets[target_key] = [col for col in self.feature_columns 
                                          if col not in temporal_features]
            else:
                # 包含所有特征
                feature_sets[target_key] = self.feature_columns.copy()
        
        # 数据分割策略 - 时间序列分割
        split_year = int(self.start_year + 0.8 * len(self.years))
        train_mask = self.analysis_data['year'] < split_year
        test_mask = self.analysis_data['year'] >= split_year
        
        self.logger.info(f"  训练/测试分割年份: {split_year}")
        self.logger.info(f"  训练集观测数: {train_mask.sum():,}")
        self.logger.info(f"  测试集观测数: {test_mask.sum():,}")
        
        # 检查训练集和测试集的有效性
        if train_mask.sum() == 0:
            self.logger.error("❌ 训练集为空")
            return
        
        if test_mask.sum() == 0:
            self.logger.error("❌ 测试集为空")
            return
        
        # 改进的XGBoost参数 - 防止过拟合
        xgb_params = {
            'n_estimators': 100,      # 减少树的数量
            'max_depth': 4,           # 减少树的深度
            'learning_rate': 0.05,    # 降低学习率
            'subsample': 0.7,         # 减少样本采样率
            'colsample_bytree': 0.7,  # 减少特征采样率
            'reg_alpha': 0.3,         # 增加L1正则化
            'reg_lambda': 0.3,        # 增加L2正则化
            'random_state': 42,
            'n_jobs': -1,
            'min_child_weight': 5,    # 增加最小子节点权重
            'gamma': 0.1              # 增加最小分割损失
        }
        
        # 对每个目标变量进行分析
        for target_key, target_config in target_configs.items():
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"分析目标变量: {target_config['name']}")
            self.logger.info(f"描述: {target_config['description']}")
            self.logger.info(f"{'='*60}")
            
            # 获取当前目标变量的特征集
            current_features = feature_sets[target_key]
            self.logger.info(f"使用特征数量: {len(current_features)}")
            
            if target_config.get('exclude_temporal', False):
                excluded_features = [f for f in temporal_features if f in self.feature_columns]
                self.logger.info(f"排除的时间效应特征: {excluded_features}")
            
            # 准备当前特征矩阵
            X_current = self.analysis_data[current_features].fillna(0)
            
            # 检查特征矩阵的数据类型
            self.logger.info("检查特征矩阵数据类型...")
            non_numeric_cols = []
            for col in X_current.columns:
                if X_current[col].dtype == 'object':
                    non_numeric_cols.append(col)
            
            if non_numeric_cols:
                self.logger.error(f"❌ 发现非数值特征列: {non_numeric_cols}")
                # 尝试转换为数值类型
                for col in non_numeric_cols:
                    self.logger.info(f"尝试转换特征 {col} 为数值类型...")
                    X_current[col] = pd.to_numeric(X_current[col], errors='coerce').fillna(0)
            
            # 再次检查数据类型
            remaining_non_numeric = []
            for col in X_current.columns:
                if X_current[col].dtype == 'object':
                    remaining_non_numeric.append(col)
            
            if remaining_non_numeric:
                self.logger.error(f"❌ 仍有非数值特征: {remaining_non_numeric}")
                # 移除这些列
                X_current = X_current.drop(columns=remaining_non_numeric)
                current_features = [col for col in current_features if col not in remaining_non_numeric]
                self.logger.warning(f"⚠️ 移除了 {len(remaining_non_numeric)} 个非数值特征")
            
            # 检查是否有无穷大值
            inf_cols = []
            for col in X_current.columns:
                if np.isinf(X_current[col]).any():
                    inf_cols.append(col)
            
            if inf_cols:
                self.logger.warning(f"⚠️ 发现包含无穷大值的列: {inf_cols}")
                # 用0替换无穷大值
                X_current = X_current.replace([np.inf, -np.inf], 0)
            
            self.logger.info(f"✓ 特征矩阵形状: {X_current.shape}")
            
            # 标准化特征
            self.logger.info("标准化特征...")
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_current)
            
            # 分割数据
            X_train = X_scaled[train_mask]
            X_test = X_scaled[test_mask]
            
            y = self.analysis_data[target_config['target']].values
            
            # 检查目标变量的有效性
            if np.isnan(y).all():
                self.logger.warning(f"⚠️ 目标变量 {target_key} 全部为NaN，跳过")
                continue
            
            # 处理NaN值
            if np.isnan(y).any():
                nan_count = np.isnan(y).sum()
                self.logger.warning(f"⚠️ 目标变量包含 {nan_count} 个NaN值")
                y = np.nan_to_num(y, nan=0.0)
            
            y_train = y[train_mask]
            y_test = y[test_mask]
            
            self.logger.info(f"目标变量统计:")
            self.logger.info(f"  训练集 - 均值: {y_train.mean():.3f}, 标准差: {y_train.std():.3f}")
            self.logger.info(f"  测试集 - 均值: {y_test.mean():.3f}, 标准差: {y_test.std():.3f}")
            
            # 训练XGBoost模型
            self.logger.info("训练XGBoost模型...")
            
            # 使用早停机制
            model = xgb.XGBRegressor(**xgb_params)
            
            # 训练模型（简化版，不使用eval_metric）
            model.fit(X_train, y_train)
            
            # 预测和评估
            self.logger.info("模型预测和评估...")
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # 计算评估指标
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            
            # 计算交叉验证分数
            self.logger.info("计算交叉验证分数...")
            from sklearn.model_selection import cross_val_score
            
            # 时间序列交叉验证
            cv_scores = cross_val_score(
                model, X_train, y_train, 
                cv=5, scoring='r2', n_jobs=-1
            )
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            # 多重特征重要性评估（借鉴step4.3和step4.7）
            self.logger.info("计算多重特征重要性...")
            
            # 1. XGBoost内置重要性
            xgb_importance = model.feature_importances_
            
            # 2. 排列重要性
            try:
                perm_importance = permutation_importance(
                    model, X_test, y_test, 
                    n_repeats=10, random_state=42, n_jobs=-1
                )
                perm_importance_scores = perm_importance.importances_mean
            except Exception as e:
                self.logger.warning(f"排列重要性计算失败: {e}")
                perm_importance_scores = np.zeros_like(xgb_importance)
            
            # 3. SHAP重要性
            self.logger.info("计算SHAP值...")
            try:
                explainer = shap.TreeExplainer(model)
                sample_size = min(500, len(X_train))  # 减少样本数量以提高速度
                sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
                X_sample = X_train[sample_indices]
                shap_values = explainer.shap_values(X_sample)
                
                # 计算SHAP重要性（绝对值的平均值）
                shap_importance = np.abs(shap_values).mean(axis=0)
                
                # 获取对应的样本索引信息
                train_data = self.analysis_data[train_mask]
                sample_data = train_data.iloc[sample_indices]
                
                self.shap_values[target_key] = {
                    'values': shap_values,
                    'expected_value': explainer.expected_value,
                    'feature_names': current_features,
                    'X_sample': X_sample,
                    'importance': shap_importance,
                    'sample_indices': sample_indices,
                    'sample_data': sample_data[['city_id', 'year']]
                }
                
                self.logger.info("✓ SHAP值计算完成")
            except Exception as e:
                self.logger.warning(f"⚠️ SHAP值计算失败: {e}")
                shap_importance = np.zeros_like(xgb_importance)
            
            # 4. 综合重要性评分（标准化后平均）
            from sklearn.preprocessing import MinMaxScaler
            scaler_importance = MinMaxScaler()
            
            # 标准化各种重要性分数
            importance_matrix = np.column_stack([
                xgb_importance,
                perm_importance_scores,
                shap_importance
            ])
            
            # 处理可能的NaN值
            importance_matrix = np.nan_to_num(importance_matrix, nan=0.0)
            
            # 标准化
            importance_normalized = scaler_importance.fit_transform(importance_matrix)
            
            # 计算综合评分（等权重平均）
            composite_importance = importance_normalized.mean(axis=1)
            
            # 创建特征重要性DataFrame
            importance_df = pd.DataFrame({
                'feature': current_features,
                'xgb_importance': xgb_importance,
                'perm_importance': perm_importance_scores,
                'shap_importance': shap_importance,
                'composite_importance': composite_importance,
                'category': [self.feature_categories.get(f, '其他') for f in current_features]
            })
            
            # 按综合重要性排序
            importance_df = importance_df.sort_values('composite_importance', ascending=False)
            
            # 存储结果（更新为包含多重重要性评估）
            self.models[target_key] = model
            self.results[target_key] = {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'cv_r2_mean': cv_mean,
                'cv_r2_std': cv_std,
                'feature_importance': model.feature_importances_,
                'perm_importance': perm_importance_scores,
                'shap_importance': shap_importance,
                'composite_importance': composite_importance,
                'feature_names': current_features,
                'scaler': scaler,
                'target_config': target_config,
                'importance_df': importance_df
            }
            
            # 存储特征重要性结果
            if not hasattr(self, 'feature_importance_df') or self.feature_importance_df is None:
                self.feature_importance_df = {}
            self.feature_importance_df[target_key] = importance_df
            
            # 输出结果（包含特征重要性信息）
            self.logger.info("✓ 模型训练完成:")
            self.logger.info(f"  训练集 R²: {train_r2:.4f}")
            self.logger.info(f"  测试集 R²: {test_r2:.4f}")
            self.logger.info(f"  交叉验证 R²: {cv_mean:.4f} (±{cv_std:.4f})")
            self.logger.info(f"  训练集 RMSE: {train_rmse:.4f}")
            self.logger.info(f"  测试集 RMSE: {test_rmse:.4f}")
            self.logger.info(f"  训练集 MAE: {train_mae:.4f}")
            self.logger.info(f"  测试集 MAE: {test_mae:.4f}")
            
            # 输出前10个最重要的特征
            self.logger.info("\n前10个最重要特征（综合评分）:")
            top_features = importance_df.head(10)
            for idx, row in top_features.iterrows():
                self.logger.info(f"  {row['feature']} ({row['category']}): {row['composite_importance']:.4f}")
            
            # 过拟合检查
            overfitting_score = train_r2 - test_r2
            if overfitting_score > 0.1:
                self.logger.warning(f"⚠️ 检测到过拟合 (差值: {overfitting_score:.4f})")
            else:
                self.logger.info(f"✓ 过拟合检查通过 (差值: {overfitting_score:.4f})")
        
        self.logger.info("\n" + "="*80)
        self.logger.info("XGBoost分析完成")
        self.logger.info("="*80)
        
        # 保存城市级别的SHAP值
        self.logger.info("\n保存城市级别的SHAP值...")
        self._save_city_level_shap_values()
        
        # 生成时间效应对比分析报告
        self._generate_temporal_effect_comparison()

    def _generate_temporal_effect_comparison(self):
        """生成时间效应对比分析报告"""
        self.logger.info("\n" + "="*80)
        self.logger.info("时间效应对比分析")
        self.logger.info("="*80)
        
        # 比较有无时间效应的模型性能
        if 'expansion_normalized' in self.results and 'expansion_normalized_no_temporal' in self.results:
            with_temporal = self.results['expansion_normalized']
            without_temporal = self.results['expansion_normalized_no_temporal']
            
            self.logger.info("\n模型性能对比（标准化扩张量）:")
            self.logger.info(f"  包含时间效应:")
            self.logger.info(f"    测试集 R²: {with_temporal['test_r2']:.4f}")
            self.logger.info(f"    测试集 RMSE: {with_temporal['test_rmse']:.4f}")
            self.logger.info(f"    交叉验证 R²: {with_temporal['cv_r2_mean']:.4f} (±{with_temporal['cv_r2_std']:.4f})")
            
            self.logger.info(f"  不包含时间效应:")
            self.logger.info(f"    测试集 R²: {without_temporal['test_r2']:.4f}")
            self.logger.info(f"    测试集 RMSE: {without_temporal['test_rmse']:.4f}")
            self.logger.info(f"    交叉验证 R²: {without_temporal['cv_r2_mean']:.4f} (±{without_temporal['cv_r2_std']:.4f})")
            
            # 计算性能差异
            r2_diff = with_temporal['test_r2'] - without_temporal['test_r2']
            rmse_diff = without_temporal['test_rmse'] - with_temporal['test_rmse']
            
            self.logger.info(f"\n时间效应的贡献:")
            self.logger.info(f"  R²提升: {r2_diff:.4f} ({r2_diff/without_temporal['test_r2']*100:.1f}%)")
            self.logger.info(f"  RMSE降低: {rmse_diff:.4f} ({rmse_diff/without_temporal['test_rmse']*100:.1f}%)")
            
            # 分析特征重要性差异
            if hasattr(self, 'feature_importance_df'):
                with_df = self.feature_importance_df.get('expansion_normalized')
                without_df = self.feature_importance_df.get('expansion_normalized_no_temporal')
                
                if with_df is not None and without_df is not None:
                    self.logger.info(f"\n特征重要性对比（前5个特征）:")
                    self.logger.info(f"  包含时间效应:")
                    for idx, row in with_df.head(5).iterrows():
                        self.logger.info(f"    {row['feature']} ({row['category']}): {row['composite_importance']:.4f}")
                    
                    self.logger.info(f"  不包含时间效应:")
                    for idx, row in without_df.head(5).iterrows():
                        self.logger.info(f"    {row['feature']} ({row['category']}): {row['composite_importance']:.4f}")
            
            # 保存对比结果到文件
            self._save_temporal_comparison_results(with_temporal, without_temporal, r2_diff, rmse_diff)
        
        else:
            self.logger.warning("⚠️ 缺少必要的模型结果，无法进行时间效应对比分析")

    def _save_city_level_shap_values(self):
        """保存城市级别的SHAP值到CSV文件"""
        try:
            for target_key in self.shap_values.keys():
                if target_key in self.shap_values:
                    self.logger.info(f"处理目标变量: {target_key}")
                    
                    shap_info = self.shap_values[target_key]
                    shap_values = shap_info['values']
                    feature_names = shap_info['feature_names']
                    sample_data = shap_info['sample_data']
                    
                    # 创建SHAP值DataFrame
                    shap_df = pd.DataFrame(
                        shap_values,
                        columns=feature_names
                    )
                    
                    # 添加城市ID和年份信息（使用存储的样本数据）
                    shap_df['city_id'] = sample_data['city_id'].values
                    shap_df['year'] = sample_data['year'].values
                    
                    # 保存到CSV
                    output_file = os.path.join(self.output_dir, f"shap_values_by_city_{target_key}.csv")
                    shap_df.to_csv(output_file, index=False)
                    self.logger.info(f"✓ 城市级别SHAP值已保存到: {output_file} (样本数: {len(shap_values)})")
                else:
                    self.logger.warning(f"⚠️ 目标变量 {target_key} 缺少SHAP值数据")
        except Exception as e:
            self.logger.error(f"保存城市级别SHAP值失败: {e}")
            import traceback
            self.logger.error(f"详细错误信息: {traceback.format_exc()}")
    
    def _save_temporal_comparison_results(self, with_temporal, without_temporal, r2_diff, rmse_diff):
        """保存时间效应对比结果到文件"""
        try:
            comparison_results = {
                'temporal_effect_analysis': {
                    'with_temporal_features': {
                        'test_r2': with_temporal['test_r2'],
                        'test_rmse': with_temporal['test_rmse'],
                        'test_mae': with_temporal['test_mae'],
                        'cv_r2_mean': with_temporal['cv_r2_mean'],
                        'cv_r2_std': with_temporal['cv_r2_std']
                    },
                    'without_temporal_features': {
                        'test_r2': without_temporal['test_r2'],
                        'test_rmse': without_temporal['test_rmse'],
                        'test_mae': without_temporal['test_mae'],
                        'cv_r2_mean': without_temporal['cv_r2_mean'],
                        'cv_r2_std': without_temporal['cv_r2_std']
                    },
                    'temporal_effect_contribution': {
                        'r2_improvement': r2_diff,
                        'r2_improvement_percentage': r2_diff/without_temporal['test_r2']*100,
                        'rmse_reduction': rmse_diff,
                        'rmse_reduction_percentage': rmse_diff/without_temporal['test_rmse']*100
                    }
                }
            }
            
            # 保存到JSON文件
            import json
            output_file = os.path.join(self.output_dir, 'temporal_effect_comparison.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(comparison_results, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"✓ 时间效应对比结果已保存到: {output_file}")
            
        except Exception as e:
            self.logger.error(f"保存时间效应对比结果失败: {e}")

    def run_panel_regression(self):
        """运行面板回归分析（修复多重共线性问题）"""
        self.logger.info("开始面板回归分析...")
        
        if not panel_models_available:
            self.logger.warning("linearmodels不可用，跳过面板回归分析")
            return
        
        # 准备面板数据
        panel_df = self.analysis_data.copy()
        panel_df = panel_df.set_index(['city_id', 'year'])
        
        # 选择主要变量（避免维度过高）
        main_vars = []
        for var in self.all_fixed_vars:
            if var in panel_df.columns and var not in ['COUNTRY_ISO']:
                main_vars.append(var)
        
        # 添加时变因子
        time_vars = ['landscan_mean_pixel', 'landscan_sum', 'NTL']
        for var in time_vars:
            if var in panel_df.columns:
                main_vars.append(var)
        
        # 添加滞后因子
        lag_vars = ['landscan_mean_pixel_lag1', 'landscan_sum_lag1', 'NTL_lag1']
        for var in lag_vars:
            if var in panel_df.columns:
                main_vars.append(var)
        
        # 添加累积效应和时间趋势
        main_vars.extend(['cumulative_expansion', 'year_trend'])
        
        # 过滤可用变量
        available_vars = [var for var in main_vars if var in panel_df.columns]
        
        try:
            # 固定效应模型
            y = panel_df['expansion']
            X = panel_df[available_vars]
            
            # 移除缺失值
            data_clean = pd.concat([y, X], axis=1).dropna()
            if len(data_clean) < 100:
                self.logger.warning("清洗后数据过少，跳过面板回归")
                return
            
            y_clean = data_clean['expansion']
            X_clean = data_clean[available_vars]
            
            # 多重共线性检测和处理
            self.logger.info("检测和处理多重共线性...")
            X_final = self._handle_multicollinearity(X_clean)
            
            if X_final.shape[1] == 0:
                self.logger.warning("所有变量都被移除，跳过面板回归")
                return
            
            self.logger.info(f"多重共线性处理后保留变量: {list(X_final.columns)}")
            
            # 固定效应回归
            fe_model = PanelOLS(y_clean, X_final, entity_effects=True, time_effects=True, 
                              check_rank=False, drop_absorbed=True)
            fe_results = fe_model.fit(cov_type='clustered', cluster_entity=True)
            
            # 随机效应回归
            re_model = RandomEffects(y_clean, X_final, check_rank=False)
            re_results = re_model.fit(cov_type='clustered', cluster_entity=True)
            
            # 存储结果
            self.results['panel_fe'] = {
                'model': fe_model,
                'results': fe_results,
                'summary': str(fe_results.summary),
                'variables_used': list(X_final.columns)
            }
            
            self.results['panel_re'] = {
                'model': re_model,
                'results': re_results,
                'summary': str(re_results.summary),
                'variables_used': list(X_final.columns)
            }
            
            self.logger.info("✓ 面板回归分析完成:")
            self.logger.info(f"  使用变量数量: {X_final.shape[1]}")
            self.logger.info(f"  固定效应模型 R²: {fe_results.rsquared:.4f}")
            self.logger.info(f"  随机效应模型 R²: {re_results.rsquared:.4f}")
            
            # 保存回归结果到文件
            self._save_panel_results(fe_results, re_results, X_final.columns)
            
        except Exception as e:
            self.logger.error(f"面板回归分析失败: {e}")
            import traceback
            self.logger.error(f"详细错误信息: {traceback.format_exc()}")

    def _handle_multicollinearity(self, X):
        """处理多重共线性问题"""
        from sklearn.preprocessing import StandardScaler
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        
        self.logger.info(f"原始变量数量: {X.shape[1]}")
        
        # 1. 移除常数列
        X_filtered = X.copy()
        constant_cols = []
        for col in X_filtered.columns:
            if X_filtered[col].nunique() <= 1:
                constant_cols.append(col)
        
        if constant_cols:
            self.logger.info(f"移除常数列: {constant_cols}")
            X_filtered = X_filtered.drop(columns=constant_cols)
        
        if X_filtered.shape[1] == 0:
            self.logger.warning("所有变量都是常数，无法进行回归")
            return pd.DataFrame()
        
        # 2. 相关性分析 - 移除高度相关的变量
        corr_matrix = X_filtered.corr().abs()
        upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # 找到高度相关的变量对（相关系数 > 0.95）
        high_corr_pairs = []
        for col in upper_triangle.columns:
            for idx in upper_triangle.index:
                if upper_triangle.loc[idx, col] > 0.95:
                    high_corr_pairs.append((idx, col, upper_triangle.loc[idx, col]))
        
        # 移除高度相关的变量（保留第一个）
        vars_to_remove = set()
        for var1, var2, corr_val in high_corr_pairs:
            self.logger.info(f"发现高度相关变量: {var1} vs {var2} (r={corr_val:.3f})")
            vars_to_remove.add(var2)  # 移除第二个变量
        
        if vars_to_remove:
            self.logger.info(f"移除高度相关变量: {list(vars_to_remove)}")
            X_filtered = X_filtered.drop(columns=list(vars_to_remove))
        
        if X_filtered.shape[1] == 0:
            self.logger.warning("移除高度相关变量后无剩余变量")
            return pd.DataFrame()
        
        # 3. VIF检测（方差膨胀因子）
        try:
            # 标准化数据用于VIF计算
            scaler = StandardScaler()
            X_scaled = pd.DataFrame(
                scaler.fit_transform(X_filtered),
                columns=X_filtered.columns,
                index=X_filtered.index
            )
            
            # 计算VIF
            vif_threshold = 10.0  # VIF阈值
            max_iterations = 10   # 最大迭代次数
            
            for iteration in range(max_iterations):
                if X_scaled.shape[1] <= 1:
                    break
                
                # 计算每个变量的VIF
                vif_data = pd.DataFrame()
                vif_data["Variable"] = X_scaled.columns
                vif_data["VIF"] = [variance_inflation_factor(X_scaled.values, i) 
                                  for i in range(X_scaled.shape[1])]
                
                # 找到最高VIF值
                max_vif = vif_data["VIF"].max()
                
                if max_vif <= vif_threshold:
                    self.logger.info(f"VIF检测完成，最大VIF: {max_vif:.2f}")
                    break
                
                # 移除VIF最高的变量
                var_to_remove = vif_data.loc[vif_data["VIF"].idxmax(), "Variable"]
                self.logger.info(f"移除高VIF变量: {var_to_remove} (VIF={max_vif:.2f})")
                
                X_scaled = X_scaled.drop(columns=[var_to_remove])
                X_filtered = X_filtered.drop(columns=[var_to_remove])
            
            # 显示最终VIF结果
            if X_scaled.shape[1] > 1:
                final_vif = pd.DataFrame()
                final_vif["Variable"] = X_scaled.columns
                final_vif["VIF"] = [variance_inflation_factor(X_scaled.values, i) 
                                   for i in range(X_scaled.shape[1])]
                self.logger.info("最终VIF结果:")
                for _, row in final_vif.iterrows():
                    self.logger.info(f"  {row['Variable']}: {row['VIF']:.2f}")
            
        except Exception as e:
            self.logger.warning(f"VIF计算失败: {e}，跳过VIF检测")
        
        self.logger.info(f"多重共线性处理完成，保留变量数量: {X_filtered.shape[1]}")
        return X_filtered
    
    def _save_panel_results(self, fe_results, re_results, variables_used):
        """保存面板回归结果到文件"""
        try:
            results_dir = self.output_dir / "panel_regression_results"
            results_dir.mkdir(exist_ok=True)
            
            # 保存固定效应模型结果
            with open(results_dir / "fixed_effects_results.txt", 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("固定效应面板回归结果\n")
                f.write("=" * 80 + "\n")
                f.write(str(fe_results.summary))
                f.write("\n\n使用的变量:\n")
                for var in variables_used:
                    f.write(f"  - {var}\n")
            
            # 保存随机效应模型结果
            with open(results_dir / "random_effects_results.txt", 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("随机效应面板回归结果\n")
                f.write("=" * 80 + "\n")
                f.write(str(re_results.summary))
                f.write("\n\n使用的变量:\n")
                for var in variables_used:
                    f.write(f"  - {var}\n")
            
            # 提取系数和p值用于论文
            fe_params = fe_results.params
            fe_pvalues = fe_results.pvalues
            re_params = re_results.params
            re_pvalues = re_results.pvalues
            
            # 创建结果汇总表
            results_summary = pd.DataFrame({
                'Variable': variables_used,
                'FE_Coefficient': [fe_params.get(var, np.nan) for var in variables_used],
                'FE_P_Value': [fe_pvalues.get(var, np.nan) for var in variables_used],
                'RE_Coefficient': [re_params.get(var, np.nan) for var in variables_used],
                'RE_P_Value': [re_pvalues.get(var, np.nan) for var in variables_used]
            })
            
            # 添加显著性标记
            def add_significance(p_val):
                if pd.isna(p_val):
                    return ''
                elif p_val < 0.001:
                    return '***'
                elif p_val < 0.01:
                    return '**'
                elif p_val < 0.05:
                    return '*'
                else:
                    return ''
            
            results_summary['FE_Significance'] = results_summary['FE_P_Value'].apply(add_significance)
            results_summary['RE_Significance'] = results_summary['RE_P_Value'].apply(add_significance)
            
            # 保存汇总表
            results_summary.to_csv(results_dir / "regression_summary.csv", index=False, encoding='utf-8')
            
            # 保存模型统计信息
            model_stats = {
                'Fixed Effects Model': {
                    'R-squared': fe_results.rsquared,
                    'Adjusted R-squared': getattr(fe_results, 'rsquared_adj', 'N/A'),
                    'F-statistic': getattr(fe_results.f_statistic, 'stat', 'N/A'),
                    'F-statistic p-value': getattr(fe_results.f_statistic, 'pval', 'N/A'),
                    'Number of observations': fe_results.nobs,
                    'Number of entities': fe_results.entity_info.total,
                    'Number of time periods': fe_results.time_info.total
                },
                'Random Effects Model': {
                    'R-squared': re_results.rsquared,
                    'Adjusted R-squared': getattr(re_results, 'rsquared_adj', 'N/A'),
                    'Number of observations': re_results.nobs,
                    'Number of entities': re_results.entity_info.total,
                    'Number of time periods': re_results.time_info.total
                }
            }
            
            import json
            with open(results_dir / "model_statistics.json", 'w', encoding='utf-8') as f:
                json.dump(model_stats, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"✓ 面板回归结果已保存到: {results_dir}")
            
        except Exception as e:
            self.logger.error(f"保存面板回归结果失败: {e}")

    def analyze_temporal_dynamics(self):
        """分析时间动态特征"""
        self.logger.info("分析时间动态特征...")
        
        # 年度总扩张趋势
        yearly_expansion = self.analysis_data.groupby('year')['expansion'].agg(['sum', 'mean', 'count'])
        yearly_expansion.columns = ['总扩张量', '平均扩张量', '活跃城市数']
        
        # 计算年度增长率
        yearly_expansion['扩张增长率'] = yearly_expansion['总扩张量'].pct_change() * 100
        
        # 驱动因子的时间变化
        time_varying_trends = {}
        for var in ['landscan_mean_pixel', 'landscan_sum', 'NTL']:
            if var in self.analysis_data.columns:
                yearly_avg = self.analysis_data.groupby('year')[var].mean()
                time_varying_trends[var] = yearly_avg
        
        # 存储时间动态分析结果
        self.temporal_dynamics = {
            'yearly_expansion': yearly_expansion,
            'time_varying_trends': time_varying_trends
        }
        
        self.logger.info("✓ 时间动态分析完成")

    def create_comprehensive_visualizations(self):
        """创建综合可视化"""
        self.logger.info("创建综合可视化...")
        
        viz_dir = self.output_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # 1. 时间序列趋势图
        self._create_temporal_trends_plot(viz_dir)
        
        # 2. 特征重要性分析
        self._create_feature_importance_plot(viz_dir)
        
        # 3. SHAP分析图
        self._create_shap_analysis_plot(viz_dir)
        
        # 4. 面板数据描述性分析
        self._create_panel_descriptive_plot(viz_dir)
        
        # 5. 驱动因子时间变化
        self._create_driver_temporal_plot(viz_dir)
        
        self.logger.info(f"✓ 可视化图表已保存到: {viz_dir}")

    def _create_temporal_trends_plot(self, viz_dir):
        """Create temporal trends plot (全部英文输出)"""
        yearly_data = self.temporal_dynamics['yearly_expansion']
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Total expansion trend
        axes[0,0].plot(yearly_data.index, yearly_data['总扩张量'], 'b-', linewidth=2, marker='o')
        axes[0,0].set_title('Annual Total Expansion Trend', fontsize=14, fontweight='bold')  # 年度总扩张量趋势
        axes[0,0].set_xlabel('Year')  # 年份
        axes[0,0].set_ylabel('Total Expansion')  # 总扩张量
        axes[0,0].grid(True, alpha=0.3)
        
        # Mean expansion trend
        axes[0,1].plot(yearly_data.index, yearly_data['平均扩张量'], 'g-', linewidth=2, marker='s')
        axes[0,1].set_title('Annual Mean Expansion Trend', fontsize=14, fontweight='bold')  # 年度平均扩张量趋势
        axes[0,1].set_xlabel('Year')
        axes[0,1].set_ylabel('Mean Expansion')
        axes[0,1].grid(True, alpha=0.3)
        
        # Active cities trend
        axes[1,0].plot(yearly_data.index, yearly_data['活跃城市数'], 'r-', linewidth=2, marker='^')
        axes[1,0].set_title('Annual Number of Active Cities', fontsize=14, fontweight='bold')  # 年度活跃城市数趋势
        axes[1,0].set_xlabel('Year')
        axes[1,0].set_ylabel('Number of Active Cities')
        axes[1,0].grid(True, alpha=0.3)
        
        # Expansion growth rate
        growth_data = yearly_data['扩张增长率'].dropna()
        axes[1,1].bar(growth_data.index, growth_data.values, alpha=0.7)
        axes[1,1].set_title('Annual Expansion Growth Rate', fontsize=14, fontweight='bold')  # 年度扩张增长率
        axes[1,1].set_xlabel('Year')
        axes[1,1].set_ylabel('Growth Rate (%)')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(viz_dir / "temporal_trends.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_feature_importance_plot(self, viz_dir):
        """Create comprehensive feature importance plots (借鉴step4.3和step4.7的多重重要性评估)"""
        # 创建综合特征重要性分析
        all_importance = pd.DataFrame()
        all_importance['feature'] = self.feature_columns
        
        # 收集所有类型的重要性分数
        for target_key, results in self.results.items():
            # 检查是否有importance_df，如果有则使用它
            if 'importance_df' in results:
                importance_df = results['importance_df']
                # 确保特征顺序一致
                feature_mapping = {feature: idx for idx, feature in enumerate(all_importance['feature'])}
                
                # 创建对应的重要性数组
                xgb_scores = np.zeros(len(all_importance))
                perm_scores = np.zeros(len(all_importance))
                shap_scores = np.zeros(len(all_importance))
                composite_scores = np.zeros(len(all_importance))
                
                for _, row in importance_df.iterrows():
                    if row['feature'] in feature_mapping:
                        idx = feature_mapping[row['feature']]
                        if 'xgb_importance' in row:
                            xgb_scores[idx] = row['xgb_importance']
                        if 'perm_importance' in row:
                            perm_scores[idx] = row['perm_importance']
                        elif 'permutation_importance' in row:
                            perm_scores[idx] = row['permutation_importance']
                        if 'shap_importance' in row:
                            shap_scores[idx] = row['shap_importance']
                        if 'composite_importance' in row:
                            composite_scores[idx] = row['composite_importance']
                
                all_importance[f'{target_key}_xgb'] = xgb_scores
                all_importance[f'{target_key}_perm'] = perm_scores
                all_importance[f'{target_key}_shap'] = shap_scores
                all_importance[f'{target_key}_composite'] = composite_scores
            else:
                # 使用原始方法 - 跳过，因为新的移除时间效应的模型使用importance_df
                self.logger.warning(f"跳过 {target_key}，因为没有importance_df")
                continue
        
        # 计算各种平均重要性
        xgb_cols = [col for col in all_importance.columns if col.endswith('_xgb')]
        perm_cols = [col for col in all_importance.columns if col.endswith('_perm')]
        shap_cols = [col for col in all_importance.columns if col.endswith('_shap')]
        composite_cols = [col for col in all_importance.columns if col.endswith('_composite')]
        
        if xgb_cols:
            all_importance['avg_xgb_importance'] = all_importance[xgb_cols].mean(axis=1)
        if perm_cols:
            all_importance['avg_perm_importance'] = all_importance[perm_cols].mean(axis=1)
        if shap_cols:
            all_importance['avg_shap_importance'] = all_importance[shap_cols].mean(axis=1)
        if composite_cols:
            all_importance['avg_composite_importance'] = all_importance[composite_cols].mean(axis=1)
            all_importance = all_importance.sort_values('avg_composite_importance', ascending=False)
        else:
            # 如果没有综合重要性，使用XGBoost重要性排序
            if xgb_cols:
                all_importance = all_importance.sort_values('avg_xgb_importance', ascending=False)
        
        # Draw Top 20 feature comparison (更新为多重重要性对比)
        top_features = all_importance.head(20)
        
        fig, axes = plt.subplots(2, 3, figsize=(24, 16))
        
        # 1. 综合重要性条形图（如果可用）
        if 'avg_composite_importance' in top_features.columns:
            axes[0,0].barh(range(len(top_features)), top_features['avg_composite_importance'], alpha=0.8, color='purple')
            axes[0,0].set_yticks(range(len(top_features)))
            axes[0,0].set_yticklabels(top_features['feature'])
            axes[0,0].set_xlabel('Composite Importance Score')  # 综合重要性评分
            axes[0,0].set_title('Top 20 Composite Feature Importance', fontsize=14, fontweight='bold')  # Top 20 综合特征重要性
            axes[0,0].grid(True, alpha=0.3)
        elif 'avg_xgb_importance' in top_features.columns:
            axes[0,0].barh(range(len(top_features)), top_features['avg_xgb_importance'], alpha=0.8)
            axes[0,0].set_yticks(range(len(top_features)))
            axes[0,0].set_yticklabels(top_features['feature'])
            axes[0,0].set_xlabel('XGBoost Feature Importance')  # XGBoost特征重要性
            axes[0,0].set_title('Top 20 XGBoost Feature Importance', fontsize=14, fontweight='bold')  # Top 20 XGBoost特征重要性
            axes[0,0].grid(True, alpha=0.3)
        
        # 2. 多重重要性方法对比
        importance_methods = ['avg_xgb_importance', 'avg_perm_importance', 'avg_shap_importance', 'avg_composite_importance']
        available_methods = [method for method in importance_methods if method in top_features.columns]
        
        if len(available_methods) > 1:
            # 选择前15个特征以便显示
            top_15 = top_features.head(15)
            heatmap_data = top_15[available_methods].T
            heatmap_data.columns = top_15['feature']
            
            im = axes[0,1].imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
            axes[0,1].set_xticks(range(len(heatmap_data.columns)))
            axes[0,1].set_xticklabels(heatmap_data.columns, rotation=45, ha='right')
            axes[0,1].set_yticks(range(len(heatmap_data.index)))
            method_labels = [method.replace('avg_', '').replace('_importance', '').upper() for method in heatmap_data.index]
            axes[0,1].set_yticklabels(method_labels)
            axes[0,1].set_title('Multi-Method Feature Importance Comparison', fontsize=14, fontweight='bold')  # 多方法特征重要性对比
            # Add value labels
            for i in range(len(heatmap_data.index)):
                for j in range(len(heatmap_data.columns)):
                    text = axes[0,1].text(j, i, f'{heatmap_data.iloc[i, j]:.3f}',
                                        ha="center", va="center", color="black", fontsize=8)
            plt.colorbar(im, ax=axes[0,1])
        else:
            axes[0,1].text(0.5, 0.5, 'Insufficient methods for comparison', ha='center', va='center', transform=axes[0,1].transAxes)
            axes[0,1].set_title('Multi-Method Feature Importance Comparison', fontsize=14, fontweight='bold')
        
        # 3. 重要性方法分布对比（箱线图）
        if len(available_methods) > 1:
            importance_values = []
            method_names = []
            for method in available_methods:
                importance_values.extend(top_features[method].values)
                method_labels = method.replace('avg_', '').replace('_importance', '').upper()
                method_names.extend([method_labels] * len(top_features))
            import seaborn as sns
            boxplot_data = pd.DataFrame({
                'importance': importance_values,
                'method': method_names
            })
            sns.boxplot(data=boxplot_data, x='method', y='importance', ax=axes[0,2])
            axes[0,2].set_title('Feature Importance Distribution by Method', fontsize=14, fontweight='bold')  # 各方法特征重要性分布
            axes[0,2].set_xlabel('Importance Method')
            axes[0,2].set_ylabel('Feature Importance')
            axes[0,2].grid(True, alpha=0.3)
        else:
            axes[0,2].text(0.5, 0.5, 'Insufficient methods for distribution comparison', ha='center', va='center', transform=axes[0,2].transAxes)
            axes[0,2].set_title('Feature Importance Distribution by Method', fontsize=14, fontweight='bold')
        
        # 4. 按特征类别的重要性分析（使用新的分类体系）
        # 添加特征类别信息
        top_features['category'] = [self.feature_categories.get(f, '其他') for f in top_features['feature']]
        
        # 计算各类别的重要性总和
        importance_col = 'avg_composite_importance' if 'avg_composite_importance' in top_features.columns else 'avg_xgb_importance'
        if importance_col in top_features.columns:
            category_importance = top_features.groupby('category')[importance_col].sum().sort_values(ascending=False)
            
            # 绘制类别重要性饼图
            if len(category_importance) > 0 and category_importance.sum() > 0:
                # 过滤掉0值和NaN值
                valid_categories = category_importance[category_importance > 0]
                if len(valid_categories) > 0:
                    axes[1,0].pie(valid_categories.values, labels=valid_categories.index, autopct='%1.1f%%', startangle=90)
                    axes[1,0].set_title('Feature Category Importance Distribution', fontsize=14, fontweight='bold')  # 特征类别重要性分布
                else:
                    axes[1,0].text(0.5, 0.5, 'No valid category data', ha='center', va='center', transform=axes[1,0].transAxes)
                    axes[1,0].set_title('Feature Category Importance Distribution', fontsize=14, fontweight='bold')
            else:
                axes[1,0].text(0.5, 0.5, 'No category data available', ha='center', va='center', transform=axes[1,0].transAxes)
                axes[1,0].set_title('Feature Category Importance Distribution', fontsize=14, fontweight='bold')
        else:
            axes[1,0].text(0.5, 0.5, 'No importance data available', ha='center', va='center', transform=axes[1,0].transAxes)
            axes[1,0].set_title('Feature Category Importance Distribution', fontsize=14, fontweight='bold')
        
        # 5. 各类别内部特征重要性对比
        if importance_col in top_features.columns and len(top_features) > 0:
            # 选择主要类别（前5个）
            main_categories = category_importance.head(5).index.tolist() if 'category_importance' in locals() else top_features['category'].value_counts().head(5).index.tolist()
            category_data = top_features[top_features['category'].isin(main_categories)]
            
            if len(category_data) > 0:
                sns.boxplot(data=category_data, x='category', y=importance_col, ax=axes[1,1])
                axes[1,1].set_title('Feature Importance by Category', fontsize=14, fontweight='bold')  # 各类别特征重要性
                axes[1,1].set_xlabel('Feature Category')
                axes[1,1].set_ylabel('Feature Importance')
                axes[1,1].tick_params(axis='x', rotation=45)
                axes[1,1].grid(True, alpha=0.3)
            else:
                axes[1,1].text(0.5, 0.5, 'No category data for comparison', ha='center', va='center', transform=axes[1,1].transAxes)
                axes[1,1].set_title('Feature Importance by Category', fontsize=14, fontweight='bold')
        else:
            axes[1,1].text(0.5, 0.5, 'No data available', ha='center', va='center', transform=axes[1,1].transAxes)
            axes[1,1].set_title('Feature Importance by Category', fontsize=14, fontweight='bold')
        
        # 6. 特征重要性排名对比（如果有多种方法）
        if len(available_methods) > 1:
            # 计算各方法的特征排名相关性
            rank_corr_data = []
            for i, method1 in enumerate(available_methods):
                for j, method2 in enumerate(available_methods):
                    if i < j:  # 避免重复
                        rank1 = top_features[method1].rank(ascending=False)
                        rank2 = top_features[method2].rank(ascending=False)
                        corr = rank1.corr(rank2)
                        rank_corr_data.append({
                            'Method1': method1.replace('avg_', '').replace('_importance', '').upper(),
                            'Method2': method2.replace('avg_', '').replace('_importance', '').upper(),
                            'Correlation': corr
                        })
            
            if rank_corr_data:
                corr_df = pd.DataFrame(rank_corr_data)
                axes[1,2].bar(range(len(corr_df)), corr_df['Correlation'], alpha=0.8)
                axes[1,2].set_xticks(range(len(corr_df)))
                axes[1,2].set_xticklabels([f"{row['Method1']}\nvs\n{row['Method2']}" for _, row in corr_df.iterrows()], fontsize=8)
                axes[1,2].set_ylabel('Rank Correlation')
                axes[1,2].set_title('Feature Ranking Correlation Between Methods', fontsize=14, fontweight='bold')  # 方法间特征排名相关性
                axes[1,2].grid(True, alpha=0.3)
            else:
                axes[1,2].text(0.5, 0.5, 'No correlation data', ha='center', va='center', transform=axes[1,2].transAxes)
                axes[1,2].set_title('Feature Ranking Correlation Between Methods', fontsize=14, fontweight='bold')
        else:
            axes[1,2].text(0.5, 0.5, 'Insufficient methods for correlation analysis', ha='center', va='center', transform=axes[1,2].transAxes)
            axes[1,2].set_title('Feature Ranking Correlation Between Methods', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(viz_dir / "feature_importance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        # 为每个模型创建详细的特征重要性图表（包含多重评估）
        for target_key, results in self.results.items():
            if 'importance_df' in results:
                # 使用新的综合重要性DataFrame
                importance_df = results['importance_df'].head(20)
                
                # 创建多子图显示不同重要性评估
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                
                # 1. 综合重要性
                axes[0,0].barh(range(len(importance_df)), importance_df['composite_importance'], alpha=0.8, color='purple')
                axes[0,0].set_yticks(range(len(importance_df)))
                axes[0,0].set_yticklabels(importance_df['feature'])
                axes[0,0].set_xlabel('Composite Importance Score')
                axes[0,0].set_title(f'Composite Feature Importance - {results["target_config"]["name"]}', fontsize=12, fontweight='bold')
                axes[0,0].grid(True, alpha=0.3)
                
                # 2. XGBoost重要性
                axes[0,1].barh(range(len(importance_df)), importance_df['xgb_importance'], alpha=0.8, color='blue')
                axes[0,1].set_yticks(range(len(importance_df)))
                axes[0,1].set_yticklabels(importance_df['feature'])
                axes[0,1].set_xlabel('XGBoost Importance')
                axes[0,1].set_title(f'XGBoost Feature Importance - {results["target_config"]["name"]}', fontsize=12, fontweight='bold')
                axes[0,1].grid(True, alpha=0.3)
                
                # 3. 排列重要性
                axes[1,0].barh(range(len(importance_df)), importance_df['perm_importance'], alpha=0.8, color='green')
                axes[1,0].set_yticks(range(len(importance_df)))
                axes[1,0].set_yticklabels(importance_df['feature'])
                axes[1,0].set_xlabel('Permutation Importance')
                axes[1,0].set_title(f'Permutation Feature Importance - {results["target_config"]["name"]}', fontsize=12, fontweight='bold')
                axes[1,0].grid(True, alpha=0.3)
                
                # 4. SHAP重要性
                axes[1,1].barh(range(len(importance_df)), importance_df['shap_importance'], alpha=0.8, color='orange')
                axes[1,1].set_yticks(range(len(importance_df)))
                axes[1,1].set_yticklabels(importance_df['feature'])
                axes[1,1].set_xlabel('SHAP Importance')
                axes[1,1].set_title(f'SHAP Feature Importance - {results["target_config"]["name"]}', fontsize=12, fontweight='bold')
                axes[1,1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig(viz_dir / f"feature_importance_detailed_{target_key}.png", dpi=300, bbox_inches='tight')
                plt.close()
                
            elif 'feature_importance' in results:
                # 兼容旧版本，只有XGBoost重要性
                feature_importance = results['feature_importance']
                
                # 检查feature_importance是DataFrame还是数组
                if isinstance(feature_importance, pd.DataFrame):
                    # 如果是DataFrame，直接使用
                    importance_df = feature_importance.head(20)
                else:
                    # 如果是数组，创建DataFrame
                    feature_names = results.get('feature_names', results.get('feature_columns', []))
                    importance_df = pd.DataFrame({
                        'feature': feature_names,
                        'importance': feature_importance
                    }).sort_values('importance', ascending=False)
                top_features_single = importance_df.head(20)
                plt.figure(figsize=(12, 8))
                
                # 确定要使用的重要性列
                if 'composite_importance' in top_features_single.columns:
                    importance_col = 'composite_importance'
                    title_suffix = 'Composite Importance'
                elif 'importance' in top_features_single.columns:
                    importance_col = 'importance'
                    title_suffix = 'Feature Importance'
                else:
                    # 使用第一个数值列
                    numeric_cols = top_features_single.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        importance_col = numeric_cols[0]
                        title_suffix = importance_col.replace('_', ' ').title()
                    else:
                        self.logger.warning(f"无法找到重要性列用于 {target_key}")
                        plt.close()
                        continue
                
                bars = plt.barh(range(len(top_features_single)), top_features_single[importance_col], alpha=0.8)
                plt.yticks(range(len(top_features_single)), top_features_single['feature'])
                plt.xlabel(title_suffix)
                plt.title(f'Top 20 {title_suffix} - {results["target_config"]["name"]}', fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3)
                # Add value labels
                for i, bar in enumerate(bars):
                    width = bar.get_width()
                    plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                            f'{width:.3f}', ha='left', va='center', fontsize=8)
                plt.tight_layout()
                plt.savefig(viz_dir / f"feature_importance_{target_key}.png", dpi=300, bbox_inches='tight')
                plt.close()

    def _create_shap_analysis_plot(self, viz_dir):
        """Create SHAP analysis plots (全部英文输出)"""
        for target_key, shap_data in self.shap_values.items():
            if not shap_data:
                continue
            # Get model config
            target_config = self.results[target_key]['target_config']
            # SHAP summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_data['values'], 
                             shap_data['X_sample'], 
                             feature_names=shap_data['feature_names'],
                             show=False, max_display=20)
            plt.title(f'SHAP Value Analysis - {target_config["name"]}', fontsize=14, fontweight='bold')  # SHAP值分析
            plt.tight_layout()
            plt.savefig(viz_dir / f"shap_summary_{target_key}.png", dpi=300, bbox_inches='tight')
            plt.close()
            # SHAP bar plot
            try:
                mean_shap_values = np.mean(np.abs(shap_data['values']), axis=0)
                shap_importance = pd.DataFrame({
                    'feature': shap_data['feature_names'],
                    'shap_importance': mean_shap_values
                }).sort_values('shap_importance', ascending=False)
                top_20_shap = shap_importance.head(20)
                plt.figure(figsize=(12, 8))
                bars = plt.barh(range(len(top_20_shap)), top_20_shap['shap_importance'], alpha=0.8)
                plt.yticks(range(len(top_20_shap)), top_20_shap['feature'])
                plt.xlabel('Mean Absolute SHAP Value')  # 平均绝对SHAP值
                plt.title(f'SHAP Feature Importance - {target_config["name"]}', fontsize=14, fontweight='bold')  # SHAP特征重要性
                plt.grid(True, alpha=0.3)
                # Add value labels
                for i, bar in enumerate(bars):
                    width = bar.get_width()
                    plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                            f'{width:.3f}', ha='left', va='center', fontsize=8)
                plt.tight_layout()
                plt.savefig(viz_dir / f"shap_bar_{target_key}.png", dpi=300, bbox_inches='tight')
                plt.close()
            except Exception as e:
                self.logger.warning(f"⚠️ SHAP bar plot creation failed ({target_key}): {e}")
        # SHAP comparison across all models
        if len(self.shap_values) > 1:
            try:
                feature_shap_comparison = pd.DataFrame()
                feature_shap_comparison['feature'] = self.feature_columns
                for target_key, shap_data in self.shap_values.items():
                    if shap_data:
                        mean_abs_shap = np.mean(np.abs(shap_data['values']), axis=0)
                        feature_shap_comparison[f'{target_key}_shap'] = mean_abs_shap
                shap_cols = [col for col in feature_shap_comparison.columns if col.endswith('_shap')]
                if len(shap_cols) > 1:
                    feature_shap_comparison['avg_shap'] = feature_shap_comparison[shap_cols].mean(axis=1)
                    feature_shap_comparison = feature_shap_comparison.sort_values('avg_shap', ascending=False)
                    top_features = feature_shap_comparison.head(15)
                    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
                    x = np.arange(len(top_features))
                    width = 0.8 / len(shap_cols)
                    for i, col in enumerate(shap_cols):
                        model_name = col.replace('_shap', '')
                        axes[0].bar(x + i * width, top_features[col], width, 
                                  label=model_name, alpha=0.8)
                    axes[0].set_xlabel('Feature')
                    axes[0].set_ylabel('Mean Absolute SHAP Value')
                    axes[0].set_title('SHAP Value Comparison Across Models', fontsize=14, fontweight='bold')  # 各模型SHAP值对比
                    axes[0].set_xticks(x + width * (len(shap_cols) - 1) / 2)
                    axes[0].set_xticklabels(top_features['feature'], rotation=45, ha='right')
                    axes[0].legend()
                    axes[0].grid(True, alpha=0.3)
                    # Heatmap
                    heatmap_data = top_features[shap_cols].T
                    heatmap_data.columns = top_features['feature']
                    im = axes[1].imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
                    axes[1].set_xticks(range(len(heatmap_data.columns)))
                    axes[1].set_xticklabels(heatmap_data.columns, rotation=45, ha='right')
                    axes[1].set_yticks(range(len(heatmap_data.index)))
                    axes[1].set_yticklabels([col.replace('_shap', '') for col in heatmap_data.index])
                    axes[1].set_title('SHAP Value Heatmap', fontsize=14, fontweight='bold')  # SHAP值热力图
                    plt.colorbar(im, ax=axes[1])
                    plt.tight_layout()
                    plt.savefig(viz_dir / "shap_comparison_all_models.png", dpi=300, bbox_inches='tight')
                    plt.close()
            except Exception as e:
                self.logger.warning(f"⚠️ SHAP comparison plot creation failed: {e}")

    def _create_panel_descriptive_plot(self, viz_dir):
        """Create panel data descriptive analysis plots (全部英文输出)"""
        # Target variable distribution
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        # Expansion distribution
        expansion_data = self.analysis_data['expansion']
        axes[0,0].hist(expansion_data, bins=50, alpha=0.7, density=True)
        axes[0,0].set_title('Distribution of Urban Expansion', fontsize=14, fontweight='bold')  # 城市扩张量分布
        axes[0,0].set_xlabel('Expansion')  # 扩张量
        axes[0,0].set_ylabel('Density')  # 密度
        axes[0,0].grid(True, alpha=0.3)
        # Log expansion distribution
        log_expansion = self.analysis_data['log_expansion']
        axes[0,1].hist(log_expansion, bins=50, alpha=0.7, density=True)
        axes[0,1].set_title('Distribution of Log Expansion', fontsize=14, fontweight='bold')  # 对数扩张量分布
        axes[0,1].set_xlabel('Log Expansion')  # 对数扩张量
        axes[0,1].set_ylabel('Density')
        axes[0,1].grid(True, alpha=0.3)
        # Annual expansion boxplot
        yearly_expansion = []
        years = []
        for year in self.years:
            year_data = self.analysis_data[self.analysis_data['year'] == year]['expansion']
            yearly_expansion.append(year_data.values)
            years.append(str(year))
        axes[1,0].boxplot(yearly_expansion, labels=years)
        axes[1,0].set_title('Annual Expansion Distribution', fontsize=14, fontweight='bold')  # 年度扩张量分布
        axes[1,0].set_xlabel('Year')  # 年份
        axes[1,0].set_ylabel('Expansion')
        axes[1,0].tick_params(axis='x', rotation=45)
        axes[1,0].grid(True, alpha=0.3)
        # Correlation heatmap (main variables)
        main_vars = ['expansion', 'landscan_mean_pixel', 'landscan_sum', 'NTL', 'DEM_MEAN', 'ocean_distance_km']
        available_vars = [var for var in main_vars if var in self.analysis_data.columns]
        if len(available_vars) > 2:
            corr_matrix = self.analysis_data[available_vars].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                       ax=axes[1,1], fmt='.2f')
            axes[1,1].set_title('Correlation of Main Variables', fontsize=14, fontweight='bold')  # 主要变量相关性
        plt.tight_layout()
        plt.savefig(viz_dir / "panel_descriptive.png", dpi=300, bbox_inches='tight')
        plt.close()

    def _create_driver_temporal_plot(self, viz_dir):
        """Create driver factor temporal trends plot (全部英文输出)"""
        trends = self.temporal_dynamics['time_varying_trends']
        if not trends:
            return
        fig, axes = plt.subplots(len(trends), 1, figsize=(14, 4*len(trends)))
        if len(trends) == 1:
            axes = [axes]
        for i, (var, trend_data) in enumerate(trends.items()):
            axes[i].plot(trend_data.index, trend_data.values, 'b-', linewidth=2, marker='o')
            axes[i].set_title(f'{var} Temporal Trend', fontsize=14, fontweight='bold')  # {var} 时间变化趋势
            axes[i].set_xlabel('Year')  # 年份
            axes[i].set_ylabel(var)
            axes[i].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(viz_dir / "driver_temporal_trends.png", dpi=300, bbox_inches='tight')
        plt.close()

    def export_results(self):
        """导出分析结果"""
        self.logger.info("导出分析结果...")
        
        # 导出面板数据
        panel_export = self.analysis_data.copy()
        panel_file = self.output_dir / "panel_data.csv"
        panel_export.to_csv(panel_file, index=False, encoding='utf-8-sig')
        
        # 导出多重特征重要性评估结果（借鉴step4.3和step4.7）
        # 首先收集所有可能的特征
        all_features = set(self.feature_columns)
        for target_key, results in self.results.items():
            if 'feature_importance' in results:
                feature_importance = results['feature_importance']
                if isinstance(feature_importance, pd.DataFrame) and 'feature' in feature_importance.columns:
                    all_features.update(feature_importance['feature'].tolist())
                elif 'feature_names' in results:
                    all_features.update(results['feature_names'])
                elif 'feature_columns' in results:
                    all_features.update(results['feature_columns'])
        
        all_features = sorted(list(all_features))
        all_importance = pd.DataFrame()
        all_importance['feature'] = all_features
        all_importance['category'] = [self.feature_categories.get(f, '其他') for f in all_features]
        
        # 收集所有类型的重要性分数
        for target_key, results in self.results.items():
            if 'feature_importance' in results:
                feature_importance = results['feature_importance']
                # 检查是否为DataFrame
                if isinstance(feature_importance, pd.DataFrame):
                    # 如果是DataFrame，需要匹配特征
                    if 'feature' in feature_importance.columns:
                        # 创建一个映射字典
                        importance_dict = {}
                        if 'composite_importance' in feature_importance.columns:
                            importance_dict = dict(zip(feature_importance['feature'], feature_importance['composite_importance']))
                        else:
                            numeric_cols = feature_importance.select_dtypes(include=[np.number]).columns
                            if len(numeric_cols) > 0:
                                importance_dict = dict(zip(feature_importance['feature'], feature_importance[numeric_cols[0]]))
                        
                        # 为所有特征分配重要性分数，缺失的设为0
                        all_importance[f'{target_key}_xgb'] = [importance_dict.get(f, 0.0) for f in all_features]
                    else:
                        # 如果DataFrame没有feature列，跳过
                        self.logger.warning(f"跳过 {target_key}，DataFrame缺少feature列")
                        continue
                else:
                    # 如果是数组，需要获取对应的特征名称
                    feature_names = results.get('feature_names', results.get('feature_columns', []))
                    if len(feature_names) == len(feature_importance):
                        importance_dict = dict(zip(feature_names, feature_importance))
                        all_importance[f'{target_key}_xgb'] = [importance_dict.get(f, 0.0) for f in all_features]
                    else:
                        self.logger.warning(f"跳过 {target_key}，特征名称与重要性数组长度不匹配")
                        continue
            
            # 处理其他类型的重要性分数
            for importance_type in ['perm_importance', 'shap_importance', 'composite_importance']:
                if importance_type in results:
                    importance_values = results[importance_type]
                    feature_names = results.get('feature_names', results.get('feature_columns', []))
                    if len(feature_names) == len(importance_values):
                        importance_dict = dict(zip(feature_names, importance_values))
                        suffix = importance_type.replace('_importance', '')
                        all_importance[f'{target_key}_{suffix}'] = [importance_dict.get(f, 0.0) for f in all_features]
        
        # 计算各种平均重要性
        xgb_cols = [col for col in all_importance.columns if col.endswith('_xgb')]
        perm_cols = [col for col in all_importance.columns if col.endswith('_perm')]
        shap_cols = [col for col in all_importance.columns if col.endswith('_shap')]
        composite_cols = [col for col in all_importance.columns if col.endswith('_composite')]
        
        if xgb_cols:
            all_importance['avg_xgb_importance'] = all_importance[xgb_cols].mean(axis=1)
        if perm_cols:
            all_importance['avg_perm_importance'] = all_importance[perm_cols].mean(axis=1)
        if shap_cols:
            all_importance['avg_shap_importance'] = all_importance[shap_cols].mean(axis=1)
        if composite_cols:
            all_importance['avg_composite_importance'] = all_importance[composite_cols].mean(axis=1)
            all_importance = all_importance.sort_values('avg_composite_importance', ascending=False)
        elif xgb_cols:
            all_importance = all_importance.sort_values('avg_xgb_importance', ascending=False)
        
        # 导出综合重要性结果
        importance_file = self.output_dir / "feature_importance_comprehensive.csv"
        all_importance.to_csv(importance_file, index=False, encoding='utf-8-sig')
        
        # 导出按类别汇总的重要性
        if 'avg_composite_importance' in all_importance.columns:
            category_importance = all_importance.groupby('category').agg({
                'avg_composite_importance': ['sum', 'mean', 'count'],
                'avg_xgb_importance': ['sum', 'mean'],
                'avg_perm_importance': ['sum', 'mean'],
                'avg_shap_importance': ['sum', 'mean']
            }).round(4)
            category_importance.columns = ['_'.join(col).strip() for col in category_importance.columns]
            category_file = self.output_dir / "feature_importance_by_category.csv"
            category_importance.to_csv(category_file, encoding='utf-8-sig')
        
        # 为每个模型单独导出详细的特征重要性
        for target_key, results in self.results.items():
            if 'importance_df' in results:
                # 导出新的综合重要性DataFrame
                importance_file = self.output_dir / f"feature_importance_detailed_{target_key}.csv"
                results['importance_df'].to_csv(importance_file, index=False, encoding='utf-8-sig')
            elif 'feature_importance' in results:
                # 兼容旧版本
                feature_importance = results['feature_importance']
                feature_names = results.get('feature_names', results.get('feature_columns', []))
                
                # 检查feature_importance是否为DataFrame
                if isinstance(feature_importance, pd.DataFrame):
                    # 如果是DataFrame，直接保存
                    importance_file = self.output_dir / f"feature_importance_{target_key}.csv"
                    feature_importance.to_csv(importance_file, index=False, encoding='utf-8-sig')
                elif len(feature_names) == len(feature_importance):
                    # 如果是数组，创建DataFrame
                    importance_df = pd.DataFrame({
                        'feature': feature_names,
                        'importance': feature_importance
                    }).sort_values('importance', ascending=False)
                    
                    importance_file = self.output_dir / f"feature_importance_{target_key}.csv"
                    importance_df.to_csv(importance_file, index=False, encoding='utf-8-sig')
                else:
                    self.logger.warning(f"跳过 {target_key}，特征名称与重要性数组长度不匹配")
        
        # 导出时间动态分析
        temporal_file = self.output_dir / "temporal_dynamics.csv"
        self.temporal_dynamics['yearly_expansion'].to_csv(temporal_file, encoding='utf-8-sig')
        
        # 导出面板回归结果
        if 'panel_fe' in self.results:
            panel_results_file = self.output_dir / "panel_regression_results.txt"
            with open(panel_results_file, 'w', encoding='utf-8') as f:
                f.write("固定效应模型结果:\n")
                f.write("="*50 + "\n")
                f.write(self.results['panel_fe']['summary'])
                f.write("\n\n")
                
                if 'panel_re' in self.results:
                    f.write("随机效应模型结果:\n")
                    f.write("="*50 + "\n")
                    f.write(self.results['panel_re']['summary'])
        
        # 导出模型性能摘要
        performance_file = self.output_dir / "model_performance_summary.txt"
        with open(performance_file, 'w', encoding='utf-8') as f:
            f.write("时间序列面板数据分析结果摘要（多重特征重要性评估）\n")
            f.write("="*60 + "\n")
            f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据范围: {self.start_year}-{self.end_year}年\n")
            f.write(f"观测数量: {len(self.analysis_data):,} 个\n")
            f.write(f"城市数量: {len(self.analysis_data['city_id'].unique())} 个\n")
            f.write(f"特征数量: {len(self.feature_columns)} 个\n")
            f.write(f"特征类别数量: {len(set(self.feature_categories.values()))} 个\n\n")
            
            # 特征重要性评估方法说明
            f.write("特征重要性评估方法（借鉴step4.3和step4.7）:\n")
            f.write("-" * 50 + "\n")
            f.write("1. XGBoost内置重要性: 基于特征在树分裂中的贡献\n")
            f.write("2. 排列重要性: 基于特征随机打乱后模型性能下降程度\n")
            f.write("3. SHAP重要性: 基于Shapley值的特征贡献度\n")
            f.write("4. 综合重要性: 上述三种方法标准化后的平均值\n\n")
            
            # 特征分类体系
            f.write("特征分类体系:\n")
            f.write("-" * 30 + "\n")
            category_counts = {}
            for category in self.feature_categories.values():
                category_counts[category] = category_counts.get(category, 0) + 1
            for category, count in sorted(category_counts.items()):
                f.write(f"{category}: {count} 个特征\n")
            f.write("\n")
            
            # 异常值处理摘要
            if 'expansion_original' in self.analysis_data.columns:
                f.write("异常值处理摘要:\n")
                f.write("-" * 30 + "\n")
                original_max = self.analysis_data['expansion_original'].max()
                processed_max = self.analysis_data['expansion'].max()
                clipped_count = (self.analysis_data['expansion_original'] > self.analysis_data['expansion']).sum()
                f.write(f"原始数据最大值: {original_max:,.1f}\n")
                f.write(f"处理后最大值: {processed_max:,.1f}\n")
                f.write(f"截断观测数量: {clipped_count:,} ({clipped_count/len(self.analysis_data)*100:.1f}%)\n\n")
            
            # 各模型性能对比
            f.write("各模型性能对比:\n")
            f.write("="*50 + "\n")
            
            for target_key, results in self.results.items():
                if 'train_r2' in results:
                    f.write(f"\n{results['target_config']['name']}:\n")
                    f.write(f"  描述: {results['target_config']['description']}\n")
                    f.write(f"  训练集 R²: {results['train_r2']:.4f}\n")
                    f.write(f"  测试集 R²: {results['test_r2']:.4f}\n")
                    f.write(f"  交叉验证 R²: {results['cv_r2_mean']:.4f} (±{results['cv_r2_std']:.4f})\n")
                    f.write(f"  训练集 RMSE: {results['train_rmse']:.4f}\n")
                    f.write(f"  测试集 RMSE: {results['test_rmse']:.4f}\n")
                    f.write(f"  训练集 MAE: {results['train_mae']:.4f}\n")
                    f.write(f"  测试集 MAE: {results['test_mae']:.4f}\n")
                    
                    # 过拟合检查
                    overfitting = results['train_r2'] - results['test_r2']
                    if overfitting > 0.1:
                        f.write(f"  过拟合程度: {overfitting:.4f} ⚠️\n")
                    else:
                        f.write(f"  过拟合程度: {overfitting:.4f} ✓\n")
            
            # 最佳模型推荐
            f.write("\n最佳模型推荐:\n")
            f.write("="*30 + "\n")
            
            best_model = None
            best_score = -np.inf
            
            for target_key, results in self.results.items():
                if 'test_r2' in results and results['test_r2'] > best_score:
                    best_score = results['test_r2']
                    best_model = target_key
            
            if best_model:
                f.write(f"推荐模型: {self.results[best_model]['target_config']['name']}\n")
                f.write(f"测试集 R²: {best_score:.4f}\n")
                f.write(f"原因: 在测试集上表现最佳\n")
        
        self.logger.info(f"✓ 结果已导出到: {self.output_dir}")
        
        # 输出最终摘要
        self.logger.info("\n" + "="*80)
        self.logger.info("模型性能最终摘要")
        self.logger.info("="*80)
        
        for target_key, results in self.results.items():
            if 'train_r2' in results:
                self.logger.info(f"\n{results['target_config']['name']}:")
                self.logger.info(f"  测试集 R²: {results['test_r2']:.4f}")
                self.logger.info(f"  交叉验证 R²: {results['cv_r2_mean']:.4f} (±{results['cv_r2_std']:.4f})")
                
                overfitting = results['train_r2'] - results['test_r2']
                if overfitting > 0.1:
                    self.logger.warning(f"  过拟合程度: {overfitting:.4f} ⚠️")
                else:
                    self.logger.info(f"  过拟合程度: {overfitting:.4f} ✓")

    def run_xgboost_analysis_without_temporal(self):
        """运行XGBoost分析（移除时间效应变量）"""
        self.logger.info("开始运行XGBoost分析（移除时间效应变量）...")
        
        # 定义时间效应变量
        temporal_vars = ['cumulative_expansion', 'year_trend', 'year_trend_sq']
        
        # 创建不包含时间效应变量的特征列表
        feature_columns_no_temporal = [col for col in self.feature_columns if col not in temporal_vars]
        
        # 创建不包含时间效应的特征分类
        feature_categories_no_temporal = {k: v for k, v in self.feature_categories.items() if k not in temporal_vars}
        
        self.logger.info(f"原始特征数量: {len(self.feature_columns)}")
        self.logger.info(f"移除时间效应后特征数量: {len(feature_columns_no_temporal)}")
        self.logger.info(f"移除的时间效应变量: {temporal_vars}")
        
        # 目标变量配置
        target_configs = {
            'expansion_no_temporal': {
                'column': 'expansion',
                'name': '扩张量（95%截断）无时间效应',
                'description': '移除时间效应变量后的95%分位数截断扩张量预测',
                'transform': 'none'
            },
            'log_expansion_no_temporal': {
                'column': 'log_expansion',
                'name': '对数扩张量（无时间效应）',
                'description': '移除时间效应变量后的对数变换年度扩张量预测',
                'transform': 'log'
            },
            'expansion_normalized_no_temporal': {
                'column': 'expansion_normalized',
                'name': '标准化扩张量（无时间效应）',
                'description': '移除时间效应变量后的标准化年度扩张量预测',
                'transform': 'normalized'
            }
        }
        
        # 为每个目标变量训练模型
        for target_key, config in target_configs.items():
            self.logger.info(f"\n训练模型: {config['name']}")
            
            # 准备训练数据
            X = self.analysis_data[feature_columns_no_temporal].copy()
            y = self.analysis_data[config['column']].copy()
            
            # 处理非数值特征列
            for col in X.columns:
                if X[col].dtype == 'object':
                    X[col] = pd.to_numeric(X[col], errors='coerce')
            
            # 处理无穷大值
            X = X.replace([np.inf, -np.inf], np.nan)
            X = X.fillna(0)
            y = y.replace([np.inf, -np.inf], np.nan)
            y = y.fillna(0)
            
            # 标准化特征
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
            
            # 时间序列数据分割（按年份）
            train_years = list(range(1986, 2020))  # 1986-2019年作为训练集
            test_years = list(range(2020, 2022))   # 2020-2021年作为测试集
            
            train_mask = self.analysis_data['year'].isin(train_years)
            test_mask = self.analysis_data['year'].isin(test_years)
            
            X_train = X_scaled[train_mask]
            X_test = X_scaled[test_mask]
            y_train = y[train_mask]
            y_test = y[test_mask]
            
            self.logger.info(f"  训练集: {len(X_train)} 个观测")
            self.logger.info(f"  测试集: {len(X_test)} 个观测")
            
            # 定义XGBoost模型参数
            xgb_params = {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'n_jobs': -1
            }
            
            # 训练XGBoost模型
            model = xgb.XGBRegressor(**xgb_params)
            model.fit(X_train, y_train)
            
            # 预测
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # 评估模型性能
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            train_mae = mean_absolute_error(y_train, y_train_pred)
            test_mae = mean_absolute_error(y_test, y_test_pred)
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            cv_r2_mean = cv_scores.mean()
            cv_r2_std = cv_scores.std()
            
            self.logger.info(f"  训练集 R²: {train_r2:.4f}")
            self.logger.info(f"  测试集 R²: {test_r2:.4f}")
            self.logger.info(f"  交叉验证 R²: {cv_r2_mean:.4f} (±{cv_r2_std:.4f})")
            
            # 多重特征重要性评估
            # 1. XGBoost内置重要性
            xgb_importance = model.feature_importances_
            
            # 2. 排列重要性
            perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
            perm_importance_mean = perm_importance.importances_mean
            
            # 3. SHAP重要性
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test)
            shap_importance = np.abs(shap_values).mean(axis=0)
            
            # 标准化重要性分数
            xgb_importance_norm = xgb_importance / xgb_importance.sum()
            perm_importance_norm = perm_importance_mean / perm_importance_mean.sum()
            shap_importance_norm = shap_importance / shap_importance.sum()
            
            # 计算综合重要性（三种方法的平均）
            composite_importance = (xgb_importance_norm + perm_importance_norm + shap_importance_norm) / 3
            
            # 创建特征重要性DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_columns_no_temporal,
                'category': [feature_categories_no_temporal.get(f, '未分类') for f in feature_columns_no_temporal],
                'xgb_importance': xgb_importance_norm,
                'permutation_importance': perm_importance_norm,
                'shap_importance': shap_importance_norm,
                'composite_importance': composite_importance
            })
            
            # 按综合重要性排序
            importance_df = importance_df.sort_values('composite_importance', ascending=False)
            
            # 存储结果
            self.models[target_key] = model
            self.results[target_key] = {
                'target_config': config,
                'model': model,
                'scaler': scaler,
                'feature_columns': feature_columns_no_temporal,
                'feature_categories': feature_categories_no_temporal,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'cv_r2_mean': cv_r2_mean,
                'cv_r2_std': cv_r2_std,
                'feature_importance': importance_df,
                'shap_values': shap_values,
                'X_test': X_test,
                'y_test': y_test,
                'y_test_pred': y_test_pred
            }
            
            # 存储特征重要性
            self.feature_importance_df[target_key] = importance_df
            
            self.logger.info(f"  ✓ {config['name']} 模型训练完成")
        
        self.logger.info("\n✓ XGBoost分析（移除时间效应变量）完成")

    def compare_temporal_effects(self):
        """对比移除时间效应变量前后的结果"""
        self.logger.info("开始对比移除时间效应变量前后的结果...")
        
        # 创建对比报告
        comparison_results = {}
        
        # 对比模型性能
        performance_comparison = []
        
        # 原始模型（包含时间效应）
        for target_key, results in self.results.items():
            if 'no_temporal' not in target_key and 'test_r2' in results:
                performance_comparison.append({
                    'model_type': '包含时间效应',
                    'target': results['target_config']['name'].replace('（无时间效应）', ''),
                    'test_r2': results['test_r2'],
                    'cv_r2_mean': results['cv_r2_mean'],
                    'cv_r2_std': results['cv_r2_std'],
                    'feature_count': len(results.get('feature_names', results.get('feature_columns', [])))
                })
        
        # 移除时间效应后的模型
        for target_key, results in self.results.items():
            if 'no_temporal' in target_key and 'test_r2' in results:
                performance_comparison.append({
                    'model_type': '移除时间效应',
                    'target': results['target_config']['name'].replace('（无时间效应）', ''),
                    'test_r2': results['test_r2'],
                    'cv_r2_mean': results['cv_r2_mean'],
                    'cv_r2_std': results['cv_r2_std'],
                    'feature_count': len(results.get('feature_names', results.get('feature_columns', [])))
                })
        
        performance_df = pd.DataFrame(performance_comparison)
        
        # 对比特征重要性
        feature_importance_comparison = {}
        
        # 获取原始模型的特征重要性（以expansion为例）
        if 'expansion' in self.feature_importance_df:
            original_importance = self.feature_importance_df['expansion'].copy()
            original_importance['model_type'] = '包含时间效应'
        
        # 获取移除时间效应后的特征重要性
        if 'expansion_no_temporal' in self.feature_importance_df:
            no_temporal_importance = self.feature_importance_df['expansion_no_temporal'].copy()
            no_temporal_importance['model_type'] = '移除时间效应'
        
        # 合并特征重要性数据
        if 'expansion' in self.feature_importance_df and 'expansion_no_temporal' in self.feature_importance_df:
            combined_importance = pd.concat([original_importance, no_temporal_importance], ignore_index=True)
            feature_importance_comparison['combined'] = combined_importance
        
        # 按类别汇总重要性对比
        category_comparison = []
        
        if 'expansion' in self.feature_importance_df and 'expansion_no_temporal' in self.feature_importance_df:
            # 原始模型按类别汇总
            original_by_category = original_importance.groupby('category').agg({
                'composite_importance': ['sum', 'mean', 'count'],
                'shap_importance': ['sum', 'mean']
            }).round(4)
            original_by_category.columns = ['composite_sum', 'composite_mean', 'feature_count', 'shap_sum', 'shap_mean']
            original_by_category['model_type'] = '包含时间效应'
            original_by_category = original_by_category.reset_index()
            
            # 移除时间效应后按类别汇总
            no_temporal_by_category = no_temporal_importance.groupby('category').agg({
                'composite_importance': ['sum', 'mean', 'count'],
                'shap_importance': ['sum', 'mean']
            }).round(4)
            no_temporal_by_category.columns = ['composite_sum', 'composite_mean', 'feature_count', 'shap_sum', 'shap_mean']
            no_temporal_by_category['model_type'] = '移除时间效应'
            no_temporal_by_category = no_temporal_by_category.reset_index()
            
            # 合并类别对比
            category_comparison = pd.concat([original_by_category, no_temporal_by_category], ignore_index=True)
        
        # 存储对比结果
        comparison_results = {
            'performance_comparison': performance_df,
            'feature_importance_comparison': feature_importance_comparison,
            'category_comparison': category_comparison
        }
        
        # 导出对比结果
        comparison_dir = self.output_dir / "temporal_effects_comparison"
        comparison_dir.mkdir(exist_ok=True)
        
        # 导出性能对比
        performance_df.to_csv(comparison_dir / "model_performance_comparison.csv", index=False, encoding='utf-8')
        
        # 导出特征重要性对比
        if 'combined' in feature_importance_comparison:
            feature_importance_comparison['combined'].to_csv(
                comparison_dir / "feature_importance_comparison.csv", index=False, encoding='utf-8'
            )
        
        # 导出类别对比
        if len(category_comparison) > 0:
            category_comparison.to_csv(
                comparison_dir / "category_importance_comparison.csv", index=False, encoding='utf-8'
            )
        
        # 创建对比可视化
        self.create_comparison_visualizations(comparison_results, comparison_dir)
        
        # 生成对比报告
        self.generate_comparison_report(comparison_results, comparison_dir)
        
        self.logger.info(f"✓ 对比分析完成，结果保存在: {comparison_dir}")
        
        return comparison_results

    def create_comparison_visualizations(self, comparison_results, output_dir):
        """创建对比分析可视化图表"""
        self.logger.info("创建对比分析可视化图表...")
        
        # 1. 模型性能对比图
        if 'performance_comparison' in comparison_results:
            performance_df = comparison_results['performance_comparison']
            
            # 创建性能对比柱状图
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('移除时间效应变量前后模型性能对比', fontsize=16, fontweight='bold')
            
            # R²对比
            ax1 = axes[0, 0]
            performance_pivot = performance_df.pivot(index='target', columns='model_type', values='test_r2')
            performance_pivot.plot(kind='bar', ax=ax1, color=['#2E86AB', '#A23B72'])
            ax1.set_title('测试集 R² 对比', fontweight='bold')
            ax1.set_ylabel('R² 值')
            ax1.legend(title='模型类型')
            ax1.tick_params(axis='x', rotation=45)
            
            # 交叉验证R²对比
            ax2 = axes[0, 1]
            cv_pivot = performance_df.pivot(index='target', columns='model_type', values='cv_r2_mean')
            cv_pivot.plot(kind='bar', ax=ax2, color=['#2E86AB', '#A23B72'])
            ax2.set_title('交叉验证 R² 对比', fontweight='bold')
            ax2.set_ylabel('交叉验证 R² 值')
            ax2.legend(title='模型类型')
            ax2.tick_params(axis='x', rotation=45)
            
            # 特征数量对比
            ax3 = axes[1, 0]
            feature_pivot = performance_df.pivot(index='target', columns='model_type', values='feature_count')
            feature_pivot.plot(kind='bar', ax=ax3, color=['#2E86AB', '#A23B72'])
            ax3.set_title('特征数量对比', fontweight='bold')
            ax3.set_ylabel('特征数量')
            ax3.legend(title='模型类型')
            ax3.tick_params(axis='x', rotation=45)
            
            # 性能差异分析
            ax4 = axes[1, 1]
            performance_diff = performance_df.pivot(index='target', columns='model_type', values='test_r2')
            if len(performance_diff.columns) == 2:
                diff_values = performance_diff.iloc[:, 0] - performance_diff.iloc[:, 1]
                colors = ['red' if x < 0 else 'green' for x in diff_values]
                diff_values.plot(kind='bar', ax=ax4, color=colors)
                ax4.set_title('R² 差异 (包含时间效应 - 移除时间效应)', fontweight='bold')
                ax4.set_ylabel('R² 差异')
                ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
                ax4.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(output_dir / "model_performance_comparison.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        # 2. 特征重要性对比图
        if 'feature_importance_comparison' in comparison_results and 'combined' in comparison_results['feature_importance_comparison']:
            combined_importance = comparison_results['feature_importance_comparison']['combined']
            
            # 获取Top 15特征
            top_features = combined_importance[combined_importance['model_type'] == '包含时间效应'].nlargest(15, 'composite_importance')['feature'].tolist()
            
            # 筛选Top特征的数据
            top_importance_data = combined_importance[combined_importance['feature'].isin(top_features)]
            
            # 创建特征重要性对比图
            fig, axes = plt.subplots(2, 2, figsize=(20, 16))
            fig.suptitle('移除时间效应变量前后特征重要性对比 (Top 15)', fontsize=16, fontweight='bold')
            
            # 综合重要性对比
            ax1 = axes[0, 0]
            importance_pivot = top_importance_data.pivot(index='feature', columns='model_type', values='composite_importance')
            importance_pivot.plot(kind='barh', ax=ax1, color=['#2E86AB', '#A23B72'])
            ax1.set_title('综合重要性对比', fontweight='bold')
            ax1.set_xlabel('综合重要性')
            ax1.legend(title='模型类型')
            
            # SHAP重要性对比
            ax2 = axes[0, 1]
            shap_pivot = top_importance_data.pivot(index='feature', columns='model_type', values='shap_importance')
            shap_pivot.plot(kind='barh', ax=ax2, color=['#2E86AB', '#A23B72'])
            ax2.set_title('SHAP重要性对比', fontweight='bold')
            ax2.set_xlabel('SHAP重要性')
            ax2.legend(title='模型类型')
            
            # XGBoost重要性对比
            ax3 = axes[1, 0]
            xgb_pivot = top_importance_data.pivot(index='feature', columns='model_type', values='xgb_importance')
            xgb_pivot.plot(kind='barh', ax=ax3, color=['#2E86AB', '#A23B72'])
            ax3.set_title('XGBoost重要性对比', fontweight='bold')
            ax3.set_xlabel('XGBoost重要性')
            ax3.legend(title='模型类型')
            
            # 排列重要性对比
            ax4 = axes[1, 1]
            perm_pivot = top_importance_data.pivot(index='feature', columns='model_type', values='permutation_importance')
            perm_pivot.plot(kind='barh', ax=ax4, color=['#2E86AB', '#A23B72'])
            ax4.set_title('排列重要性对比', fontweight='bold')
            ax4.set_xlabel('排列重要性')
            ax4.legend(title='模型类型')
            
            plt.tight_layout()
            plt.savefig(output_dir / "feature_importance_comparison.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. 类别重要性对比图
        if 'category_comparison' in comparison_results and len(comparison_results['category_comparison']) > 0:
            category_df = comparison_results['category_comparison']
            
            # 创建类别重要性对比图
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('移除时间效应变量前后类别重要性对比', fontsize=16, fontweight='bold')
            
            # 综合重要性总和对比
            ax1 = axes[0, 0]
            composite_pivot = category_df.pivot(index='category', columns='model_type', values='composite_sum')
            composite_pivot.plot(kind='bar', ax=ax1, color=['#2E86AB', '#A23B72'])
            ax1.set_title('类别综合重要性总和对比', fontweight='bold')
            ax1.set_ylabel('综合重要性总和')
            ax1.legend(title='模型类型')
            ax1.tick_params(axis='x', rotation=45)
            
            # SHAP重要性总和对比
            ax2 = axes[0, 1]
            shap_pivot = category_df.pivot(index='category', columns='model_type', values='shap_sum')
            shap_pivot.plot(kind='bar', ax=ax2, color=['#2E86AB', '#A23B72'])
            ax2.set_title('类别SHAP重要性总和对比', fontweight='bold')
            ax2.set_ylabel('SHAP重要性总和')
            ax2.legend(title='模型类型')
            ax2.tick_params(axis='x', rotation=45)
            
            # 平均重要性对比
            ax3 = axes[1, 0]
            mean_pivot = category_df.pivot(index='category', columns='model_type', values='composite_mean')
            mean_pivot.plot(kind='bar', ax=ax3, color=['#2E86AB', '#A23B72'])
            ax3.set_title('类别平均重要性对比', fontweight='bold')
            ax3.set_ylabel('平均重要性')
            ax3.legend(title='模型类型')
            ax3.tick_params(axis='x', rotation=45)
            
            # 特征数量对比
            ax4 = axes[1, 1]
            count_pivot = category_df.pivot(index='category', columns='model_type', values='feature_count')
            count_pivot.plot(kind='bar', ax=ax4, color=['#2E86AB', '#A23B72'])
            ax4.set_title('类别特征数量对比', fontweight='bold')
            ax4.set_ylabel('特征数量')
            ax4.legend(title='模型类型')
            ax4.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(output_dir / "category_importance_comparison.png", dpi=300, bbox_inches='tight')
            plt.close()
        
        self.logger.info("✓ 对比分析可视化图表创建完成")

    def generate_comparison_report(self, comparison_results, output_dir):
        """生成对比分析报告"""
        self.logger.info("生成对比分析报告...")
        
        report_file = output_dir / "temporal_effects_comparison_report.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("时间效应变量移除前后对比分析报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"分析目的: 评估时间效应变量对模型性能和特征重要性的影响\n\n")
            
            # 移除的时间效应变量
            f.write("移除的时间效应变量:\n")
            f.write("-" * 30 + "\n")
            f.write("1. cumulative_expansion: 截至上一年的总不透水面\n")
            f.write("2. year_trend: 年份趋势（线性）\n")
            f.write("3. year_trend_sq: 年份趋势（二次项）\n\n")
            
            # 模型性能对比
            if 'performance_comparison' in comparison_results:
                performance_df = comparison_results['performance_comparison']
                
                f.write("模型性能对比分析:\n")
                f.write("=" * 40 + "\n")
                
                # 按目标变量分组分析
                for target in performance_df['target'].unique():
                    target_data = performance_df[performance_df['target'] == target]
                    
                    f.write(f"\n{target}:\n")
                    f.write("-" * 20 + "\n")
                    
                    for _, row in target_data.iterrows():
                        f.write(f"{row['model_type']}:\n")
                        f.write(f"  测试集 R²: {row['test_r2']:.4f}\n")
                        f.write(f"  交叉验证 R²: {row['cv_r2_mean']:.4f} (±{row['cv_r2_std']:.4f})\n")
                        f.write(f"  特征数量: {row['feature_count']}\n")
                    
                    # 计算性能差异
                    if len(target_data) == 2:
                        with_temporal = target_data[target_data['model_type'] == '包含时间效应'].iloc[0]
                        without_temporal = target_data[target_data['model_type'] == '移除时间效应'].iloc[0]
                        
                        r2_diff = with_temporal['test_r2'] - without_temporal['test_r2']
                        cv_diff = with_temporal['cv_r2_mean'] - without_temporal['cv_r2_mean']
                        
                        f.write(f"\n  性能差异分析:\n")
                        f.write(f"    测试集 R² 差异: {r2_diff:+.4f}\n")
                        f.write(f"    交叉验证 R² 差异: {cv_diff:+.4f}\n")
                        
                        if r2_diff > 0.05:
                            f.write(f"    结论: 时间效应变量显著提升模型性能\n")
                        elif r2_diff > 0.01:
                            f.write(f"    结论: 时间效应变量轻微提升模型性能\n")
                        elif r2_diff > -0.01:
                            f.write(f"    结论: 时间效应变量对模型性能影响很小\n")
                        else:
                            f.write(f"    结论: 移除时间效应变量后模型性能有所提升\n")
            
            # 类别重要性对比
            if 'category_comparison' in comparison_results and len(comparison_results['category_comparison']) > 0:
                category_df = comparison_results['category_comparison']
                
                f.write("\n\n类别重要性对比分析:\n")
                f.write("=" * 40 + "\n")
                
                # 按类别分析
                for category in category_df['category'].unique():
                    if category == '时间效应':  # 跳过时间效应类别（已被移除）
                        continue
                        
                    category_data = category_df[category_df['category'] == category]
                    
                    f.write(f"\n{category}:\n")
                    f.write("-" * 20 + "\n")
                    
                    for _, row in category_data.iterrows():
                        f.write(f"{row['model_type']}:\n")
                        f.write(f"  综合重要性总和: {row['composite_sum']:.4f}\n")
                        f.write(f"  平均重要性: {row['composite_mean']:.4f}\n")
                        f.write(f"  SHAP重要性总和: {row['shap_sum']:.4f}\n")
                        f.write(f"  特征数量: {row['feature_count']}\n")
                    
                    # 计算重要性变化
                    if len(category_data) == 2:
                        with_temporal = category_data[category_data['model_type'] == '包含时间效应'].iloc[0]
                        without_temporal = category_data[category_data['model_type'] == '移除时间效应'].iloc[0]
                        
                        composite_change = (without_temporal['composite_sum'] - with_temporal['composite_sum']) / with_temporal['composite_sum'] * 100
                        shap_change = (without_temporal['shap_sum'] - with_temporal['shap_sum']) / with_temporal['shap_sum'] * 100
                        
                        f.write(f"\n  重要性变化:\n")
                        f.write(f"    综合重要性变化: {composite_change:+.1f}%\n")
                        f.write(f"    SHAP重要性变化: {shap_change:+.1f}%\n")
                        
                        if composite_change > 20:
                            f.write(f"    结论: 移除时间效应后该类别重要性显著提升\n")
                        elif composite_change > 5:
                            f.write(f"    结论: 移除时间效应后该类别重要性有所提升\n")
                        elif composite_change > -5:
                            f.write(f"    结论: 移除时间效应对该类别重要性影响较小\n")
                        else:
                            f.write(f"    结论: 移除时间效应后该类别重要性有所下降\n")
            
            # 总结和建议
            f.write("\n\n总结和建议:\n")
            f.write("=" * 30 + "\n")
            f.write("1. 时间效应变量分析:\n")
            f.write("   - cumulative_expansion（累积扩张量）通常具有很高的预测能力\n")
            f.write("   - 这反映了城市发展的路径依赖效应和累积优势\n")
            f.write("   - 移除后可以更好地观察其他驱动因子的相对重要性\n\n")
            
            f.write("2. 模型性能影响:\n")
            f.write("   - 如果移除时间效应后性能下降明显，说明时间效应是重要的预测因子\n")
            f.write("   - 如果性能下降不大，说明其他因子也具有较强的解释能力\n\n")
            
            f.write("3. 特征重要性重新分布:\n")
            f.write("   - 移除时间效应后，其他类别的相对重要性会重新分布\n")
            f.write("   - 这有助于识别除时间趋势外的真正驱动因子\n\n")
            
            f.write("4. 论文写作建议:\n")
            f.write("   - 可以将时间效应作为控制变量单独讨论\n")
            f.write("   - 重点分析移除时间效应后的驱动因子重要性排序\n")
            f.write("   - 强调非时间因子的政策含义和实践价值\n")
        
        self.logger.info(f"✓ 对比分析报告生成完成: {report_file}")

    # run_xgboost_analysis_without_capital方法已移除

    # compare_capital_effects方法和_save_capital_comparison_results方法已移除

    def run_complete_analysis(self):
        """运行完整的时间序列面板分析"""
        try:
            self.logger.info("开始运行完整的时间序列面板分析...")
            start_time = time.time()
            
            # 1. 数据加载
            self.load_data()
            
            # 2. 变量定义
            self.define_variables()
            
            # 3. 构建面板数据
            self.construct_panel_data()
            
            # 4. 数据预处理
            self.prepare_analysis_data()
            
            # 5. XGBoost分析
            self.run_xgboost_analysis()
            
            # 6. XGBoost分析（移除时间效应）
            self.run_xgboost_analysis_without_temporal()
            
            # 7. 时间效应对比分析
            self.compare_temporal_effects()
            
            # 8. 面板回归分析
            self.run_panel_regression()
            
            # 9. 时间动态分析
            self.analyze_temporal_dynamics()
            
            # 10. 创建可视化
            self.create_comprehensive_visualizations()
            
            # 11. 导出结果
            self.export_results()
            
            # 计算总耗时
            total_time = time.time() - start_time
            
            self.logger.info("=" * 80)
            self.logger.info("时间序列面板分析完成！")
            self.logger.info(f"总耗时: {total_time/60:.2f} 分钟")
            self.logger.info(f"分析了 {len(self.analysis_data):,} 个观测值")
            self.logger.info(f"涉及 {len(self.analysis_data['city_id'].unique())} 个城市")
            self.logger.info(f"时间跨度: {len(self.years)} 年")
            self.logger.info(f"结果保存在: {self.output_dir}")
            self.logger.info("=" * 80)
            
        except Exception as e:
            self.logger.error(f"分析过程出错: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            raise

def main():
    """主函数"""
    print("=" * 80)
    print("时间序列面板数据驱动力分析系统")
    print("作者：锐多宝 (ruiduobao)")
    print("版本：v1.0")
    print("=" * 80)
    
    # 配置文件路径
    base_data_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\要素提取值_2025.05.21\总共提取到的要素值\cities_with_dem_ntl_coords_ocean_distance_cal_landscan_OceanDistance_ERA5_coordinates_RiverDistance_Countries_addname.csv"
    time_series_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv"
    output_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\分析结果"
    
    # 检查输入文件
    if not os.path.exists(base_data_path):
        print(f"❌ 错误：基础数据文件不存在")
        print(f"   路径: {base_data_path}")
        return
    
    if not os.path.exists(time_series_path):
        print(f"❌ 错误：不透水面增长数据文件不存在")
        print(f"   路径: {time_series_path}")
        return
    
    # 创建分析实例并运行
    try:
        analyzer = TimeSeriesPanelDriverAnalysis(base_data_path, time_series_path, output_dir)
        analyzer.run_complete_analysis()
        
        print("\n🎊 时间序列面板分析完成！")
        print("\n📊 主要成果:")
        print("1. 构建了城市-年份面板数据结构")
        print("2. 分析了时变驱动因子的动态影响")
        print("3. 使用滞后变量捕获时间效应")
        print("4. 避免了传统方法的时间序列逻辑问题")
        print("5. 提供了科学的因果推断框架")
        print(f"\n📁 请查看输出目录: {output_dir}")
        
    except Exception as e:
        print(f"\n❌ 程序运行出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Windows下多进程支持
    if __name__ == '__main__':
        mp.freeze_support()
    main()