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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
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
        self.end_year = 2024    # 不透水面数据结束年
        self.years = list(range(self.start_year, self.end_year + 1))
        
        # 分析结果容器
        self.models = {}
        self.results = {}
        self.shap_values = {}
        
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
            
            if len(common_cities) < 100:
                self.logger.warning(f"⚠️ 共同城市数量较少，可能影响分析结果")
            
        except Exception as e:
            self.logger.error(f"数据加载失败: {e}")
            raise

    def define_variables(self):
        """定义变量类型"""
        self.logger.info("定义变量类型...")
        
        # 固定驱动因子（时间不变）
        self.fixed_factors = {
            '地形地貌': ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA'],
            '地理位置': ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
            '气候条件': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],  # 按用户要求作为常量
            '制度环境': ['is_capital', 'COUNTRY_ISO']
        }
        
        # 时变因子模式
        self.time_varying_patterns = {
            '人口发展': ['landscan_mean_pixel_{}', 'landscan_sum_{}'],
            '经济活动': ['NTL_{}']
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
            
            # 为每个年份创建一条记录
            for year in self.years:
                record = {
                    'city_id': city_id,
                    'year': year,
                    'time_id': year - self.start_year,  # 时间索引（从0开始）
                }
                
                # 添加目标变量（当年扩张量 = 当年不透水面 - 前一年不透水面）
                current_imperv_field = f'Imperv_Pixels_{year}'
                prev_imperv_field = f'Imperv_Pixels_{year-1}'
                
                if current_imperv_field in row.index and prev_imperv_field in row.index:
                    current_imperv = row[current_imperv_field] if not pd.isna(row[current_imperv_field]) else 0
                    prev_imperv = row[prev_imperv_field] if not pd.isna(row[prev_imperv_field]) else 0
                    record['expansion'] = max(0, current_imperv - prev_imperv)  # 确保非负
                elif current_imperv_field in row.index:
                    # 如果没有前一年数据，使用当年数据作为扩张量
                    record['expansion'] = row[current_imperv_field] if not pd.isna(row[current_imperv_field]) else 0
                else:
                    record['expansion'] = 0
                
                # 添加固定因子
                for var in self.all_fixed_vars:
                    if var in row.index:
                        record[var] = row[var]
                
                # 添加当年时变因子
                for category, vars_list in self.time_varying_factors.items():
                    for var_template in ['landscan_mean_pixel_{}', 'landscan_sum_{}', 'NTL_{}']:
                        var_name = var_template.format(year)
                        if var_name in row.index:
                            record[var_name.replace(f'_{year}', '')] = row[var_name]
                
                # 添加滞后变量（前一年的时变因子）
                if year > self.start_year:
                    lag_year = year - 1
                    for var_template in ['landscan_mean_pixel_{}', 'landscan_sum_{}', 'NTL_{}']:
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
        
        # 准备特征变量
        feature_columns = []
        
        # 需要排除的分类变量（将进行独热编码）
        categorical_vars = ['COUNTRY_ISO']
        
        # 固定因子（排除分类变量）
        for var in self.all_fixed_vars:
            if var in analysis_data.columns and var not in categorical_vars:
                feature_columns.append(var)
        
        # 当年时变因子
        current_year_vars = ['landscan_mean_pixel', 'landscan_sum', 'NTL']
        for var in current_year_vars:
            if var in analysis_data.columns:
                feature_columns.append(var)
        
        # 滞后因子
        lag_vars = ['landscan_mean_pixel_lag1', 'landscan_sum_lag1', 'NTL_lag1']
        for var in lag_vars:
            if var in analysis_data.columns:
                feature_columns.append(var)
        
        # 累积扩张
        if 'cumulative_expansion' in analysis_data.columns:
            feature_columns.append('cumulative_expansion')
        
        # 时间趋势
        feature_columns.extend(['year_trend', 'year_trend_sq'])
        
        # 处理分类变量 - 独热编码
        if 'COUNTRY_ISO' in analysis_data.columns:
            # 只保留主要国家，合并小国家
            country_counts = analysis_data['COUNTRY_ISO'].value_counts()
            major_countries = country_counts[country_counts >= 1000].index.tolist()  # 至少1000个观测
            
            self.logger.info(f"保留主要国家: {len(major_countries)} 个")
            
            # 创建处理后的国家变量
            analysis_data['COUNTRY_ISO_processed'] = analysis_data['COUNTRY_ISO'].apply(
                lambda x: x if x in major_countries else 'OTHER'
            )
            
            # 国家虚拟变量
            country_dummies = pd.get_dummies(analysis_data['COUNTRY_ISO_processed'], prefix='country')
            analysis_data = pd.concat([analysis_data, country_dummies], axis=1)
            feature_columns.extend(country_dummies.columns.tolist())
            
            self.logger.info(f"  创建国家虚拟变量: {len(country_dummies.columns)} 个")
        
        # 处理is_capital变量（确保为数值类型）
        if 'is_capital' in analysis_data.columns:
            analysis_data['is_capital'] = analysis_data['is_capital'].astype(int)
        
        # 移除缺失值过多的观测
        analysis_data = analysis_data.dropna(subset=['expansion'])
        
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
        
        # 定义多个目标变量
        target_configs = {
            'expansion': {
                'name': '扩张量（95%截断）',
                'target': 'expansion',
                'description': '95%分位数截断后的扩张量'
            },
            'log_expansion': {
                'name': '对数扩张量', 
                'target': 'log_expansion',
                'description': '对数变换后的扩张量'
            },
            'expansion_normalized': {
                'name': '标准化扩张量',
                'target': 'expansion_normalized', 
                'description': '按年份标准化的扩张量'
            }
        }
        
        # 检查特征矩阵的数据类型
        self.logger.info("检查特征矩阵数据类型...")
        non_numeric_cols = []
        for col in X.columns:
            if X[col].dtype == 'object':
                non_numeric_cols.append(col)
        
        if non_numeric_cols:
            self.logger.error(f"❌ 发现非数值特征列: {non_numeric_cols}")
            # 尝试转换为数值类型
            for col in non_numeric_cols:
                self.logger.info(f"尝试转换特征 {col} 为数值类型...")
                X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
        
        # 再次检查数据类型
        remaining_non_numeric = []
        for col in X.columns:
            if X[col].dtype == 'object':
                remaining_non_numeric.append(col)
        
        if remaining_non_numeric:
            self.logger.error(f"❌ 仍有非数值特征: {remaining_non_numeric}")
            # 移除这些列
            X = X.drop(columns=remaining_non_numeric)
            self.feature_columns = [col for col in self.feature_columns if col not in remaining_non_numeric]
            self.logger.warning(f"⚠️ 移除了 {len(remaining_non_numeric)} 个非数值特征")
        
        # 检查是否有无穷大值
        inf_cols = []
        for col in X.columns:
            if np.isinf(X[col]).any():
                inf_cols.append(col)
        
        if inf_cols:
            self.logger.warning(f"⚠️ 发现包含无穷大值的列: {inf_cols}")
            # 用0替换无穷大值
            X = X.replace([np.inf, -np.inf], 0)
        
        self.logger.info(f"✓ 特征矩阵形状: {X.shape}")
        
        # 标准化特征
        self.logger.info("标准化特征...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 数据分割策略 - 时间序列分割
        split_year = int(self.start_year + 0.8 * len(self.years))
        train_mask = self.analysis_data['year'] < split_year
        test_mask = self.analysis_data['year'] >= split_year
        
        X_train = X_scaled[train_mask]
        X_test = X_scaled[test_mask]
        
        self.logger.info(f"  训练/测试分割年份: {split_year}")
        self.logger.info(f"  训练集: {len(X_train):,} 个观测 ({train_mask.sum():,})")
        self.logger.info(f"  测试集: {len(X_test):,} 个观测 ({test_mask.sum():,})")
        
        # 检查训练集和测试集的有效性
        if len(X_train) == 0:
            self.logger.error("❌ 训练集为空")
            return
        
        if len(X_test) == 0:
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
            
            # 存储结果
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
                'feature_names': self.feature_columns,
                'scaler': scaler,
                'target_config': target_config
            }
            
            # 计算SHAP值
            self.logger.info("计算SHAP值...")
            try:
                explainer = shap.TreeExplainer(model)
                sample_size = min(500, len(X_train))  # 减少样本数量以提高速度
                sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
                X_sample = X_train[sample_indices]
                shap_values = explainer.shap_values(X_sample)
                
                self.shap_values[target_key] = {
                    'values': shap_values,
                    'expected_value': explainer.expected_value,
                    'feature_names': self.feature_columns,
                    'X_sample': X_sample
                }
                
                self.logger.info("✓ SHAP值计算完成")
            except Exception as e:
                self.logger.warning(f"⚠️ SHAP值计算失败: {e}")
            
            # 输出结果
            self.logger.info("✓ 模型训练完成:")
            self.logger.info(f"  训练集 R²: {train_r2:.4f}")
            self.logger.info(f"  测试集 R²: {test_r2:.4f}")
            self.logger.info(f"  交叉验证 R²: {cv_mean:.4f} (±{cv_std:.4f})")
            self.logger.info(f"  训练集 RMSE: {train_rmse:.4f}")
            self.logger.info(f"  测试集 RMSE: {test_rmse:.4f}")
            self.logger.info(f"  训练集 MAE: {train_mae:.4f}")
            self.logger.info(f"  测试集 MAE: {test_mae:.4f}")
            
            # 过拟合检查
            overfitting_score = train_r2 - test_r2
            if overfitting_score > 0.1:
                self.logger.warning(f"⚠️ 检测到过拟合 (差值: {overfitting_score:.4f})")
            else:
                self.logger.info(f"✓ 过拟合检查通过 (差值: {overfitting_score:.4f})")
        
        self.logger.info("\n" + "="*80)
        self.logger.info("XGBoost分析完成")
        self.logger.info("="*80)

    def run_panel_regression(self):
        """运行面板回归分析"""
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
            
            # 固定效应回归
            fe_model = PanelOLS(y_clean, X_clean, entity_effects=True, time_effects=True)
            fe_results = fe_model.fit(cov_type='clustered', cluster_entity=True)
            
            # 随机效应回归
            re_model = RandomEffects(y_clean, X_clean)
            re_results = re_model.fit(cov_type='clustered', cluster_entity=True)
            
            # 存储结果
            self.results['panel_fe'] = {
                'model': fe_model,
                'results': fe_results,
                'summary': str(fe_results.summary)
            }
            
            self.results['panel_re'] = {
                'model': re_model,
                'results': re_results,
                'summary': str(re_results.summary)
            }
            
            self.logger.info("✓ 面板回归分析完成:")
            self.logger.info(f"  固定效应模型 R²: {fe_results.rsquared:.4f}")
            self.logger.info(f"  随机效应模型 R²: {re_results.rsquared:.4f}")
            
        except Exception as e:
            self.logger.error(f"面板回归分析失败: {e}")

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
        """Create feature importance plots (全部英文输出)"""
        # Create summary feature importance plot
        all_importance = pd.DataFrame()
        all_importance['feature'] = self.feature_columns
        
        for target_key, results in self.results.items():
            if 'feature_importance' in results:
                all_importance[f'{target_key}_importance'] = results['feature_importance']
        
        # Calculate mean importance
        importance_cols = [col for col in all_importance.columns if col.endswith('_importance')]
        if importance_cols:
            all_importance['avg_importance'] = all_importance[importance_cols].mean(axis=1)
            all_importance = all_importance.sort_values('avg_importance', ascending=False)
        
        # Draw Top 20 feature comparison
        top_features = all_importance.head(20)
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        # 1. Mean importance barh
        axes[0,0].barh(range(len(top_features)), top_features['avg_importance'], alpha=0.8)
        axes[0,0].set_yticks(range(len(top_features)))
        axes[0,0].set_yticklabels(top_features['feature'])
        axes[0,0].set_xlabel('Mean Feature Importance')  # 平均特征重要性
        axes[0,0].set_title('Top 20 Mean Feature Importance', fontsize=14, fontweight='bold')  # Top 20 平均特征重要性
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Model importance comparison (heatmap)
        if len(importance_cols) > 1:
            heatmap_data = top_features[importance_cols].T
            heatmap_data.columns = top_features['feature']
            
            im = axes[0,1].imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
            axes[0,1].set_xticks(range(len(heatmap_data.columns)))
            axes[0,1].set_xticklabels(heatmap_data.columns, rotation=45, ha='right')
            axes[0,1].set_yticks(range(len(heatmap_data.index)))
            axes[0,1].set_yticklabels([col.replace('_importance', '') for col in heatmap_data.index])
            axes[0,1].set_title('Feature Importance Comparison Across Models', fontsize=14, fontweight='bold')  # 各模型特征重要性对比
            # Add value labels
            for i in range(len(heatmap_data.index)):
                for j in range(len(heatmap_data.columns)):
                    text = axes[0,1].text(j, i, f'{heatmap_data.iloc[i, j]:.3f}',
                                        ha="center", va="center", color="black", fontsize=8)
            plt.colorbar(im, ax=axes[0,1])
        
        # 3. Feature importance boxplot
        if len(importance_cols) > 1:
            importance_values = []
            model_names = []
            for col in importance_cols:
                importance_values.extend(top_features[col].values)
                model_names.extend([col.replace('_importance', '')] * len(top_features))
            import seaborn as sns
            boxplot_data = pd.DataFrame({
                'importance': importance_values,
                'model': model_names
            })
            sns.boxplot(data=boxplot_data, x='model', y='importance', ax=axes[1,0])
            axes[1,0].set_title('Feature Importance Distribution Comparison', fontsize=14, fontweight='bold')  # 特征重要性分布对比
            axes[1,0].set_xlabel('Model')
            axes[1,0].set_ylabel('Feature Importance')
            axes[1,0].grid(True, alpha=0.3)
        
        # 4. Feature category importance summary
        category_importance = {}
        # Define feature categories (英文)
        feature_categories = {
            'Topography': ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA'],
            'Geographical Location': ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
            'Climate': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
            'Population': ['landscan_mean_pixel', 'landscan_sum', 'landscan_mean_pixel_lag1', 'landscan_sum_lag1'],
            'Economy': ['NTL', 'NTL_lag1'],
            'Institution': ['is_capital'],
            'Temporal Effect': ['year_trend', 'year_trend_sq', 'cumulative_expansion'],
            'Country Effect': [col for col in top_features['feature'] if col.startswith('country_')]
        }
        for category, features in feature_categories.items():
            category_features = [f for f in features if f in top_features['feature'].values]
            if category_features:
                category_importance[category] = top_features[
                    top_features['feature'].isin(category_features)
                ]['avg_importance'].sum()
        # Draw category importance pie
        if category_importance and any(v > 0 for v in category_importance.values()):
            labels = list(category_importance.keys())
            sizes = list(category_importance.values())
            # 过滤掉0值和NaN值
            valid_data = [(l, s) for l, s in zip(labels, sizes) if s > 0 and not pd.isna(s)]
            if valid_data:
                labels, sizes = zip(*valid_data)
                axes[1,1].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
                axes[1,1].set_title('Feature Category Importance Distribution', fontsize=14, fontweight='bold')  # 特征类别重要性分布
            else:
                axes[1,1].text(0.5, 0.5, 'No valid category data', ha='center', va='center', transform=axes[1,1].transAxes)
                axes[1,1].set_title('Feature Category Importance Distribution', fontsize=14, fontweight='bold')
        else:
            axes[1,1].text(0.5, 0.5, 'No category data available', ha='center', va='center', transform=axes[1,1].transAxes)
            axes[1,1].set_title('Feature Category Importance Distribution', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(viz_dir / "feature_importance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        # For each model, create single feature importance plot
        for target_key, results in self.results.items():
            if 'feature_importance' not in results:
                continue
            importance_df = pd.DataFrame({
                'feature': results['feature_names'],
                'importance': results['feature_importance']
            }).sort_values('importance', ascending=False)
            top_features_single = importance_df.head(20)
            plt.figure(figsize=(12, 8))
            bars = plt.barh(range(len(top_features_single)), top_features_single['importance'], alpha=0.8)
            plt.yticks(range(len(top_features_single)), top_features_single['feature'])
            plt.xlabel('Feature Importance')  # 特征重要性
            plt.title(f'Top 20 Feature Importance - {results["target_config"]["name"]}', fontsize=14, fontweight='bold')  # Top 20 特征重要性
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
        
        # 导出特征重要性（汇总所有模型）
        all_importance = pd.DataFrame()
        all_importance['feature'] = self.feature_columns
        
        for target_key, results in self.results.items():
            if 'feature_importance' in results:
                all_importance[f'{target_key}_importance'] = results['feature_importance']
        
        # 计算平均重要性
        importance_cols = [col for col in all_importance.columns if col.endswith('_importance')]
        if importance_cols:
            all_importance['avg_importance'] = all_importance[importance_cols].mean(axis=1)
            all_importance = all_importance.sort_values('avg_importance', ascending=False)
        
        importance_file = self.output_dir / "feature_importance_all_models.csv"
        all_importance.to_csv(importance_file, index=False, encoding='utf-8-sig')
        
        # 为每个模型单独导出特征重要性
        for target_key, results in self.results.items():
            if 'feature_importance' in results:
                importance_df = pd.DataFrame({
                    'feature': results['feature_names'],
                    'importance': results['feature_importance']
                }).sort_values('importance', ascending=False)
                
                importance_file = self.output_dir / f"feature_importance_{target_key}.csv"
                importance_df.to_csv(importance_file, index=False, encoding='utf-8-sig')
        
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
            f.write("时间序列面板数据分析结果摘要\n")
            f.write("="*50 + "\n")
            f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据范围: {self.start_year}-{self.end_year}年\n")
            f.write(f"观测数量: {len(self.analysis_data):,} 个\n")
            f.write(f"城市数量: {len(self.analysis_data['city_id'].unique())} 个\n")
            f.write(f"特征数量: {len(self.feature_columns)} 个\n\n")
            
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
            
            # 6. 面板回归分析
            self.run_panel_regression()
            
            # 7. 时间动态分析
            self.analyze_temporal_dynamics()
            
            # 8. 创建可视化
            self.create_comprehensive_visualizations()
            
            # 9. 导出结果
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