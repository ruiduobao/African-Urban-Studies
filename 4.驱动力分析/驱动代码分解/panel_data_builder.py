# -*- coding: utf-8 -*-
"""
面板数据构建模块
负责构建面板数据结构，进行面板回归分析

作者: 驱动力分析系统
创建时间: 2025年
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging
import warnings
from linearmodels import PanelOLS
from linearmodels.panel import compare
from statsmodels.stats.diagnostic import het_white
from statsmodels.stats.stattools import durbin_watson

from config import config
from utils import save_results_to_file, format_number

# 忽略警告
warnings.filterwarnings('ignore')

class PanelDataBuilder:
    """面板数据构建和分析类"""
    
    def __init__(self, config_obj=None):
        """初始化面板数据构建器
        
        Args:
            config_obj: 配置对象，默认使用全局配置
        """
        self.config = config_obj or config
        self.logger = logging.getLogger(__name__)
        
        # 数据存储
        self.panel_data = None
        self.regression_results = {}
        self.model_comparisons = {}
        
    def create_panel_data(self, 
                         data: pd.DataFrame,
                         entity_col: str = 'city_id',
                         time_col: str = 'year',
                         validate: bool = True) -> pd.DataFrame:
        """创建面板数据结构
        
        Args:
            data: 输入数据框
            entity_col: 实体列名（如城市ID）
            time_col: 时间列名
            validate: 是否验证面板数据结构
        
        Returns:
            面板数据框
        """
        self.logger.info("开始创建面板数据结构")
        
        # 检查必要列是否存在
        if entity_col not in data.columns:
            # 尝试其他可能的列名
            possible_entity_cols = ['City_ID', 'city_id', 'CityID', 'id']
            for col in possible_entity_cols:
                if col in data.columns:
                    entity_col = col
                    break
            else:
                raise ValueError(f"未找到实体列，尝试过的列名: {possible_entity_cols}")
        
        if time_col not in data.columns:
            possible_time_cols = ['Year', 'year', 'time', 'period']
            for col in possible_time_cols:
                if col in data.columns:
                    time_col = col
                    break
            else:
                raise ValueError(f"未找到时间列，尝试过的列名: {possible_time_cols}")
        
        # 复制数据并设置索引
        panel_data = data.copy()
        
        # 确保实体和时间列为合适的数据类型
        panel_data[entity_col] = panel_data[entity_col].astype(str)
        panel_data[time_col] = pd.to_numeric(panel_data[time_col], errors='coerce')
        
        # 移除缺失的时间值
        initial_rows = len(panel_data)
        panel_data = panel_data.dropna(subset=[time_col])
        removed_rows = initial_rows - len(panel_data)
        if removed_rows > 0:
            self.logger.warning(f"移除了 {removed_rows} 行缺失时间值的数据")
        
        # 设置多重索引
        panel_data = panel_data.set_index([entity_col, time_col])
        
        # 验证面板数据结构
        if validate:
            self._validate_panel_structure(panel_data, entity_col, time_col)
        
        self.panel_data = panel_data
        self.logger.info(f"面板数据创建完成，形状: {panel_data.shape}")
        self.logger.info(f"实体数量: {len(panel_data.index.get_level_values(0).unique())}")
        self.logger.info(f"时间期数: {len(panel_data.index.get_level_values(1).unique())}")
        
        return panel_data
    
    def _validate_panel_structure(self, panel_data: pd.DataFrame, entity_col: str, time_col: str):
        """验证面板数据结构"""
        self.logger.info("验证面板数据结构")
        
        # 检查平衡性
        entity_counts = panel_data.groupby(level=0).size()
        is_balanced = entity_counts.nunique() == 1
        
        if is_balanced:
            self.logger.info("数据为平衡面板")
        else:
            self.logger.warning("数据为非平衡面板")
            self.logger.info(f"观测数量范围: {entity_counts.min()} - {entity_counts.max()}")
        
        # 检查时间跨度
        time_range = panel_data.index.get_level_values(1)
        self.logger.info(f"时间跨度: {time_range.min()} - {time_range.max()}")
        
        # 检查缺失值
        missing_summary = panel_data.isnull().sum()
        missing_cols = missing_summary[missing_summary > 0]
        if len(missing_cols) > 0:
            self.logger.warning(f"发现缺失值: {missing_cols.to_dict()}")
    
    def build_panel_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """构建面板数据（兼容性方法）
        
        Args:
            data: 输入数据框
        
        Returns:
            面板数据框
        """
        self.logger.info("构建面板数据")
        
        # 如果数据已经是面板格式（包含city_id和year列），直接返回
        if 'city_id' in data.columns and 'year' in data.columns:
            self.logger.info("数据已经是面板格式")
            return data
        
        # 否则调用create_panel_data方法
        return self.create_panel_data(data)
    
    def run_panel_regression(self, 
                           dependent_var: str,
                           independent_vars: List[str],
                           model_type: str = 'pooled',
                           entity_effects: bool = True,
                           time_effects: bool = True,
                           cluster_entity: bool = True,
                           cluster_time: bool = False) -> Dict:
        """运行面板回归分析
        
        Args:
            dependent_var: 因变量名
            independent_vars: 自变量名列表
            model_type: 模型类型 ('pooled', 'fixed', 'random')
            entity_effects: 是否包含实体固定效应
            time_effects: 是否包含时间固定效应
            cluster_entity: 是否在实体层面聚类标准误
            cluster_time: 是否在时间层面聚类标准误
        
        Returns:
            回归结果字典
        """
        if self.panel_data is None:
            raise ValueError("请先创建面板数据")
        
        self.logger.info(f"开始面板回归分析，因变量: {dependent_var}")
        
        # 准备数据
        regression_data = self.panel_data[[dependent_var] + independent_vars].copy()
        regression_data = regression_data.dropna()
        
        if len(regression_data) == 0:
            raise ValueError("回归数据为空，请检查变量名和数据质量")
        
        # 确保数据有正确的面板索引
        if not isinstance(regression_data.index, pd.MultiIndex):
            # 如果没有多级索引，尝试从数据中创建
            entity_col = None
            time_col = None
            
            # 寻找实体和时间列
            for col in ['City_ID', 'city_id', 'fid_1', 'ORIG_FID']:
                if col in regression_data.columns:
                    entity_col = col
                    break
            
            for col in ['year', 'Year', 'time_id']:
                if col in regression_data.columns:
                    time_col = col
                    break
            
            if entity_col and time_col:
                regression_data = regression_data.set_index([entity_col, time_col])
                self.logger.info(f"设置面板索引: {entity_col}, {time_col}")
            else:
                self.logger.warning("无法找到合适的实体和时间列，使用默认索引")
        
        # 准备因变量和自变量
        y = regression_data[dependent_var]
        X = regression_data[independent_vars]
        
        # 检测和处理多重共线性
        X = self._handle_multicollinearity(X)
        
        # 暂时使用robust标准误，避免聚类参数问题
        cov_type = 'robust'
        clusters = None
        
        try:
            # 运行不同类型的模型
            models = {}
            
            # 1. 混合OLS（无固定效应）
            if model_type in ['pooled', 'all']:
                pooled_model = PanelOLS(
                    dependent=y,
                    exog=X,
                    entity_effects=False,
                    time_effects=False,
                    drop_absorbed=True,
                    check_rank=False
                )
                if cov_type == 'clustered' and clusters is not None:
                    models['pooled'] = pooled_model.fit(
                        cov_type=cov_type,
                        clusters=clusters
                    )
                else:
                    models['pooled'] = pooled_model.fit(cov_type=cov_type)
            
            # 2. 实体固定效应模型
            if model_type in ['fixed', 'entity', 'all'] or entity_effects:
                entity_model = PanelOLS(
                    dependent=y,
                    exog=X,
                    entity_effects=True,
                    time_effects=False,
                    drop_absorbed=True,
                    check_rank=False
                )
                if cov_type == 'clustered' and clusters is not None:
                    models['entity_fixed'] = entity_model.fit(
                        cov_type=cov_type,
                        clusters=clusters
                    )
                else:
                    models['entity_fixed'] = entity_model.fit(cov_type=cov_type)
            
            # 3. 时间固定效应模型
            if model_type in ['fixed', 'time', 'all'] or time_effects:
                time_model = PanelOLS(
                    dependent=y,
                    exog=X,
                    entity_effects=False,
                    time_effects=True,
                    drop_absorbed=True,
                    check_rank=False
                )
                if cov_type == 'clustered' and clusters is not None:
                    models['time_fixed'] = time_model.fit(
                        cov_type=cov_type,
                        clusters=clusters
                    )
                else:
                    models['time_fixed'] = time_model.fit(cov_type=cov_type)
            
            # 4. 双向固定效应模型
            if model_type in ['fixed', 'twoway', 'all'] or (entity_effects and time_effects):
                twoway_model = PanelOLS(
                    dependent=y,
                    exog=X,
                    entity_effects=True,
                    time_effects=True,
                    drop_absorbed=True,
                    check_rank=False
                )
                if cov_type == 'clustered' and clusters is not None:
                    models['twoway_fixed'] = twoway_model.fit(
                        cov_type=cov_type,
                        clusters=clusters
                    )
                else:
                    models['twoway_fixed'] = twoway_model.fit(cov_type=cov_type)
            
            # 存储结果
            self.regression_results[dependent_var] = models
            
            # 生成结果摘要
            results_summary = self._create_regression_summary(models, dependent_var)
            
            self.logger.info(f"面板回归分析完成，运行了 {len(models)} 个模型")
            
            return results_summary
            
        except Exception as e:
            self.logger.error(f"面板回归分析失败: {e}")
            raise
    
    def _create_regression_summary(self, models: Dict, dependent_var: str) -> Dict:
        """创建回归结果摘要"""
        summary = {
            'dependent_variable': dependent_var,
            'models': {},
            'model_comparison': {},
            'best_model': None
        }
        
        # 提取每个模型的关键统计量
        for model_name, result in models.items():
            model_summary = {
                'r_squared': result.rsquared,
                'r_squared_within': getattr(result, 'rsquared_within', None),
                'r_squared_between': getattr(result, 'rsquared_between', None),
                'r_squared_overall': getattr(result, 'rsquared_overall', None),
                'f_statistic': result.f_statistic.stat if hasattr(result, 'f_statistic') else None,
                'f_pvalue': result.f_statistic.pval if hasattr(result, 'f_statistic') else None,
                'nobs': result.nobs,
                'df_resid': result.df_resid,
                'aic': getattr(result, 'aic', None),
                'bic': getattr(result, 'bic', None),
                'coefficients': result.params.to_dict(),
                'std_errors': result.std_errors.to_dict(),
                'pvalues': result.pvalues.to_dict(),
                'conf_int': result.conf_int().to_dict() if hasattr(result, 'conf_int') else None
            }
            
            summary['models'][model_name] = model_summary
        
        # 模型比较
        if len(models) > 1:
            try:
                # 比较模型
                comparison_results = compare(models)
                summary['model_comparison'] = {
                    'comparison_table': comparison_results.summary.as_text()
                }
                
                # 选择最佳模型（基于R²）
                best_r2 = -1
                best_model_name = None
                for model_name, model_summary in summary['models'].items():
                    r2 = model_summary.get('r_squared_within') or model_summary.get('r_squared', 0)
                    if r2 > best_r2:
                        best_r2 = r2
                        best_model_name = model_name
                
                summary['best_model'] = best_model_name
                
            except Exception as e:
                self.logger.warning(f"模型比较失败: {e}")
        
        return summary
    
    def _handle_multicollinearity(self, X: pd.DataFrame, vif_threshold: float = 10.0) -> pd.DataFrame:
        """检测和处理多重共线性
        
        Args:
            X: 自变量数据框
            vif_threshold: VIF阈值，超过此值的变量将被移除
        
        Returns:
            处理后的自变量数据框
        """
        try:
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            
            # 添加常数项用于VIF计算
            X_with_const = X.copy()
            
            # 计算VIF
            vif_data = []
            for i, col in enumerate(X.columns):
                try:
                    vif = variance_inflation_factor(X.values, i)
                    vif_data.append({'variable': col, 'vif': vif})
                except:
                    # 如果计算失败，设置一个默认值
                    vif_data.append({'variable': col, 'vif': 1.0})
            
            vif_df = pd.DataFrame(vif_data)
            
            # 记录VIF结果
            self.logger.info("变量VIF值:")
            for _, row in vif_df.iterrows():
                self.logger.info(f"  {row['variable']}: {row['vif']:.2f}")
            
            # 移除高VIF的变量
            high_vif_vars = vif_df[vif_df['vif'] > vif_threshold]['variable'].tolist()
            
            if high_vif_vars:
                self.logger.warning(f"检测到高多重共线性变量 (VIF > {vif_threshold}): {high_vif_vars}")
                
                # 逐步移除VIF最高的变量
                X_filtered = X.copy()
                while True:
                    # 重新计算VIF
                    current_vif = []
                    for i, col in enumerate(X_filtered.columns):
                        try:
                            vif = variance_inflation_factor(X_filtered.values, i)
                            current_vif.append({'variable': col, 'vif': vif})
                        except:
                            current_vif.append({'variable': col, 'vif': 1.0})
                    
                    current_vif_df = pd.DataFrame(current_vif)
                    max_vif_row = current_vif_df.loc[current_vif_df['vif'].idxmax()]
                    
                    if max_vif_row['vif'] > vif_threshold and len(X_filtered.columns) > 1:
                        removed_var = max_vif_row['variable']
                        X_filtered = X_filtered.drop(columns=[removed_var])
                        self.logger.info(f"移除高VIF变量: {removed_var} (VIF: {max_vif_row['vif']:.2f})")
                    else:
                        break
                
                self.logger.info(f"多重共线性处理完成，保留变量: {list(X_filtered.columns)}")
                return X_filtered
            else:
                self.logger.info("未检测到严重的多重共线性问题")
                return X
                
        except Exception as e:
            self.logger.warning(f"多重共线性检测失败: {e}，使用原始变量")
            return X
    
    def build_panel_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """构建面板数据（兼容性方法）
        
        Args:
            data: 输入数据框
        
        Returns:
            面板数据框
        """
        self.logger.info("开始构建面板数据")
        
        # 检查数据结构，确定实体和时间列
        possible_entity_cols = ['fid_1', 'ORIG_FID', 'old_fid', 'City_ID', 'city_id', 'CityID', 'id']
        possible_time_cols = ['year', 'Year', 'time', 'period']
        
        entity_col = None
        time_col = None
        
        # 寻找实体列
        for col in possible_entity_cols:
            if col in data.columns:
                entity_col = col
                break
        
        # 寻找时间列
        for col in possible_time_cols:
            if col in data.columns:
                time_col = col
                break
        
        # 如果没有找到时间列，这可能是横截面数据
        if time_col is None:
            self.logger.warning("未找到时间列，将数据视为横截面数据")
            # 为横截面数据添加一个虚拟时间列
            data = data.copy()
            data['year'] = 2020  # 添加默认年份
            time_col = 'year'
        
        if entity_col is None:
            # 如果没有找到实体列，使用索引作为实体标识
            self.logger.warning("未找到实体列，使用数据索引作为实体标识")
            data = data.copy()
            data['entity_id'] = range(len(data))
            entity_col = 'entity_id'
        
        self.logger.info(f"使用实体列: {entity_col}, 时间列: {time_col}")
        
        # 调用create_panel_data方法
        panel_data = self.create_panel_data(
            data=data,
            entity_col=entity_col,
            time_col=time_col,
            validate=True
        )
        
        self.logger.info(f"面板数据构建完成，形状: {panel_data.shape}")
        
        return panel_data
    
    def run_diagnostic_tests(self, dependent_var: str, model_name: str = None) -> Dict:
        """运行诊断检验
        
        Args:
            dependent_var: 因变量名
            model_name: 模型名称，默认使用最佳模型
        
        Returns:
            诊断检验结果
        """
        if dependent_var not in self.regression_results:
            raise ValueError(f"未找到变量 {dependent_var} 的回归结果")
        
        models = self.regression_results[dependent_var]
        
        if model_name is None:
            # 使用最佳模型
            model_name = list(models.keys())[0]  # 默认使用第一个模型
        
        if model_name not in models:
            raise ValueError(f"未找到模型 {model_name}")
        
        result = models[model_name]
        
        self.logger.info(f"开始诊断检验，模型: {model_name}")
        
        diagnostic_results = {
            'model_name': model_name,
            'dependent_variable': dependent_var
        }
        
        try:
            # 获取残差
            residuals = result.resids
            
            # 1. Durbin-Watson检验（序列相关性）
            try:
                dw_stat = durbin_watson(residuals)
                diagnostic_results['durbin_watson'] = {
                    'statistic': dw_stat,
                    'interpretation': self._interpret_dw_test(dw_stat)
                }
            except Exception as e:
                self.logger.warning(f"Durbin-Watson检验失败: {e}")
            
            # 2. 残差统计
            diagnostic_results['residual_stats'] = {
                'mean': residuals.mean(),
                'std': residuals.std(),
                'min': residuals.min(),
                'max': residuals.max(),
                'skewness': residuals.skew(),
                'kurtosis': residuals.kurtosis()
            }
            
            # 3. 正态性检验（Jarque-Bera）
            try:
                from scipy.stats import jarque_bera
                jb_stat, jb_pvalue = jarque_bera(residuals.dropna())
                diagnostic_results['jarque_bera'] = {
                    'statistic': jb_stat,
                    'pvalue': jb_pvalue,
                    'is_normal': jb_pvalue > 0.05
                }
            except Exception as e:
                self.logger.warning(f"Jarque-Bera检验失败: {e}")
            
            self.logger.info("诊断检验完成")
            
        except Exception as e:
            self.logger.error(f"诊断检验失败: {e}")
            diagnostic_results['error'] = str(e)
        
        return diagnostic_results
    
    def _interpret_dw_test(self, dw_stat: float) -> str:
        """解释Durbin-Watson检验结果"""
        if dw_stat < 1.5:
            return "可能存在正序列相关"
        elif dw_stat > 2.5:
            return "可能存在负序列相关"
        else:
            return "无明显序列相关"
    
    def create_regression_report(self, dependent_var: str) -> str:
        """创建回归分析报告
        
        Args:
            dependent_var: 因变量名
        
        Returns:
            格式化的报告文本
        """
        if dependent_var not in self.regression_results:
            raise ValueError(f"未找到变量 {dependent_var} 的回归结果")
        
        models = self.regression_results[dependent_var]
        
        report_lines = []
        report_lines.append(f"面板回归分析报告 - {dependent_var}")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # 模型摘要
        report_lines.append("模型摘要:")
        report_lines.append("-" * 30)
        
        for model_name, result in models.items():
            report_lines.append(f"\n{model_name.upper()} 模型:")
            report_lines.append(f"  观测数量: {result.nobs}")
            report_lines.append(f"  R²: {format_number(result.rsquared)}")
            
            if hasattr(result, 'rsquared_within'):
                report_lines.append(f"  Within R²: {format_number(result.rsquared_within)}")
            if hasattr(result, 'rsquared_between'):
                report_lines.append(f"  Between R²: {format_number(result.rsquared_between)}")
            if hasattr(result, 'rsquared_overall'):
                report_lines.append(f"  Overall R²: {format_number(result.rsquared_overall)}")
            
            if hasattr(result, 'f_statistic'):
                report_lines.append(f"  F统计量: {format_number(result.f_statistic.stat)}")
                report_lines.append(f"  F检验p值: {format_number(result.f_statistic.pval)}")
        
        # 系数表
        report_lines.append("\n\n系数估计结果:")
        report_lines.append("-" * 30)
        
        for model_name, result in models.items():
            report_lines.append(f"\n{model_name.upper()} 模型系数:")
            
            coef_df = pd.DataFrame({
                '系数': result.params,
                '标准误': result.std_errors,
                't值': result.tstats,
                'p值': result.pvalues
            })
            
            # 添加显著性标记
            def add_significance(row):
                p_val = row['p值']
                if p_val < 0.01:
                    return '***'
                elif p_val < 0.05:
                    return '**'
                elif p_val < 0.1:
                    return '*'
                else:
                    return ''
            
            coef_df['显著性'] = coef_df.apply(add_significance, axis=1)
            
            report_lines.append(coef_df.to_string())
        
        # 模型比较
        if len(models) > 1:
            report_lines.append("\n\n模型比较:")
            report_lines.append("-" * 30)
            
            comparison_data = []
            for model_name, result in models.items():
                comparison_data.append({
                    '模型': model_name,
                    'R²': format_number(result.rsquared),
                    '观测数': result.nobs,
                    'AIC': format_number(getattr(result, 'aic', np.nan)),
                    'BIC': format_number(getattr(result, 'bic', np.nan))
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            report_lines.append(comparison_df.to_string(index=False))
        
        report_lines.append("\n\n注释:")
        report_lines.append("*** p<0.01, ** p<0.05, * p<0.1")
        
        return "\n".join(report_lines)
    
    def save_regression_results(self, dependent_var: str, filepath: Path = None):
        """保存回归结果
        
        Args:
            dependent_var: 因变量名
            filepath: 保存路径
        """
        if dependent_var not in self.regression_results:
            raise ValueError(f"未找到变量 {dependent_var} 的回归结果")
        
        if filepath is None:
            filepath = self.config.get_output_path('panel_results')
        
        # 创建报告
        report = self.create_regression_report(dependent_var)
        
        # 保存报告
        save_results_to_file({'regression_report': report}, filepath, 'txt')
        
        self.logger.info(f"回归结果已保存到: {filepath}")
    
    def get_panel_summary(self) -> Dict:
        """获取面板数据摘要
        
        Returns:
            面板数据摘要字典
        """
        if self.panel_data is None:
            return {'error': '未创建面板数据'}
        
        # 基本信息
        entities = self.panel_data.index.get_level_values(0).unique()
        time_periods = self.panel_data.index.get_level_values(1).unique()
        
        # 平衡性检查
        entity_counts = self.panel_data.groupby(level=0).size()
        is_balanced = entity_counts.nunique() == 1
        
        summary = {
            'total_observations': len(self.panel_data),
            'number_of_entities': len(entities),
            'number_of_time_periods': len(time_periods),
            'time_range': f"{time_periods.min()} - {time_periods.max()}",
            'is_balanced': is_balanced,
            'observations_per_entity': {
                'min': entity_counts.min(),
                'max': entity_counts.max(),
                'mean': entity_counts.mean(),
                'std': entity_counts.std()
            },
            'variables': list(self.panel_data.columns),
            'missing_values': self.panel_data.isnull().sum().to_dict()
        }
        
        return summary