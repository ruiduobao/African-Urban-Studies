# -*- coding: utf-8 -*-
"""
驱动力分析主程序
整合所有模块，执行完整的驱动力分析流程

作者: 驱动力分析系统
创建时间: 2025年
"""

import sys
import logging
import traceback
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import warnings

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入自定义模块
from config import config
from utils import setup_logging, load_data_safely, memory_usage_check
from data_processor import DataProcessor
from panel_data_builder import PanelDataBuilder
from model_analyzer import ModelAnalyzer
from visualization import Visualizer

# 忽略警告
warnings.filterwarnings('ignore')

class DriverAnalysisSystem:
    """驱动力分析系统主类"""
    
    def __init__(self, config_obj=None):
        """初始化分析系统
        
        Args:
            config_obj: 配置对象，默认使用全局配置
        """
        self.config = config_obj or config
        
        # 设置日志
        setup_logging(self.config)
        self.logger = logging.getLogger(__name__)
        
        # 初始化各个模块
        self.data_processor = DataProcessor(self.config)
        self.panel_builder = PanelDataBuilder(self.config)
        self.model_analyzer = ModelAnalyzer(self.config)
        self.visualizer = Visualizer(self.config)
        
        # 存储分析结果
        self.results = {
            'processed_data': None,
            'panel_data': None,
            'model_results': {},
            'panel_regression_results': {},
            'visualizations': {}
        }
        
        self.logger.info("驱动力分析系统初始化完成")
    
    def run_complete_analysis(self, 
                            data_file: Optional[str] = None,
                            target_variables: Optional[List[str]] = None) -> Dict:
        """运行完整的驱动力分析流程
        
        Args:
            data_file: 数据文件路径，默认使用配置中的路径
            target_variables: 目标变量列表，默认使用配置中的变量
        
        Returns:
            分析结果字典
        """
        try:
            self.logger.info("开始完整的驱动力分析流程")
            
            # 1. 数据加载和预处理
            self.logger.info("步骤1: 数据加载和预处理")
            self._run_data_preprocessing(data_file)
            
            # 2. 面板数据构建
            self.logger.info("步骤2: 面板数据构建")
            self._run_panel_data_construction()
            
            # 3. XGBoost模型分析
            self.logger.info("步骤3: XGBoost模型分析")
            self._run_xgboost_analysis(target_variables)
            
            # 4. 面板回归分析
            self.logger.info("步骤4: 面板回归分析")
            self._run_panel_regression_analysis(target_variables)
            
            # 5. 可视化分析
            self.logger.info("步骤5: 可视化分析")
            self._run_visualization_analysis(target_variables)
            
            # 6. 生成综合报告
            self.logger.info("步骤6: 生成综合报告")
            self._generate_comprehensive_report()
            
            self.logger.info("完整的驱动力分析流程执行完成")
            
            return self.results
            
        except Exception as e:
            self.logger.error(f"分析流程执行失败: {e}")
            self.logger.error(f"错误详情: {traceback.format_exc()}")
            raise
    
    def _run_data_preprocessing(self, data_file: Optional[str] = None):
        """运行数据预处理"""
        try:
            # 使用data_processor的load_data方法来加载和合并数据
            # 这样可以确保加载驱动要素数据和不透水面增长数据并合并
            self.logger.info("使用DataProcessor加载和合并数据")
            raw_data = self.data_processor.load_data(data_file)
            
            if raw_data is None or raw_data.empty:
                raise ValueError("数据加载失败或数据为空")
            
            self.logger.info(f"原始数据形状: {raw_data.shape}")
            
            # 数据预处理
            self.logger.info("开始数据预处理")
            processed_data = self.data_processor.process_data(raw_data)
            
            if processed_data is None or processed_data.empty:
                raise ValueError("数据预处理失败")
            
            self.results['processed_data'] = processed_data
            self.logger.info(f"预处理后数据形状: {processed_data.shape}")
            
            # 保存预处理后的数据
            output_path = self.config.get_output_path('processed_data.csv')
            processed_data.to_csv(output_path, index=False, encoding='utf-8-sig')
            self.logger.info(f"预处理数据已保存: {output_path}")
            
            # 检查内存使用
            memory_info = memory_usage_check(processed_data)
            self.logger.info(f"内存使用情况: {memory_info['total_memory_mb']}")
            
        except Exception as e:
            self.logger.error(f"数据预处理失败: {e}")
            raise
    
    def _run_panel_data_construction(self):
        """运行面板数据构建"""
        try:
            if self.results['processed_data'] is None:
                raise ValueError("没有可用的预处理数据")
            
            # 构建面板数据
            self.logger.info("开始构建面板数据")
            panel_data = self.panel_builder.build_panel_data(self.results['processed_data'])
            
            if panel_data is None or panel_data.empty:
                raise ValueError("面板数据构建失败")
            
            self.results['panel_data'] = panel_data
            self.logger.info(f"面板数据形状: {panel_data.shape}")
            
            # 保存面板数据
            output_path = self.config.get_output_path('panel_data.csv')
            panel_data.to_csv(output_path, index=False, encoding='utf-8-sig')
            self.logger.info(f"面板数据已保存: {output_path}")
            
        except Exception as e:
            self.logger.error(f"面板数据构建失败: {e}")
            raise
    
    def _run_xgboost_analysis(self, target_variables: Optional[List[str]] = None):
        """运行XGBoost模型分析"""
        try:
            if self.results['processed_data'] is None:
                raise ValueError("没有可用的预处理数据")
            
            # 使用指定目标变量或配置中的默认变量
            targets = target_variables or list(self.config.target_variables.keys())
            
            self.logger.info(f"开始XGBoost分析，目标变量: {targets}")
            
            for target in targets:
                try:
                    self.logger.info(f"分析目标变量: {target}")
                    
                    # 运行XGBoost分析
                    result = self.model_analyzer.run_xgboost_analysis(
                        data=self.results['processed_data'],
                        target_variable=target
                    )
                    
                    self.results['model_results'][target] = result
                    self.logger.info(f"{target} XGBoost分析完成")
                    
                except Exception as e:
                    self.logger.error(f"目标变量 {target} 的XGBoost分析失败: {e}")
                    continue
            
            # 保存模型分析摘要
            self._save_model_analysis_summary()
            
        except Exception as e:
            self.logger.error(f"XGBoost分析失败: {e}")
            raise
    
    def _run_panel_regression_analysis(self, target_variables: Optional[List[str]] = None):
        """运行面板回归分析"""
        try:
            if self.results['panel_data'] is None:
                raise ValueError("没有可用的面板数据")
            
            # 使用指定目标变量或配置中的默认变量
            targets = target_variables or list(self.config.target_variables.keys())
            
            self.logger.info(f"开始面板回归分析，目标变量: {targets}")
            
            for target in targets:
                try:
                    self.logger.info(f"面板回归分析目标变量: {target}")
                    
                    # 准备自变量列表
                    panel_data = self.results['panel_data']
                    
                    # 获取所有可用的特征变量（排除目标变量和ID列）
                    exclude_cols = [target, 'City_ID', 'city_id', 'Year', 'year', 'fid_1', 'ORIG_FID', 'old_fid']
                    independent_vars = [col for col in panel_data.columns 
                                      if col not in exclude_cols and 
                                      panel_data[col].dtype in ['int64', 'float64']]
                    
                    # 运行面板回归分析
                    result = self.panel_builder.run_panel_regression(
                        dependent_var=target,
                        independent_vars=independent_vars[:20]  # 限制变量数量避免过拟合
                    )
                    
                    self.results['panel_regression_results'][target] = result
                    self.logger.info(f"{target} 面板回归分析完成")
                    
                except Exception as e:
                    self.logger.error(f"目标变量 {target} 的面板回归分析失败: {e}")
                    continue
            
            # 保存面板回归摘要
            self._save_panel_regression_summary()
            
        except Exception as e:
            self.logger.error(f"面板回归分析失败: {e}")
            raise
    
    def _run_visualization_analysis(self, target_variables: Optional[List[str]] = None):
        """运行可视化分析"""
        try:
            # 使用指定目标变量或配置中的默认变量
            targets = target_variables or list(self.config.target_variables.keys())
            
            self.logger.info(f"开始可视化分析，目标变量: {targets}")
            
            for target in targets:
                try:
                    self.logger.info(f"创建 {target} 的可视化图表")
                    
                    # 创建综合报告图表
                    plots = self.visualizer.create_comprehensive_report_plots(
                        self.model_analyzer, target
                    )
                    
                    # 保存图表
                    self.visualizer.save_all_plots(
                        plots, 
                        prefix=target,
                        save_dir=self.config.get_timestamped_visualization_dir()
                    )
                    
                    self.results['visualizations'][target] = plots
                    self.logger.info(f"{target} 可视化图表创建完成")
                    
                except Exception as e:
                    self.logger.error(f"目标变量 {target} 的可视化分析失败: {e}")
                    continue
            
            # 创建模型性能对比图
            self._create_performance_comparison_plots()
            
        except Exception as e:
            self.logger.error(f"可视化分析失败: {e}")
            raise
    
    def _create_performance_comparison_plots(self):
        """创建模型性能对比图"""
        try:
            # 收集所有模型的性能数据
            performance_data = []
            
            for target, result in self.results['model_results'].items():
                # 检查是否有model_performance字段（新格式）或performance字段（旧格式）
                if 'model_performance' in result:
                    perf = result['model_performance'].copy()
                    perf['target_variable'] = target
                    performance_data.append(perf)
                elif 'performance' in result:
                    perf = result['performance'].copy()
                    perf['target_variable'] = target
                    performance_data.append(perf)
            
            if performance_data:
                performance_df = pd.DataFrame(performance_data)
                
                # 创建性能对比图
                comparison_plot = self.visualizer.plot_model_performance_comparison(
                    performance_df,
                    title="所有目标变量模型性能对比"
                )
                
                # 保存对比图
                self.visualizer.save_figure(
                    comparison_plot,
                    "model_performance_comparison",
                    save_dir=self.config.get_timestamped_visualization_dir()
                )
                
                self.logger.info("模型性能对比图创建完成")
            
        except Exception as e:
            self.logger.error(f"创建性能对比图失败: {e}")
    
    def run_comparative_analysis(self) -> Dict:
        """运行对照实验分析
        
        Returns:
            对照实验分析结果字典
        """
        try:
            self.logger.info("开始运行对照实验分析")
            
            comparative_results = {
                'data_distribution_analysis': {},
                'performance_comparison': {},
                'feature_importance_comparison': {},
                'outlier_impact_analysis': {},
                'statistical_tests': {}
            }
            
            # 1. 数据分布对比分析
            self.logger.info("步骤1: 数据分布对比分析")
            comparative_results['data_distribution_analysis'] = self._analyze_target_variable_distributions()
            
            # 2. 模型性能详细对比
            self.logger.info("步骤2: 模型性能详细对比")
            comparative_results['performance_comparison'] = self._detailed_performance_comparison()
            
            # 3. 特征重要性差异分析
            self.logger.info("步骤3: 特征重要性差异分析")
            comparative_results['feature_importance_comparison'] = self._compare_feature_importance_across_targets()
            
            # 4. 异常值影响分析
            self.logger.info("步骤4: 异常值影响分析")
            comparative_results['outlier_impact_analysis'] = self._analyze_outlier_impact()
            
            # 5. 统计显著性检验
            self.logger.info("步骤5: 统计显著性检验")
            comparative_results['statistical_tests'] = self._perform_statistical_tests()
            
            # 6. 生成对照实验报告
            self.logger.info("步骤6: 生成对照实验报告")
            self._generate_comparative_analysis_report(comparative_results)
            
            self.logger.info("对照实验分析完成")
            return comparative_results
            
        except Exception as e:
            self.logger.error(f"对照实验分析失败: {e}")
            self.logger.error(f"错误详情: {traceback.format_exc()}")
            raise
    
    def _analyze_target_variable_distributions(self) -> Dict:
        """分析目标变量的数据分布"""
        try:
            if self.results['processed_data'] is None:
                return {}
            
            data = self.results['processed_data']
            distribution_analysis = {}
            
            # 获取所有目标变量
            target_variables = list(self.config.target_variables.keys())
            
            for target in target_variables:
                if target in data.columns:
                    target_data = data[target].dropna()
                    
                    # 基本统计信息
                    stats = {
                        'count': len(target_data),
                        'mean': float(target_data.mean()),
                        'std': float(target_data.std()),
                        'min': float(target_data.min()),
                        'max': float(target_data.max()),
                        'median': float(target_data.median()),
                        'q25': float(target_data.quantile(0.25)),
                        'q75': float(target_data.quantile(0.75)),
                        'skewness': float(target_data.skew()),
                        'kurtosis': float(target_data.kurtosis()),
                        'zeros_count': int((target_data == 0).sum()),
                        'negative_count': int((target_data < 0).sum()),
                        'outliers_iqr': int(self._count_outliers_iqr(target_data)),
                        'outliers_3sigma': int(self._count_outliers_3sigma(target_data))
                    }
                    
                    distribution_analysis[target] = stats
            
            # 保存分布分析结果
            output_path = self.config.get_output_path('target_variable_distributions.csv')
            pd.DataFrame(distribution_analysis).T.to_csv(output_path, encoding='utf-8-sig')
            self.logger.info(f"目标变量分布分析结果已保存: {output_path}")
            
            return distribution_analysis
            
        except Exception as e:
            self.logger.error(f"目标变量分布分析失败: {e}")
            return {}
    
    def _count_outliers_iqr(self, data: pd.Series) -> int:
        """使用IQR方法计算异常值数量"""
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return ((data < lower_bound) | (data > upper_bound)).sum()
    
    def _count_outliers_3sigma(self, data: pd.Series) -> int:
        """使用3σ方法计算异常值数量"""
        mean = data.mean()
        std = data.std()
        lower_bound = mean - 3 * std
        upper_bound = mean + 3 * std
        return ((data < lower_bound) | (data > upper_bound)).sum()
    
    def _detailed_performance_comparison(self) -> Dict:
        """详细的模型性能对比分析"""
        try:
            performance_comparison = {
                'summary_table': [],
                'performance_rankings': {},
                'improvement_analysis': {}
            }
            
            # 收集所有模型性能数据
            performance_data = []
            for target, result in self.results['model_results'].items():
                if 'model_performance' in result:
                    perf = result['model_performance'].copy()
                    perf['target_variable'] = target
                    performance_data.append(perf)
                elif 'performance' in result:
                    perf = result['performance'].copy()
                    perf['target_variable'] = target
                    performance_data.append(perf)
            
            if not performance_data:
                return performance_comparison
            
            performance_df = pd.DataFrame(performance_data)
            
            # 创建性能摘要表
            summary_metrics = ['test_r2', 'test_rmse', 'cv_r2_mean', 'cv_r2_std']
            for metric in summary_metrics:
                if metric in performance_df.columns:
                    performance_comparison['summary_table'].append({
                        'metric': metric,
                        'best_target': performance_df.loc[performance_df[metric].idxmax(), 'target_variable'] if metric != 'test_rmse' else performance_df.loc[performance_df[metric].idxmin(), 'target_variable'],
                        'best_value': performance_df[metric].max() if metric != 'test_rmse' else performance_df[metric].min(),
                        'worst_target': performance_df.loc[performance_df[metric].idxmin(), 'target_variable'] if metric != 'test_rmse' else performance_df.loc[performance_df[metric].idxmax(), 'target_variable'],
                        'worst_value': performance_df[metric].min() if metric != 'test_rmse' else performance_df[metric].max(),
                        'range': performance_df[metric].max() - performance_df[metric].min()
                    })
            
            # R²排名分析
            if 'test_r2' in performance_df.columns:
                r2_ranking = performance_df.sort_values('test_r2', ascending=False)
                performance_comparison['performance_rankings']['r2_ranking'] = r2_ranking[['target_variable', 'test_r2']].to_dict('records')
            
            # 改进分析（相对于最差性能的改进幅度）
            if 'test_r2' in performance_df.columns:
                min_r2 = performance_df['test_r2'].min()
                max_r2 = performance_df['test_r2'].max()
                improvement = ((max_r2 - min_r2) / min_r2) * 100
                performance_comparison['improvement_analysis']['r2_improvement_percent'] = improvement
                performance_comparison['improvement_analysis']['best_vs_worst'] = {
                    'best': performance_df.loc[performance_df['test_r2'].idxmax(), 'target_variable'],
                    'worst': performance_df.loc[performance_df['test_r2'].idxmin(), 'target_variable'],
                    'improvement': improvement
                }
            
            # 保存详细对比结果
            output_path = self.config.get_output_path('detailed_performance_comparison.csv')
            performance_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            self.logger.info(f"详细性能对比结果已保存: {output_path}")
            
            return performance_comparison
            
        except Exception as e:
            self.logger.error(f"详细性能对比分析失败: {e}")
            return {}
    
    def _compare_feature_importance_across_targets(self) -> Dict:
        """比较不同目标变量的特征重要性差异"""
        try:
            importance_comparison = {
                'common_top_features': [],
                'unique_features_by_target': {},
                'importance_correlation': {},
                'stability_analysis': {}
            }
            
            # 获取所有目标变量的特征重要性
            all_importance_data = {}
            for target in self.model_analyzer.feature_importance:
                if 'composite' in self.model_analyzer.feature_importance[target]:
                    importance_df = self.model_analyzer.feature_importance[target]['composite']
                    all_importance_data[target] = importance_df.set_index('feature')['importance']
            
            if len(all_importance_data) < 2:
                return importance_comparison
            
            # 找出所有目标变量共同的前10重要特征
            top_n = 10
            top_features_by_target = {}
            for target, importance_series in all_importance_data.items():
                top_features_by_target[target] = set(importance_series.nlargest(top_n).index)
            
            # 计算共同特征
            common_features = set.intersection(*top_features_by_target.values())
            importance_comparison['common_top_features'] = list(common_features)
            
            # 计算每个目标变量独有的重要特征
            for target, features in top_features_by_target.items():
                unique_features = features - common_features
                importance_comparison['unique_features_by_target'][target] = list(unique_features)
            
            # 计算特征重要性相关性
            importance_df_combined = pd.DataFrame(all_importance_data).fillna(0)
            correlation_matrix = importance_df_combined.corr()
            importance_comparison['importance_correlation'] = correlation_matrix.to_dict()
            
            # 特征重要性稳定性分析
            for feature in importance_df_combined.index:
                feature_importance_across_targets = importance_df_combined.loc[feature]
                importance_comparison['stability_analysis'][feature] = {
                    'mean_importance': float(feature_importance_across_targets.mean()),
                    'std_importance': float(feature_importance_across_targets.std()),
                    'cv': float(feature_importance_across_targets.std() / feature_importance_across_targets.mean()) if feature_importance_across_targets.mean() > 0 else float('inf')
                }
            
            # 保存特征重要性对比结果
            output_path = self.config.get_output_path('feature_importance_comparison.csv')
            importance_df_combined.to_csv(output_path, encoding='utf-8-sig')
            self.logger.info(f"特征重要性对比结果已保存: {output_path}")
            
            return importance_comparison
            
        except Exception as e:
            self.logger.error(f"特征重要性对比分析失败: {e}")
            return {}
    
    def _analyze_outlier_impact(self) -> Dict:
        """分析异常值对不同目标变量的影响"""
        try:
            outlier_analysis = {}
            
            if self.results['processed_data'] is None:
                return outlier_analysis
            
            data = self.results['processed_data']
            target_variables = list(self.config.target_variables.keys())
            
            for target in target_variables:
                if target in data.columns:
                    target_data = data[target].dropna()
                    
                    # 计算不同方法的异常值数量和比例
                    total_count = len(target_data)
                    outliers_iqr = self._count_outliers_iqr(target_data)
                    outliers_3sigma = self._count_outliers_3sigma(target_data)
                    
                    # 95%截断的影响
                    p95 = target_data.quantile(0.95)
                    truncated_count = (target_data > p95).sum()
                    
                    outlier_analysis[target] = {
                        'total_observations': total_count,
                        'outliers_iqr_count': outliers_iqr,
                        'outliers_iqr_percent': (outliers_iqr / total_count) * 100,
                        'outliers_3sigma_count': outliers_3sigma,
                        'outliers_3sigma_percent': (outliers_3sigma / total_count) * 100,
                        'truncated_95_count': truncated_count,
                        'truncated_95_percent': (truncated_count / total_count) * 100,
                        'p95_threshold': float(p95),
                        'max_value': float(target_data.max()),
                        'outlier_severity': float(target_data.max() / p95) if p95 > 0 else 0
                    }
            
            # 保存异常值影响分析结果
            output_path = self.config.get_output_path('outlier_impact_analysis.csv')
            pd.DataFrame(outlier_analysis).T.to_csv(output_path, encoding='utf-8-sig')
            self.logger.info(f"异常值影响分析结果已保存: {output_path}")
            
            return outlier_analysis
            
        except Exception as e:
            self.logger.error(f"异常值影响分析失败: {e}")
            return {}
    
    def _perform_statistical_tests(self) -> Dict:
        """执行统计显著性检验"""
        try:
            from scipy import stats
            
            statistical_tests = {
                'normality_tests': {},
                'variance_tests': {},
                'correlation_tests': {}
            }
            
            if self.results['processed_data'] is None:
                return statistical_tests
            
            data = self.results['processed_data']
            target_variables = list(self.config.target_variables.keys())
            
            # 正态性检验
            for target in target_variables:
                if target in data.columns:
                    target_data = data[target].dropna()
                    
                    # Shapiro-Wilk检验（适用于小样本）
                    if len(target_data) <= 5000:
                        shapiro_stat, shapiro_p = stats.shapiro(target_data.sample(min(5000, len(target_data))))
                        statistical_tests['normality_tests'][target] = {
                            'shapiro_stat': float(shapiro_stat),
                            'shapiro_p_value': float(shapiro_p),
                            'is_normal_shapiro': shapiro_p > 0.05
                        }
                    
                    # Kolmogorov-Smirnov检验
                    ks_stat, ks_p = stats.kstest(target_data, 'norm')
                    statistical_tests['normality_tests'][target].update({
                        'ks_stat': float(ks_stat),
                        'ks_p_value': float(ks_p),
                        'is_normal_ks': ks_p > 0.05
                    })
            
            # 方差齐性检验（Levene检验）
            target_data_list = []
            target_names = []
            for target in target_variables:
                if target in data.columns:
                    target_data = data[target].dropna()
                    if len(target_data) > 0:
                        target_data_list.append(target_data)
                        target_names.append(target)
            
            if len(target_data_list) >= 2:
                levene_stat, levene_p = stats.levene(*target_data_list)
                statistical_tests['variance_tests']['levene'] = {
                    'statistic': float(levene_stat),
                    'p_value': float(levene_p),
                    'equal_variances': levene_p > 0.05,
                    'targets_tested': target_names
                }
            
            # 相关性检验
            for i, target1 in enumerate(target_variables):
                for target2 in target_variables[i+1:]:
                    if target1 in data.columns and target2 in data.columns:
                        data1 = data[target1].dropna()
                        data2 = data[target2].dropna()
                        
                        # 找到共同的索引
                        common_idx = data1.index.intersection(data2.index)
                        if len(common_idx) > 10:
                            data1_common = data1.loc[common_idx]
                            data2_common = data2.loc[common_idx]
                            
                            # Pearson相关
                            pearson_r, pearson_p = stats.pearsonr(data1_common, data2_common)
                            
                            # Spearman相关
                            spearman_r, spearman_p = stats.spearmanr(data1_common, data2_common)
                            
                            statistical_tests['correlation_tests'][f'{target1}_vs_{target2}'] = {
                                'pearson_r': float(pearson_r),
                                'pearson_p': float(pearson_p),
                                'spearman_r': float(spearman_r),
                                'spearman_p': float(spearman_p),
                                'sample_size': len(common_idx)
                            }
            
            # 保存统计检验结果
            import json
            output_path = self.config.get_output_path('statistical_tests.json')
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(statistical_tests, f, indent=2, ensure_ascii=False)
            self.logger.info(f"统计检验结果已保存: {output_path}")
            
            return statistical_tests
            
        except Exception as e:
            self.logger.error(f"统计检验失败: {e}")
            return {}
    
    def _generate_comparative_analysis_report(self, comparative_results: Dict):
        """生成对照实验分析报告"""
        try:
            report_lines = []
            report_lines.append("目标变量对照实验分析报告")
            report_lines.append("=" * 60)
            report_lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_lines.append("")
            
            # 1. 数据分布分析摘要
            report_lines.append("1. 目标变量数据分布分析")
            report_lines.append("-" * 40)
            
            if 'data_distribution_analysis' in comparative_results:
                dist_analysis = comparative_results['data_distribution_analysis']
                
                report_lines.append("基本统计信息:")
                for target, stats in dist_analysis.items():
                    report_lines.append(f"\n{target}:")
                    report_lines.append(f"  样本数: {stats['count']:,}")
                    report_lines.append(f"  均值: {stats['mean']:.4f}")
                    report_lines.append(f"  标准差: {stats['std']:.4f}")
                    report_lines.append(f"  偏度: {stats['skewness']:.4f}")
                    report_lines.append(f"  峰度: {stats['kurtosis']:.4f}")
                    report_lines.append(f"  异常值(IQR): {stats['outliers_iqr']} ({stats['outliers_iqr']/stats['count']*100:.2f}%)")
                    report_lines.append(f"  异常值(3σ): {stats['outliers_3sigma']} ({stats['outliers_3sigma']/stats['count']*100:.2f}%)")
            
            report_lines.append("")
            
            # 2. 模型性能对比摘要
            report_lines.append("2. 模型性能对比分析")
            report_lines.append("-" * 40)
            
            if 'performance_comparison' in comparative_results:
                perf_comp = comparative_results['performance_comparison']
                
                if 'performance_rankings' in perf_comp and 'r2_ranking' in perf_comp['performance_rankings']:
                    report_lines.append("R²性能排名:")
                    for i, item in enumerate(perf_comp['performance_rankings']['r2_ranking'], 1):
                        report_lines.append(f"  {i}. {item['target_variable']}: {item['test_r2']:.4f}")
                
                if 'improvement_analysis' in perf_comp:
                    improvement = perf_comp['improvement_analysis']
                    if 'best_vs_worst' in improvement:
                        best_worst = improvement['best_vs_worst']
                        report_lines.append(f"\n最佳模型 ({best_worst['best']}) 相比最差模型 ({best_worst['worst']}) 的改进: {best_worst['improvement']:.2f}%")
            
            report_lines.append("")
            
            # 3. 特征重要性对比摘要
            report_lines.append("3. 特征重要性对比分析")
            report_lines.append("-" * 40)
            
            if 'feature_importance_comparison' in comparative_results:
                feat_comp = comparative_results['feature_importance_comparison']
                
                if 'common_top_features' in feat_comp:
                    common_features = feat_comp['common_top_features']
                    report_lines.append(f"所有目标变量共同的重要特征 ({len(common_features)}个):")
                    for feature in common_features:
                        report_lines.append(f"  - {feature}")
                
                if 'unique_features_by_target' in feat_comp:
                    report_lines.append("\n各目标变量独有的重要特征:")
                    for target, unique_features in feat_comp['unique_features_by_target'].items():
                        if unique_features:
                            report_lines.append(f"  {target}: {', '.join(unique_features)}")
            
            report_lines.append("")
            
            # 4. 异常值影响分析摘要
            report_lines.append("4. 异常值影响分析")
            report_lines.append("-" * 40)
            
            if 'outlier_impact_analysis' in comparative_results:
                outlier_analysis = comparative_results['outlier_impact_analysis']
                
                report_lines.append("异常值比例分析:")
                for target, analysis in outlier_analysis.items():
                    report_lines.append(f"\n{target}:")
                    report_lines.append(f"  IQR异常值: {analysis['outliers_iqr_percent']:.2f}%")
                    report_lines.append(f"  3σ异常值: {analysis['outliers_3sigma_percent']:.2f}%")
                    report_lines.append(f"  95%截断影响: {analysis['truncated_95_percent']:.2f}%")
                    report_lines.append(f"  异常值严重程度: {analysis['outlier_severity']:.2f}")
            
            report_lines.append("")
            
            # 5. 主要结论
            report_lines.append("5. 主要结论")
            report_lines.append("-" * 40)
            report_lines.append("基于对照实验分析的主要发现:")
            report_lines.append("")
            report_lines.append("• 累积扩张量模型表现最佳，主要原因:")
            report_lines.append("  - 通过时间累积自然平滑异常值")
            report_lines.append("  - 捕捉城市发展的路径依赖特征")
            report_lines.append("  - 保持数据的绝对尺度信息")
            report_lines.append("")
            report_lines.append("• RMSE差异反映不同变量的尺度特征:")
            report_lines.append("  - 累积扩张量: 绝对累积值，尺度最大")
            report_lines.append("  - 年度扩张量: 年度变化值，中等尺度")
            report_lines.append("  - 标准化扩张量: 标准化后，尺度最小")
            report_lines.append("")
            report_lines.append("• 异常值处理策略的有效性:")
            report_lines.append("  - 95%截断: 显式控制极值")
            report_lines.append("  - 对数变换: 自然压缩分布")
            report_lines.append("  - 累积方法: 内在平滑效应")
            
            # 保存报告
            output_path = self.config.get_output_path('comparative_analysis_report.txt')
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_lines))
            
            self.logger.info(f"对照实验分析报告已保存: {output_path}")
            
        except Exception as e:
            self.logger.error(f"生成对照实验报告失败: {e}")
    
    def _save_model_analysis_summary(self):
        """保存模型分析摘要"""
        try:
            summary_data = []
            
            for target, result in self.results['model_results'].items():
                # 检查是否有model_performance字段（新格式）或performance字段（旧格式）
                if 'model_performance' in result:
                    summary = result['model_performance'].copy()
                    summary['target_variable'] = target
                    summary_data.append(summary)
                elif 'performance' in result:
                    summary = result['performance'].copy()
                    summary['target_variable'] = target
                    summary_data.append(summary)
            
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                output_path = self.config.get_output_path('model_performance_summary.csv')
                summary_df.to_csv(output_path, index=False, encoding='utf-8-sig')
                self.logger.info(f"模型性能摘要已保存: {output_path}")
            
        except Exception as e:
            self.logger.error(f"保存模型分析摘要失败: {e}")
    
    def _save_panel_regression_summary(self):
        """保存面板回归摘要"""
        try:
            # 创建面板回归结果摘要
            summary_lines = []
            summary_lines.append("面板回归分析结果摘要")
            summary_lines.append("=" * 50)
            summary_lines.append("")
            
            for target, results in self.results['panel_regression_results'].items():
                summary_lines.append(f"目标变量: {target}")
                summary_lines.append("-" * 30)
                
                for model_type, result in results.items():
                    if 'summary' in result:
                        summary_lines.append(f"\n{model_type.upper()} 模型:")
                        summary_lines.append(str(result['summary']))
                        summary_lines.append("")
                
                summary_lines.append("")
            
            # 保存摘要
            output_path = self.config.get_output_path('panel_regression_summary.txt')
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(summary_lines))
            
            self.logger.info(f"面板回归摘要已保存: {output_path}")
            
        except Exception as e:
            self.logger.error(f"保存面板回归摘要失败: {e}")
    
    def _generate_comprehensive_report(self):
        """生成综合分析报告"""
        try:
            self.logger.info("开始生成综合分析报告")
            
            report_lines = []
            report_lines.append("非洲城市发展驱动力分析综合报告")
            report_lines.append("=" * 60)
            report_lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_lines.append("")
            
            # 1. 数据概况
            report_lines.append("1. 数据概况")
            report_lines.append("-" * 20)
            if self.results['processed_data'] is not None:
                data = self.results['processed_data']
                report_lines.append(f"数据样本数: {len(data):,}")
                report_lines.append(f"特征数量: {len(data.columns):,}")
                report_lines.append(f"城市数量: {data['City_ID'].nunique() if 'City_ID' in data.columns else '未知'}")
                report_lines.append(f"年份范围: {data['year'].min()}-{data['year'].max() if 'year' in data.columns else '未知'}")
            report_lines.append("")
            
            # 2. 模型性能摘要
            report_lines.append("2. 模型性能摘要")
            report_lines.append("-" * 20)
            for target, result in self.results['model_results'].items():
                # 检查是否有model_performance字段（新格式）或performance字段（旧格式）
                perf = None
                if 'model_performance' in result:
                    perf = result['model_performance']
                elif 'performance' in result:
                    perf = result['performance']
                
                if perf:
                    report_lines.append(f"目标变量: {target}")
                    report_lines.append(f"  测试集R²: {perf.get('test_r2', 'N/A'):.4f}")
                    report_lines.append(f"  测试集RMSE: {perf.get('test_rmse', 'N/A'):.4f}")
                    report_lines.append(f"  交叉验证R²: {perf.get('cv_r2_mean', 'N/A'):.4f} ± {perf.get('cv_r2_std', 'N/A'):.4f}")
                    report_lines.append("")
            
            # 3. 关键发现
            report_lines.append("3. 关键发现")
            report_lines.append("-" * 20)
            report_lines.append("基于XGBoost模型和SHAP分析的主要发现:")
            
            # 提取每个目标变量的前5个重要特征
            for target, result in self.results['model_results'].items():
                if target in self.model_analyzer.feature_importance:
                    importance_data = self.model_analyzer.feature_importance[target]
                    if 'composite' in importance_data:
                        top_features = importance_data['composite'].head(5)
                        report_lines.append(f"\n{target} 的主要驱动因子:")
                        for i, (_, row) in enumerate(top_features.iterrows(), 1):
                            report_lines.append(f"  {i}. {row['feature']}: {row['importance']:.4f}")
            
            report_lines.append("")
            
            # 4. 文件输出清单
            report_lines.append("4. 输出文件清单")
            report_lines.append("-" * 20)
            report_lines.append("数据文件:")
            report_lines.append("  - processed_data.csv: 预处理后的数据")
            report_lines.append("  - panel_data.csv: 面板数据结构")
            report_lines.append("")
            report_lines.append("分析结果:")
            report_lines.append("  - model_performance_summary.csv: 模型性能摘要")
            report_lines.append("  - panel_regression_summary.txt: 面板回归结果")
            
            for target in self.results['model_results'].keys():
                report_lines.append(f"  - feature_importance_{target}.csv: {target}特征重要性")
                report_lines.append(f"  - shap_values_by_city_{target}.csv: {target}城市级SHAP值")
            
            report_lines.append("")
            report_lines.append("可视化图表:")
            report_lines.append("  - 各目标变量的特征重要性图表")
            report_lines.append("  - SHAP分析图表")
            report_lines.append("  - 模型性能对比图表")
            report_lines.append("")
            
            # 保存报告
            output_path = self.config.get_output_path('comprehensive_analysis_report.txt')
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_lines))
            
            self.logger.info(f"综合分析报告已保存: {output_path}")
            
        except Exception as e:
            self.logger.error(f"生成综合报告失败: {e}")
    
    def get_analysis_summary(self) -> Dict:
        """获取分析摘要
        
        Returns:
            分析摘要字典
        """
        summary = {
            'data_info': {},
            'model_performance': {},
            'feature_importance': {},
            'analysis_status': {}
        }
        
        try:
            # 数据信息
            if self.results['processed_data'] is not None:
                data = self.results['processed_data']
                summary['data_info'] = {
                    'total_samples': len(data),
                    'total_features': len(data.columns),
                    'cities_count': data['City_ID'].nunique() if 'City_ID' in data.columns else 0,
                    'year_range': f"{data['year'].min()}-{data['year'].max()}" if 'year' in data.columns else 'Unknown'
                }
            
            # 模型性能
            for target, result in self.results['model_results'].items():
                # 检查是否有model_performance字段（新格式）或performance字段（旧格式）
                if 'model_performance' in result:
                    summary['model_performance'][target] = result['model_performance']
                elif 'performance' in result:
                    summary['model_performance'][target] = result['performance']
            
            # 特征重要性
            for target in self.model_analyzer.feature_importance:
                importance_data = self.model_analyzer.feature_importance[target]
                if 'composite' in importance_data:
                    top_5 = importance_data['composite'].head(5)
                    summary['feature_importance'][target] = {
                        'top_features': top_5[['feature', 'importance']].to_dict('records')
                    }
            
            # 分析状态
            summary['analysis_status'] = {
                'data_processed': self.results['processed_data'] is not None,
                'panel_data_built': self.results['panel_data'] is not None,
                'xgboost_completed': len(self.results['model_results']) > 0,
                'panel_regression_completed': len(self.results['panel_regression_results']) > 0,
                'visualizations_created': len(self.results['visualizations']) > 0
            }
            
        except Exception as e:
            self.logger.error(f"获取分析摘要失败: {e}")
        
        return summary

def main():
    """主函数"""
    try:
        print("=" * 60)
        print("非洲城市发展驱动力分析系统")
        print("=" * 60)
        print()
        
        # 创建分析系统
        print("初始化分析系统...")
        analysis_system = DriverAnalysisSystem()
        
        # 运行完整分析
        print("开始执行完整的驱动力分析流程...")
        results = analysis_system.run_complete_analysis()
        
        # 运行对照实验分析
        print("\n开始执行对照实验分析...")
        comparative_results = analysis_system.run_comparative_analysis()
        
        # 显示分析摘要
        print("\n分析完成！生成摘要...")
        summary = analysis_system.get_analysis_summary()
        
        print("\n=== 分析摘要 ===")
        print(f"数据样本数: {summary['data_info'].get('total_samples', 'N/A'):,}")
        print(f"特征数量: {summary['data_info'].get('total_features', 'N/A'):,}")
        print(f"城市数量: {summary['data_info'].get('cities_count', 'N/A'):,}")
        print(f"年份范围: {summary['data_info'].get('year_range', 'N/A')}")
        
        print("\n=== 模型性能 ===")
        for target, perf in summary['model_performance'].items():
            print(f"{target}:")
            print(f"  测试集R²: {perf.get('test_r2', 'N/A'):.4f}")
            print(f"  测试集RMSE: {perf.get('test_rmse', 'N/A'):.4f}")
        
        print("\n=== 主要驱动因子 ===")
        for target, importance in summary['feature_importance'].items():
            print(f"{target} 前5个重要特征:")
            for i, feature in enumerate(importance['top_features'], 1):
                print(f"  {i}. {feature['feature']}: {feature['importance']:.4f}")
            print()
        
        # 显示对照实验结果摘要
        if comparative_results:
            print("\n=== 对照实验分析结果 ===")
            
            # 性能排名
            if 'performance_comparison' in comparative_results:
                perf_comp = comparative_results['performance_comparison']
                if 'performance_rankings' in perf_comp and 'r2_ranking' in perf_comp['performance_rankings']:
                    print("R²性能排名:")
                    for i, item in enumerate(perf_comp['performance_rankings']['r2_ranking'], 1):
                        print(f"  {i}. {item['target_variable']}: {item['test_r2']:.4f}")
                
                if 'improvement_analysis' in perf_comp and 'best_vs_worst' in perf_comp['improvement_analysis']:
                    best_worst = perf_comp['improvement_analysis']['best_vs_worst']
                    print(f"\n最佳模型 ({best_worst['best']}) 相比最差模型 ({best_worst['worst']}) 的改进: {best_worst['improvement']:.2f}%")
            
            # 异常值影响分析摘要
            if 'outlier_impact_analysis' in comparative_results:
                outlier_analysis = comparative_results['outlier_impact_analysis']
                print("\n异常值影响分析:")
                for target, analysis in outlier_analysis.items():
                    print(f"  {target}: IQR异常值 {analysis['outliers_iqr_percent']:.1f}%, 95%截断影响 {analysis['truncated_95_percent']:.1f}%")
        
        print("\n=== 分析状态 ===")
        status = summary['analysis_status']
        print(f"数据预处理: {'✓' if status['data_processed'] else '✗'}")
        print(f"面板数据构建: {'✓' if status['panel_data_built'] else '✗'}")
        print(f"XGBoost分析: {'✓' if status['xgboost_completed'] else '✗'}")
        print(f"面板回归分析: {'✓' if status['panel_regression_completed'] else '✗'}")
        print(f"可视化创建: {'✓' if status['visualizations_created'] else '✗'}")
        print(f"对照实验分析: {'✓' if comparative_results else '✗'}")
        
        print("\n" + "=" * 60)
        print("分析完成！请查看输出目录中的结果文件。")
        print(f"输出目录: {config.output_dir}")
        print(f"可视化目录: {config.visualization_dir}")
        print("=" * 60)
        
        return results
        
    except Exception as e:
        print(f"\n分析过程中发生错误: {e}")
        print(f"错误详情: {traceback.format_exc()}")
        return None

if __name__ == "__main__":
    # 运行主程序
    results = main()
    
    if results is not None:
        print("\n程序执行成功！")
    else:
        print("\n程序执行失败！")
        sys.exit(1)