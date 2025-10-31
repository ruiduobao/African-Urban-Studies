# -*- coding: utf-8 -*-
"""
可视化模块
负责创建各种图表和可视化分析结果

作者: 驱动力分析系统
创建时间: 2025年
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging
import warnings
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from matplotlib.patches import Patch
import shap
from scipy.stats import pearsonr

from config import config
from utils import format_number

# 忽略警告
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class Visualizer:
    """可视化类，负责创建各种图表"""
    
    def __init__(self, config_obj=None):
        """初始化可视化器
        
        Args:
            config_obj: 配置对象，默认使用全局配置
        """
        self.config = config_obj or config
        self.logger = logging.getLogger(__name__)
        
        # 设置可视化样式
        self._setup_style()
        
    def _setup_style(self):
        """设置可视化样式"""
        # 设置seaborn样式
        sns.set_style("whitegrid")
        sns.set_palette(self.config.visualization_config['color_palette'])
        
        # 设置matplotlib参数
        plt.rcParams['figure.figsize'] = self.config.visualization_config['figure_size']
        plt.rcParams['figure.dpi'] = self.config.visualization_config['dpi']
        plt.rcParams['savefig.dpi'] = self.config.visualization_config['dpi']
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['axes.labelsize'] = 10
        plt.rcParams['xtick.labelsize'] = 9
        plt.rcParams['ytick.labelsize'] = 9
        plt.rcParams['legend.fontsize'] = 9
    
    def plot_feature_importance_bar(self, 
                                   importance_df: pd.DataFrame,
                                   title: str = "特征重要性排序",
                                   top_n: int = 20,
                                   figsize: Tuple[int, int] = None) -> plt.Figure:
        """绘制特征重要性条形图
        
        Args:
            importance_df: 特征重要性数据框
            title: 图表标题
            top_n: 显示前N个特征
            figsize: 图形大小
        
        Returns:
            matplotlib图形对象
        """
        if figsize is None:
            figsize = (12, 8)
        
        # 选择前N个特征
        top_features = importance_df.head(top_n).copy()
        
        # 创建图形
        fig, ax = plt.subplots(figsize=figsize)
        
        # 绘制条形图
        bars = ax.barh(range(len(top_features)), 
                      top_features['importance'], 
                      color=sns.color_palette("viridis", len(top_features)))
        
        # 设置标签
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'])
        ax.set_xlabel('重要性分数')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 添加数值标签
        for i, (bar, value) in enumerate(zip(bars, top_features['importance'])):
            ax.text(value + max(top_features['importance']) * 0.01, 
                   i, f'{value:.3f}', 
                   va='center', fontsize=8)
        
        # 反转y轴使最重要的特征在顶部
        ax.invert_yaxis()
        
        # 调整布局
        plt.tight_layout()
        
        return fig
    
    def plot_feature_importance_comparison(self, 
                                         importance_dict: Dict[str, pd.DataFrame],
                                         title: str = "特征重要性方法对比",
                                         top_n: int = 15) -> plt.Figure:
        """绘制多种方法的特征重要性对比图
        
        Args:
            importance_dict: 重要性方法字典
            title: 图表标题
            top_n: 显示前N个特征
        
        Returns:
            matplotlib图形对象
        """
        # 获取所有特征的并集
        all_features = set()
        for df in importance_dict.values():
            if 'feature' in df.columns:
                all_features.update(df['feature'].head(top_n).tolist())
        
        # 创建对比矩阵
        comparison_data = []
        
        for feature in all_features:
            feature_data = {'feature': feature}
            for method, df in importance_dict.items():
                if 'feature' in df.columns:
                    feature_row = df[df['feature'] == feature]
                    if not feature_row.empty:
                        # 标准化重要性分数
                        max_importance = df['importance'].max()
                        normalized_score = feature_row['importance'].iloc[0] / max_importance if max_importance > 0 else 0
                        feature_data[method] = normalized_score
                    else:
                        feature_data[method] = 0
            comparison_data.append(feature_data)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        if comparison_df.empty:
            self.logger.warning("没有可比较的特征重要性数据")
            return plt.figure()
        
        # 按平均重要性排序
        method_cols = [col for col in comparison_df.columns if col != 'feature']
        comparison_df['mean_importance'] = comparison_df[method_cols].mean(axis=1)
        comparison_df = comparison_df.sort_values('mean_importance', ascending=False).head(top_n)
        
        # 创建热力图
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 准备热力图数据
        heatmap_data = comparison_df.set_index('feature')[method_cols]
        
        # 绘制热力图
        sns.heatmap(heatmap_data, 
                   annot=True, 
                   fmt='.3f', 
                   cmap='YlOrRd', 
                   ax=ax,
                   cbar_kws={'label': '标准化重要性分数'})
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('重要性计算方法')
        ax.set_ylabel('特征名称')
        
        plt.tight_layout()
        
        return fig
    
    def plot_category_importance_pie(self, 
                                   categorized_importance: Dict[str, pd.DataFrame],
                                   title: str = "驱动因子类别重要性分布") -> plt.Figure:
        """绘制类别重要性饼图
        
        Args:
            categorized_importance: 按类别分组的重要性字典
            title: 图表标题
        
        Returns:
            matplotlib图形对象
        """
        # 计算每个类别的总重要性
        category_totals = {}
        for category, df in categorized_importance.items():
            if not df.empty and 'importance' in df.columns:
                category_totals[category] = df['importance'].sum()
        
        if not category_totals:
            self.logger.warning("没有可绘制的类别重要性数据")
            return plt.figure()
        
        # 创建饼图
        fig, ax = plt.subplots(figsize=(10, 8))
        
        categories = list(category_totals.keys())
        values = list(category_totals.values())
        
        # 设置颜色
        colors = sns.color_palette("Set3", len(categories))
        
        # 绘制饼图
        wedges, texts, autotexts = ax.pie(values, 
                                         labels=categories,
                                         autopct='%1.1f%%',
                                         colors=colors,
                                         startangle=90,
                                         explode=[0.05] * len(categories))
        
        # 设置标题
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        # 添加图例
        legend_labels = [f'{cat}: {val:.3f}' for cat, val in category_totals.items()]
        ax.legend(wedges, legend_labels, 
                 title="类别重要性",
                 loc="center left", 
                 bbox_to_anchor=(1, 0, 0.5, 1))
        
        plt.tight_layout()
        
        return fig
    
    def plot_category_importance_bar(self, 
                                   categorized_importance: Dict[str, pd.DataFrame],
                                   title: str = "各类别平均重要性对比") -> plt.Figure:
        """绘制类别重要性条形图
        
        Args:
            categorized_importance: 按类别分组的重要性字典
            title: 图表标题
        
        Returns:
            matplotlib图形对象
        """
        # 计算每个类别的统计量
        category_stats = []
        
        for category, df in categorized_importance.items():
            if not df.empty and 'importance' in df.columns:
                stats = {
                    'category': category,
                    'mean': df['importance'].mean(),
                    'sum': df['importance'].sum(),
                    'count': len(df),
                    'std': df['importance'].std()
                }
                category_stats.append(stats)
        
        if not category_stats:
            self.logger.warning("没有可绘制的类别统计数据")
            return plt.figure()
        
        stats_df = pd.DataFrame(category_stats)
        stats_df = stats_df.sort_values('mean', ascending=True)
        
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 左图：平均重要性
        bars1 = ax1.barh(stats_df['category'], stats_df['mean'], 
                        color=sns.color_palette("viridis", len(stats_df)))
        ax1.set_xlabel('平均重要性')
        ax1.set_title('各类别平均重要性')
        
        # 添加数值标签
        for bar, value in zip(bars1, stats_df['mean']):
            ax1.text(value + max(stats_df['mean']) * 0.01, 
                    bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', 
                    va='center', fontsize=9)
        
        # 右图：总重要性
        bars2 = ax2.barh(stats_df['category'], stats_df['sum'], 
                        color=sns.color_palette("plasma", len(stats_df)))
        ax2.set_xlabel('总重要性')
        ax2.set_title('各类别总重要性')
        
        # 添加数值标签
        for bar, value in zip(bars2, stats_df['sum']):
            ax2.text(value + max(stats_df['sum']) * 0.01, 
                    bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', 
                    va='center', fontsize=9)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_shap_summary(self, 
                         shap_values: np.ndarray,
                         feature_data: pd.DataFrame,
                         title: str = "SHAP值摘要图",
                         max_display: int = 20) -> plt.Figure:
        """绘制SHAP摘要图
        
        Args:
            shap_values: SHAP值数组
            feature_data: 特征数据
            title: 图表标题
            max_display: 最大显示特征数
        
        Returns:
            matplotlib图形对象
        """
        try:
            fig = plt.figure(figsize=(12, 8))
            
            # 绘制SHAP摘要图 - 移除ax参数，使用show=False
            shap.summary_plot(shap_values, feature_data, 
                            max_display=max_display, 
                            show=False)
            
            # 获取当前轴并设置标题
            ax = plt.gca()
            ax.set_title(title, fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            self.logger.error(f"绘制SHAP摘要图失败: {e}")
            return plt.figure()
    
    def plot_shap_waterfall(self, 
                           shap_values: np.ndarray,
                           feature_data: pd.DataFrame,
                           base_value: float,
                           sample_idx: int = 0,
                           title: str = "SHAP瀑布图") -> plt.Figure:
        """绘制SHAP瀑布图
        
        Args:
            shap_values: SHAP值数组
            feature_data: 特征数据
            base_value: 基础值
            sample_idx: 样本索引
            title: 图表标题
        
        Returns:
            matplotlib图形对象
        """
        try:
            fig = plt.figure(figsize=(12, 8))
            
            # 创建SHAP Explanation对象
            explanation = shap.Explanation(
                values=shap_values[sample_idx],
                base_values=base_value,
                data=feature_data.iloc[sample_idx],
                feature_names=feature_data.columns.tolist()
            )
            
            # 绘制瀑布图 - 移除ax参数，使用show=False
            shap.waterfall_plot(explanation, show=False)
            
            # 获取当前轴并设置标题
            ax = plt.gca()
            ax.set_title(f"{title} (样本 {sample_idx})", fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            self.logger.error(f"绘制SHAP瀑布图失败: {e}")
            return plt.figure()
    
    def plot_model_performance_comparison(self, 
                                        performance_df: pd.DataFrame,
                                        title: str = "模型性能对比") -> plt.Figure:
        """绘制模型性能对比图
        
        Args:
            performance_df: 性能数据框
            title: 图表标题
        
        Returns:
            matplotlib图形对象
        """
        if performance_df.empty:
            self.logger.warning("没有可绘制的性能数据")
            return plt.figure()
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # R²对比
        if 'test_r2' in performance_df.columns:
            ax1 = axes[0, 0]
            bars = ax1.bar(performance_df['target_variable'], performance_df['test_r2'],
                          color=sns.color_palette("viridis", len(performance_df)))
            ax1.set_title('测试集R²')
            ax1.set_ylabel('R²分数')
            ax1.tick_params(axis='x', rotation=45)
            
            # 添加数值标签
            for bar, value in zip(bars, performance_df['test_r2']):
                if not pd.isna(value):
                    ax1.text(bar.get_x() + bar.get_width()/2, value + 0.01, 
                            f'{value:.3f}', ha='center', va='bottom')
        
        # RMSE对比
        if 'test_rmse' in performance_df.columns:
            ax2 = axes[0, 1]
            bars = ax2.bar(performance_df['target_variable'], performance_df['test_rmse'],
                          color=sns.color_palette("plasma", len(performance_df)))
            ax2.set_title('测试集RMSE')
            ax2.set_ylabel('RMSE')
            ax2.tick_params(axis='x', rotation=45)
            
            # 添加数值标签
            for bar, value in zip(bars, performance_df['test_rmse']):
                if not pd.isna(value):
                    ax2.text(bar.get_x() + bar.get_width()/2, value + max(performance_df['test_rmse']) * 0.01, 
                            f'{value:.3f}', ha='center', va='bottom')
        
        # 交叉验证R²
        if 'cv_r2_mean' in performance_df.columns:
            ax3 = axes[1, 0]
            bars = ax3.bar(performance_df['target_variable'], performance_df['cv_r2_mean'],
                          yerr=performance_df.get('cv_r2_std', 0),
                          color=sns.color_palette("cividis", len(performance_df)),
                          capsize=5)
            ax3.set_title('交叉验证R²')
            ax3.set_ylabel('CV R²分数')
            ax3.tick_params(axis='x', rotation=45)
        
        # 过拟合分析
        if 'overfitting_score' in performance_df.columns:
            ax4 = axes[1, 1]
            colors = ['red' if x > 0.1 else 'green' for x in performance_df['overfitting_score']]
            bars = ax4.bar(performance_df['target_variable'], performance_df['overfitting_score'],
                          color=colors, alpha=0.7)
            ax4.set_title('过拟合分析')
            ax4.set_ylabel('过拟合分数 (训练R² - 测试R²)')
            ax4.tick_params(axis='x', rotation=45)
            ax4.axhline(y=0.1, color='red', linestyle='--', alpha=0.5, label='过拟合阈值')
            ax4.legend()
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_correlation_matrix(self, 
                              importance_dict: Dict[str, pd.DataFrame],
                              title: str = "特征重要性方法相关性") -> plt.Figure:
        """绘制特征重要性方法相关性矩阵
        
        Args:
            importance_dict: 重要性方法字典
            title: 图表标题
        
        Returns:
            matplotlib图形对象
        """
        # 获取共同特征
        common_features = None
        for df in importance_dict.values():
            if 'feature' in df.columns:
                features = set(df['feature'].tolist())
                if common_features is None:
                    common_features = features
                else:
                    common_features = common_features.intersection(features)
        
        if not common_features:
            self.logger.warning("没有共同特征用于相关性分析")
            return plt.figure()
        
        # 创建相关性矩阵
        correlation_data = {}
        
        for method, df in importance_dict.items():
            if 'feature' in df.columns:
                method_importance = {}
                for feature in common_features:
                    feature_row = df[df['feature'] == feature]
                    if not feature_row.empty:
                        method_importance[feature] = feature_row['importance'].iloc[0]
                    else:
                        method_importance[feature] = 0
                correlation_data[method] = method_importance
        
        correlation_df = pd.DataFrame(correlation_data)
        
        if correlation_df.empty:
            return plt.figure()
        
        # 计算相关系数
        corr_matrix = correlation_df.corr()
        
        # 创建热力图
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制相关性热力图
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   annot=True, 
                   fmt='.3f', 
                   cmap='coolwarm', 
                   center=0,
                   square=True,
                   ax=ax,
                   cbar_kws={'label': '相关系数'})
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        return fig
    
    def save_figure(self, fig: plt.Figure, filename: str, 
                   save_dir: Path = None, formats: List[str] = None):
        """保存图形
        
        Args:
            fig: matplotlib图形对象
            filename: 文件名（不含扩展名）
            save_dir: 保存目录
            formats: 保存格式列表
        """
        if save_dir is None:
            save_dir = self.config.visualization_dir
        
        if formats is None:
            formats = [self.config.visualization_config['save_format']]
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for fmt in formats:
            filepath = save_dir / f"{filename}.{fmt}"
            try:
                fig.savefig(filepath, 
                           dpi=self.config.visualization_config['dpi'],
                           bbox_inches='tight',
                           facecolor='white')
                self.logger.info(f"图形已保存: {filepath}")
            except Exception as e:
                self.logger.error(f"保存图形失败 {filepath}: {e}")
    
    def create_comprehensive_report_plots(self, 
                                         model_analyzer,
                                         target_name: str) -> Dict[str, plt.Figure]:
        """创建综合报告图表
        
        Args:
            model_analyzer: 模型分析器对象
            target_name: 目标变量名称
        
        Returns:
            图表字典
        """
        plots = {}
        
        try:
            # 1. 特征重要性条形图
            if target_name in model_analyzer.feature_importance:
                importance_data = model_analyzer.feature_importance[target_name]
                
                # 综合重要性条形图
                if 'composite' in importance_data:
                    plots['feature_importance_bar'] = self.plot_feature_importance_bar(
                        importance_data['composite'],
                        title=f"{target_name} - 综合特征重要性排序"
                    )
                
                # 方法对比图
                if len(importance_data) > 1:
                    plots['importance_comparison'] = self.plot_feature_importance_comparison(
                        importance_data,
                        title=f"{target_name} - 特征重要性方法对比"
                    )
                
                # 相关性矩阵
                plots['correlation_matrix'] = self.plot_correlation_matrix(
                    importance_data,
                    title=f"{target_name} - 重要性方法相关性"
                )
            
            # 2. SHAP分析图
            if target_name in model_analyzer.shap_values:
                shap_data = model_analyzer.shap_values[target_name]
                
                # SHAP摘要图
                plots['shap_summary'] = self.plot_shap_summary(
                    shap_data['shap_values'],
                    shap_data['data'],
                    title=f"{target_name} - SHAP值摘要"
                )
                
                # SHAP瀑布图（第一个样本）
                if len(shap_data['shap_values']) > 0:
                    plots['shap_waterfall'] = self.plot_shap_waterfall(
                        shap_data['shap_values'],
                        shap_data['data'],
                        shap_data['base_value'],
                        sample_idx=0,
                        title=f"{target_name} - SHAP瀑布图"
                    )
            
            self.logger.info(f"为 {target_name} 创建了 {len(plots)} 个图表")
            
        except Exception as e:
            self.logger.error(f"创建综合报告图表失败: {e}")
        
        return plots
    
    def save_all_plots(self, plots: Dict[str, plt.Figure], 
                      prefix: str = "", save_dir: Path = None):
        """保存所有图表
        
        Args:
            plots: 图表字典
            prefix: 文件名前缀
            save_dir: 保存目录
        """
        for plot_name, fig in plots.items():
            filename = f"{prefix}_{plot_name}" if prefix else plot_name
            self.save_figure(fig, filename, save_dir)
            plt.close(fig)  # 关闭图形以释放内存
        
        self.logger.info(f"已保存 {len(plots)} 个图表")