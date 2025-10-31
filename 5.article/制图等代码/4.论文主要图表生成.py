#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
论文主要图表生成脚本

功能说明：
1. 生成论文中的所有主要图表
2. 统一图表样式和格式
3. 自动保存为高质量图片
4. 生成图表说明文档

作者：研究团队
日期：2025年
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 导入自定义可视化模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 由于文件名包含数字前缀，需要使用importlib动态导入
import importlib.util

# 动态导入时空分析模块
spec1 = importlib.util.spec_from_file_location("时空分析图表生成", "1.时空分析图表生成.py")
module1 = importlib.util.module_from_spec(spec1)
spec1.loader.exec_module(module1)
UrbanSpatioTemporalVisualizer = getattr(module1, 'AfricanUrbanAnalysisPlotter', None)

# 动态导入聚类分析模块
spec2 = importlib.util.spec_from_file_location("聚类分析可视化", "2.聚类分析可视化.py")
module2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(module2)
UrbanClusteringVisualizer = getattr(module2, 'UrbanClusteringVisualizer', None)

# 动态导入驱动力分析模块
spec3 = importlib.util.spec_from_file_location("驱动力分析可视化", "3.驱动力分析可视化.py")
module3 = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(module3)
UrbanDrivingForceVisualizer = getattr(module3, 'UrbanDrivingForceVisualizer', None)

# 设置全局图表样式
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['xtick.direction'] = 'out'
plt.rcParams['ytick.direction'] = 'out'
plt.rcParams['figure.dpi'] = 300
sns.set_palette("husl")

class PaperFigureGenerator:
    """
    论文图表生成器
    """
    
    def __init__(self, output_dir="./paper_figures", data_dir="../"):
        self.output_dir = output_dir
        self.data_dir = data_dir
        self.figure_info = []
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 初始化可视化器
        self.spatio_temporal_viz = UrbanSpatioTemporalVisualizer(output_dir)
        self.clustering_viz = UrbanClusteringVisualizer(output_dir)
        self.driving_force_viz = UrbanDrivingForceVisualizer(output_dir)
        
        print(f"论文图表将保存至: {os.path.abspath(output_dir)}")
        
    def generate_figure_1_overview(self):
        """
        生成图1：非洲城市扩张总览图
        """
        print("\n正在生成图1：非洲城市扩张总览图...")
        
        try:
            # 数据文件路径
            impervious_data = os.path.join(self.data_dir, "2.制图/step1.统计不透水面面积/impervious_area_statistics.csv")
            centroid_data = os.path.join(self.data_dir, "1.数据处理和数据提取/计算不透水面转移重心/centroid_results.csv")
            
            # 生成总览图
            save_path = os.path.join(self.output_dir, "Figure_1_Africa_Urban_Overview.png")
            self.spatio_temporal_viz.plot_africa_overview(impervious_data, centroid_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 1',
                'title': 'Overview of African Urban Expansion (1972-2024)',
                'description': 'Spatial and temporal patterns of impervious surface expansion across Africa',
                'file_path': save_path,
                'data_sources': [impervious_data, centroid_data]
            })
            
            print("✓ 图1生成完成")
            
        except Exception as e:
            print(f"✗ 图1生成失败: {e}")
            
    def generate_figure_2_temporal_trends(self):
        """
        生成图2：时间变化趋势图
        """
        print("\n正在生成图2：时间变化趋势图...")
        
        try:
            # 数据文件路径
            time_series_data = os.path.join(self.data_dir, "1.数据处理和数据提取/计算每个城市不透水面变化情况/expansion_intensity_results.csv")
            
            # 生成时间趋势图
            save_path = os.path.join(self.output_dir, "Figure_2_Temporal_Trends.png")
            self.spatio_temporal_viz.plot_temporal_analysis(time_series_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 2',
                'title': 'Temporal Trends of Urban Expansion in Africa',
                'description': 'Multi-scale temporal analysis of urban growth patterns and intensity',
                'file_path': save_path,
                'data_sources': [time_series_data]
            })
            
            print("✓ 图2生成完成")
            
        except Exception as e:
            print(f"✗ 图2生成失败: {e}")
            
    def generate_figure_3_spatial_patterns(self):
        """
        生成图3：空间格局分析图
        """
        print("\n正在生成图3：空间格局分析图...")
        
        try:
            # 数据文件路径
            gini_data = os.path.join(self.data_dir, "1.数据处理和数据提取/计算时间增长的基尼系数/gini_coefficient_results.csv")
            division_data = os.path.join(self.data_dir, "1.数据处理和数据提取/计算基础属性/计算景观指数/division_index_results.csv")
            
            # 生成空间格局图
            save_path = os.path.join(self.output_dir, "Figure_3_Spatial_Patterns.png")
            self.spatio_temporal_viz.plot_spatial_analysis(gini_data, division_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 3',
                'title': 'Spatial Patterns and Heterogeneity of Urban Expansion',
                'description': 'Analysis of spatial concentration and fragmentation patterns',
                'file_path': save_path,
                'data_sources': [gini_data, division_data]
            })
            
            print("✓ 图3生成完成")
            
        except Exception as e:
            print(f"✗ 图3生成失败: {e}")
            
    def generate_figure_4_centroid_migration(self):
        """
        生成图4：重心转移轨迹图
        """
        print("\n正在生成图4：重心转移轨迹图...")
        
        try:
            # 数据文件路径
            centroid_data = os.path.join(self.data_dir, "1.数据处理和数据提取/计算不透水面转移重心/centroid_results.csv")
            ellipse_data = os.path.join(self.data_dir, "1.数据处理和数据提取/计算不透水面转移重心/standard_ellipse_results.csv")
            
            # 生成重心转移图
            save_path = os.path.join(self.output_dir, "Figure_4_Centroid_Migration.png")
            self.spatio_temporal_viz.plot_centroid_migration(centroid_data, ellipse_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 4',
                'title': 'Centroid Migration and Standard Deviational Ellipses',
                'description': 'Spatial trajectory and directional trends of urban expansion',
                'file_path': save_path,
                'data_sources': [centroid_data, ellipse_data]
            })
            
            print("✓ 图4生成完成")
            
        except Exception as e:
            print(f"✗ 图4生成失败: {e}")
            
    def generate_figure_5_clustering_results(self):
        """
        生成图5：聚类分析结果图
        """
        print("\n正在生成图5：聚类分析结果图...")
        
        try:
            # 数据文件路径
            cluster_data = os.path.join(self.data_dir, "3.聚类/clustering_results.csv")
            
            # 生成聚类结果图
            save_path = os.path.join(self.output_dir, "Figure_5_Clustering_Results.png")
            self.clustering_viz.plot_cluster_overview(cluster_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 5',
                'title': 'Urban Development Type Classification Results',
                'description': 'Clustering analysis of African cities based on expansion characteristics',
                'file_path': save_path,
                'data_sources': [cluster_data]
            })
            
            print("✓ 图5生成完成")
            
        except Exception as e:
            print(f"✗ 图5生成失败: {e}")
            
    def generate_figure_6_cluster_characteristics(self):
        """
        生成图6：聚类特征对比图
        """
        print("\n正在生成图6：聚类特征对比图...")
        
        try:
            # 数据文件路径
            cluster_data = os.path.join(self.data_dir, "3.聚类/clustering_results.csv")
            
            # 生成特征对比图
            save_path = os.path.join(self.output_dir, "Figure_6_Cluster_Characteristics.png")
            self.clustering_viz.plot_cluster_characteristics(cluster_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 6',
                'title': 'Detailed Characteristics of Urban Development Clusters',
                'description': 'Comparative analysis of morphological and temporal features by cluster',
                'file_path': save_path,
                'data_sources': [cluster_data]
            })
            
            print("✓ 图6生成完成")
            
        except Exception as e:
            print(f"✗ 图6生成失败: {e}")
            
    def generate_figure_7_lei_analysis(self):
        """
        生成图7：LEI分析图
        """
        print("\n正在生成图7：LEI分析图...")
        
        try:
            # 数据文件路径
            lei_data = os.path.join(self.data_dir, "1.数据处理和数据提取/计算LEI/lei_results.csv")
            
            # 生成LEI分析图
            save_path = os.path.join(self.output_dir, "Figure_7_LEI_Analysis.png")
            self.clustering_viz.plot_lei_analysis(lei_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 7',
                'title': 'Landscape Expansion Index (LEI) Analysis',
                'description': 'Analysis of urban expansion types: infilling, edge expansion, and outlying development',
                'file_path': save_path,
                'data_sources': [lei_data]
            })
            
            print("✓ 图7生成完成")
            
        except Exception as e:
            print(f"✗ 图7生成失败: {e}")
            
    def generate_figure_8_driving_forces(self):
        """
        生成图8：驱动力分析图
        """
        print("\n正在生成图8：驱动力分析图...")
        
        try:
            # 数据文件路径
            panel_data = os.path.join(self.data_dir, "4.驱动力分析/panel_data_results.csv")
            
            # 生成驱动力分析图
            save_path = os.path.join(self.output_dir, "Figure_8_Driving_Forces.png")
            self.driving_force_viz.plot_driving_factors_importance(panel_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 8',
                'title': 'Driving Forces of Urban Expansion',
                'description': 'Importance ranking and correlation analysis of driving factors',
                'file_path': save_path,
                'data_sources': [panel_data]
            })
            
            print("✓ 图8生成完成")
            
        except Exception as e:
            print(f"✗ 图8生成失败: {e}")
            
    def generate_figure_9_spatial_heterogeneity(self):
        """
        生成图9：空间异质性分析图
        """
        print("\n正在生成图9：空间异质性分析图...")
        
        try:
            # 数据文件路径
            spatial_data = os.path.join(self.data_dir, "4.驱动力分析/spatial_analysis_results.csv")
            
            # 生成空间异质性图
            save_path = os.path.join(self.output_dir, "Figure_9_Spatial_Heterogeneity.png")
            self.driving_force_viz.plot_spatial_heterogeneity(spatial_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 9',
                'title': 'Spatial Heterogeneity of Driving Forces',
                'description': 'Regional differences and geographic variations in driving mechanisms',
                'file_path': save_path,
                'data_sources': [spatial_data]
            })
            
            print("✓ 图9生成完成")
            
        except Exception as e:
            print(f"✗ 图9生成失败: {e}")
            
    def generate_figure_10_temporal_dynamics(self):
        """
        生成图10：时变驱动力动态图
        """
        print("\n正在生成图10：时变驱动力动态图...")
        
        try:
            # 数据文件路径
            time_series_data = os.path.join(self.data_dir, "4.驱动力分析/time_series_results.csv")
            
            # 生成时变动态图
            save_path = os.path.join(self.output_dir, "Figure_10_Temporal_Dynamics.png")
            self.driving_force_viz.plot_temporal_dynamics(time_series_data, save_path)
            
            # 记录图表信息
            self.figure_info.append({
                'figure_number': 'Figure 10',
                'title': 'Temporal Dynamics of Driving Forces',
                'description': 'Evolution and lag effects of driving factors over time',
                'file_path': save_path,
                'data_sources': [time_series_data]
            })
            
            print("✓ 图10生成完成")
            
        except Exception as e:
            print(f"✗ 图10生成失败: {e}")
            
    def generate_supplementary_figures(self):
        """
        生成补充图表
        """
        print("\n正在生成补充图表...")
        
        try:
            # 生成案例研究图
            case_data = os.path.join(self.data_dir, "3.聚类/representative_cities.csv")
            if os.path.exists(case_data):
                save_path = os.path.join(self.output_dir, "Figure_S1_Case_Studies.png")
                self.clustering_viz.plot_case_studies(case_data, save_path)
                
                self.figure_info.append({
                    'figure_number': 'Figure S1',
                    'title': 'Representative Cities Case Studies',
                    'description': 'Detailed analysis of typical cities from each development cluster',
                    'file_path': save_path,
                    'data_sources': [case_data]
                })
            
            # 生成驱动机制网络图
            mechanism_data = os.path.join(self.data_dir, "4.驱动力分析/mechanism_analysis_results.csv")
            if os.path.exists(mechanism_data):
                save_path = os.path.join(self.output_dir, "Figure_S2_Driving_Mechanism.png")
                self.driving_force_viz.plot_driving_mechanism_network(mechanism_data, save_path)
                
                self.figure_info.append({
                    'figure_number': 'Figure S2',
                    'title': 'Driving Mechanism Network Analysis',
                    'description': 'Network analysis of factor interactions and causal pathways',
                    'file_path': save_path,
                    'data_sources': [mechanism_data]
                })
            
            print("✓ 补充图表生成完成")
            
        except Exception as e:
            print(f"✗ 补充图表生成失败: {e}")
            
    def generate_figure_captions(self):
        """
        生成图表说明文档
        """
        print("\n正在生成图表说明文档...")
        
        caption_file = os.path.join(self.output_dir, "Figure_Captions.txt")
        
        with open(caption_file, 'w', encoding='utf-8') as f:
            f.write("FIGURE CAPTIONS\n")
            f.write("=" * 50 + "\n\n")
            
            for fig_info in self.figure_info:
                f.write(f"{fig_info['figure_number']}: {fig_info['title']}\n")
                f.write(f"Description: {fig_info['description']}\n")
                f.write(f"File: {os.path.basename(fig_info['file_path'])}\n")
                f.write(f"Data Sources: {', '.join([os.path.basename(src) for src in fig_info['data_sources']])}\n")
                f.write("-" * 30 + "\n\n")
            
            f.write(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total figures: {len(self.figure_info)}\n")
        
        print(f"✓ 图表说明文档已保存至: {caption_file}")
        
    def create_figure_summary_table(self):
        """
        创建图表汇总表
        """
        print("\n正在创建图表汇总表...")
        
        # 创建汇总DataFrame
        summary_df = pd.DataFrame(self.figure_info)
        
        # 保存为CSV
        summary_file = os.path.join(self.output_dir, "Figure_Summary.csv")
        summary_df.to_csv(summary_file, index=False, encoding='utf-8')
        
        print(f"✓ 图表汇总表已保存至: {summary_file}")
        
        # 显示汇总信息
        print("\n图表生成汇总:")
        print(f"总计生成图表: {len(self.figure_info)} 个")
        print(f"主要图表: {len([f for f in self.figure_info if not f['figure_number'].startswith('Figure S')])} 个")
        print(f"补充图表: {len([f for f in self.figure_info if f['figure_number'].startswith('Figure S')])} 个")
        
    def generate_all_figures(self):
        """
        生成所有论文图表
        """
        print("开始生成论文所有图表...")
        print("=" * 60)
        
        # 生成主要图表
        self.generate_figure_1_overview()
        self.generate_figure_2_temporal_trends()
        self.generate_figure_3_spatial_patterns()
        self.generate_figure_4_centroid_migration()
        self.generate_figure_5_clustering_results()
        self.generate_figure_6_cluster_characteristics()
        self.generate_figure_7_lei_analysis()
        self.generate_figure_8_driving_forces()
        self.generate_figure_9_spatial_heterogeneity()
        self.generate_figure_10_temporal_dynamics()
        
        # 生成补充图表
        self.generate_supplementary_figures()
        
        # 生成文档
        self.generate_figure_captions()
        self.create_figure_summary_table()
        
        print("\n" + "=" * 60)
        print("所有图表生成完成！")
        print(f"图表保存位置: {os.path.abspath(self.output_dir)}")

# 使用示例
if __name__ == "__main__":
    # 创建图表生成器
    generator = PaperFigureGenerator(
        output_dir="./paper_figures",
        data_dir="../"
    )
    
    # 生成所有图表
    generator.generate_all_figures()
    
    print("\n论文图表生成完成！可以开始撰写论文了。")