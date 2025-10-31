#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
聚类特征雷达图对比生成器
目的：生成各个聚类的主要特征平均值雷达图，将所有聚类的特征对比显示在一个雷达图中
作者：锐多宝 (ruiduobao)
日期：2025年
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class ClusterRadarComparison:
    def __init__(self, data_file):
        """
        初始化聚类雷达图对比器
        
        参数:
        data_file: str, 聚类结果CSV文件路径
        """
        self.data_file = data_file
        self.data = None
        self.selected_features = None
        self.cluster_means = None
        self.scaler = MinMaxScaler()
        
    def load_data(self):
        """
        加载聚类结果数据
        """
        print("正在加载聚类结果数据...")
        try:
            # 读取CSV文件
            self.data = pd.read_csv(self.data_file, encoding='utf-8')
            print(f"数据加载成功！共{len(self.data)}个城市")
            
            # 检查聚类列
            if 'cluster' not in self.data.columns:
                raise ValueError("数据中缺少'cluster'列")
                
            # 显示聚类分布
            cluster_counts = self.data['cluster'].value_counts().sort_index()
            print("\n聚类分布：")
            for cluster, count in cluster_counts.items():
                print(f"  聚类 {cluster}: {count} 个城市 ({count/len(self.data)*100:.1f}%)")
                
        except Exception as e:
            print(f"数据加载失败: {e}")
            raise
    
    def select_key_features(self):
        """
        选择关键特征用于雷达图显示
        选择8-12个最重要的特征，涵盖空间形态、时间发展、规模和LEI特征
        """
        print("\n正在选择关键特征...")
        
        # 定义关键特征组
        feature_groups = {
            '空间形态特征': {
                'division_index': '分割指数',
                'largest_patch_ratio': '最大斑块比例',
                'patch_density_per_km2': '斑块密度(/km²)',
                'num_patches': '斑块数量'
            },
            '时间发展特征': {
                'Gini_Coefficient': '时间集中度(基尼系数)',
                'Avg_Expansion_Intensity': '平均扩张强度',
                'Max_Expansion_Intensity': '最大扩张强度',
                'Std_Expansion_Intensity': '扩张强度标准差'
            },
            '规模特征': {
                'Total_Growth': '总扩张量',
                'impervious_area_km2': '不透水面面积(km²)',
                'Growth_Rate': '增长率',
                'Total_Expansion': '总扩张面积'
            },
            'LEI特征': {
                'lei_diversity': 'LEI多样性',
                'lei_edge_expansion_dominant_ratio': 'LEI边缘扩张主导比例',
                'lei_infilling_dominant_ratio': 'LEI填充扩张主导比例',
                'lei_stability': 'LEI稳定性'
            }
        }
        
        # 选择可用的特征
        available_features = {}
        feature_labels = {}
        
        for group_name, features in feature_groups.items():
            print(f"\n{group_name}:")
            for feature, label in features.items():
                if feature in self.data.columns:
                    # 检查特征是否有有效数据
                    valid_data = self.data[feature].dropna()
                    if len(valid_data) > 0 and valid_data.std() > 0:
                        available_features[feature] = label
                        feature_labels[feature] = label
                        print(f"  ✓ {feature} ({label})")
                    else:
                        print(f"  ✗ {feature} ({label}) - 数据无效或无变化")
                else:
                    print(f"  ✗ {feature} ({label}) - 列不存在")
        
        # 选择最终的特征集（限制在8-12个）
        if len(available_features) > 12:
            # 如果特征太多，优先选择每组的前几个
            selected = []
            for group_name, features in feature_groups.items():
                group_features = [f for f in features.keys() if f in available_features]
                selected.extend(group_features[:3])  # 每组最多3个
                if len(selected) >= 12:
                    break
            self.selected_features = selected[:12]
        else:
            self.selected_features = list(available_features.keys())
        
        self.feature_labels = {f: feature_labels[f] for f in self.selected_features}
        
        print(f"\n最终选择的{len(self.selected_features)}个特征：")
        for i, feature in enumerate(self.selected_features, 1):
            print(f"  {i}. {feature} ({self.feature_labels[feature]})")
    
    def calculate_cluster_means(self):
        """
        计算每个聚类的特征平均值
        """
        print("\n正在计算各聚类的特征平均值...")
        
        # 获取有效的聚类
        clusters = sorted(self.data['cluster'].unique())
        print(f"发现聚类: {clusters}")
        
        # 计算每个聚类的平均值
        cluster_means = {}
        
        for cluster in clusters:
            cluster_data = self.data[self.data['cluster'] == cluster]
            means = []
            
            print(f"\n聚类 {cluster} (n={len(cluster_data)}):")
            for feature in self.selected_features:
                # 计算平均值，忽略NaN值
                mean_val = cluster_data[feature].mean()
                means.append(mean_val)
                print(f"  {self.feature_labels[feature]}: {mean_val:.4f}")
            
            cluster_means[cluster] = means
        
        self.cluster_means = cluster_means
        
        # 标准化数据到0-1范围
        print("\n正在标准化特征数据...")
        all_values = []
        for cluster in clusters:
            all_values.extend(cluster_means[cluster])
        
        # 重塑数据用于标准化
        values_array = np.array([cluster_means[cluster] for cluster in clusters])
        
        # 对每个特征进行标准化
        self.normalized_means = {}
        for i, cluster in enumerate(clusters):
            normalized_values = []
            for j, feature in enumerate(self.selected_features):
                # 获取该特征在所有聚类中的值
                feature_values = [cluster_means[c][j] for c in clusters]
                min_val, max_val = min(feature_values), max(feature_values)
                
                # 标准化到0-1范围
                if max_val > min_val:
                    normalized = (cluster_means[cluster][j] - min_val) / (max_val - min_val)
                else:
                    normalized = 0.5  # 如果所有值相同，设为中间值
                
                normalized_values.append(normalized)
            
            self.normalized_means[cluster] = normalized_values
        
        print("特征标准化完成！")
    
    def create_radar_chart(self, save_path='charts/聚类特征雷达图对比.png'):
        """
        创建聚类特征对比雷达图
        
        参数:
        save_path: str, 图片保存路径
        """
        print("\n正在生成聚类特征雷达图...")
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 10), subplot_kw=dict(projection='polar'))
        
        # 设置角度
        angles = np.linspace(0, 2 * np.pi, len(self.selected_features), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        # 设置颜色
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
        cluster_names = ['聚类 0', '聚类 1', '聚类 2', '聚类 3', '聚类 4']
        
        # 绘制每个聚类的雷达图
        for i, cluster in enumerate(sorted(self.normalized_means.keys())):
            values = self.normalized_means[cluster]
            values += values[:1]  # 闭合图形
            
            # 绘制线条和填充
            ax.plot(angles, values, 'o-', linewidth=2, 
                   label=f'{cluster_names[cluster]} (n={len(self.data[self.data["cluster"]==cluster])})',
                   color=colors[i % len(colors)])
            ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])
        
        # 设置特征标签
        feature_labels = [self.feature_labels[f] for f in self.selected_features]
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feature_labels, fontsize=10)
        
        # 设置径向标签
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        ax.grid(True)
        
        # 设置标题和图例
        plt.title('各聚类主要特征对比雷达图\n(标准化值: 0=最小值, 1=最大值)', 
                 fontsize=16, fontweight='bold', pad=20)
        
        # 调整图例位置
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
        
        # 保存图片
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"雷达图已保存至: {save_path}")
        
        # 显示图片
        plt.show()
        
        return fig
    
    def generate_summary_report(self, save_path='charts/聚类特征对比报告.txt'):
        """
        生成聚类特征对比总结报告
        
        参数:
        save_path: str, 报告保存路径
        """
        print("\n正在生成聚类特征对比报告...")
        
        report = []
        report.append("聚类特征对比分析报告")
        report.append("=" * 50)
        report.append(f"分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"数据来源: {self.data_file}")
        report.append(f"总城市数: {len(self.data)}")
        report.append(f"分析特征数: {len(self.selected_features)}")
        report.append("")
        
        # 聚类分布
        report.append("聚类分布:")
        cluster_counts = self.data['cluster'].value_counts().sort_index()
        for cluster, count in cluster_counts.items():
            report.append(f"  聚类 {cluster}: {count} 个城市 ({count/len(self.data)*100:.1f}%)")
        report.append("")
        
        # 特征列表
        report.append("分析特征:")
        for i, feature in enumerate(self.selected_features, 1):
            report.append(f"  {i}. {feature} ({self.feature_labels[feature]})")
        report.append("")
        
        # 各聚类特征均值
        report.append("各聚类特征均值 (原始值):")
        report.append("-" * 30)
        
        for cluster in sorted(self.cluster_means.keys()):
            report.append(f"\n聚类 {cluster}:")
            for i, feature in enumerate(self.selected_features):
                value = self.cluster_means[cluster][i]
                report.append(f"  {self.feature_labels[feature]}: {value:.4f}")
        
        # 保存报告
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))
        
        print(f"对比报告已保存至: {save_path}")
        
        return report
    
    def run_analysis(self):
        """
        运行完整的聚类特征雷达图对比分析
        """
        print("开始聚类特征雷达图对比分析...")
        print("=" * 50)
        
        try:
            # 1. 加载数据
            self.load_data()
            
            # 2. 选择关键特征
            self.select_key_features()
            
            # 3. 计算聚类平均值
            self.calculate_cluster_means()
            
            # 4. 生成雷达图
            self.create_radar_chart()
            
            # 5. 生成报告
            self.generate_summary_report()
            
            print("\n" + "=" * 50)
            print("聚类特征雷达图对比分析完成！")
            print("生成文件:")
            print("  - charts/聚类特征雷达图对比.png")
            print("  - charts/聚类特征对比报告.txt")
            
        except Exception as e:
            print(f"\n分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()

def main():
    """
    主函数
    """
    # 数据文件路径
    data_file = '改进聚类结果.csv'
    
    # 创建分析器
    analyzer = ClusterRadarComparison(data_file)
    
    # 运行分析
    analyzer.run_analysis()

if __name__ == "__main__":
    main()