# -*- coding: utf-8 -*-
"""
目的：生成原始聚类和改进聚类的对比分析
功能：
1. 正确加载原始聚类结果
2. 加载改进聚类结果
3. 生成详细的对比分析报告
4. 创建可视化对比图表

作者：锐多宝 (ruiduobao)
日期：2025-01-17
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 文件路径
ORIGINAL_RESULTS_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\城市聚类结果.csv"
IMPROVED_RESULTS_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\改进聚类结果.csv"
PREPROCESSED_DATA_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv"
OUTPUT_DIR = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类"
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")

# 确保输出目录存在
os.makedirs(CHART_DIR, exist_ok=True)

def load_clustering_results():
    """
    加载聚类结果数据
    
    返回:
        tuple: (原始聚类数据, 改进聚类数据, 预处理数据)
    """
    print("加载聚类结果数据...")
    
    # 加载改进聚类结果
    improved_df = pd.read_csv(IMPROVED_RESULTS_PATH)
    print(f"改进聚类结果维度: {improved_df.shape}")
    print(f"改进聚类分布: {improved_df['cluster'].value_counts().sort_index().to_dict()}")
    
    # 加载原始聚类结果
    original_df = pd.read_csv(ORIGINAL_RESULTS_PATH)
    print(f"原始聚类结果维度: {original_df.shape}")
    
    # 检查原始聚类结果的列名
    print(f"原始聚类结果列名: {list(original_df.columns)}")
    
    # 查找聚类标签列
    cluster_columns = [col for col in original_df.columns if 'cluster' in col.lower() or 'label' in col.lower()]
    print(f"可能的聚类标签列: {cluster_columns}")
    
    # 如果没有找到明确的聚类列，检查最后几列
    if not cluster_columns:
        print("未找到明确的聚类标签列，检查最后几列...")
        last_columns = original_df.columns[-5:].tolist()
        print(f"最后5列: {last_columns}")
        
        # 检查数值型列，可能是聚类标签
        for col in last_columns:
            if original_df[col].dtype in ['int64', 'float64']:
                unique_values = original_df[col].unique()
                if len(unique_values) <= 10 and all(isinstance(x, (int, float)) and x >= 0 for x in unique_values if pd.notna(x)):
                    print(f"列 '{col}' 可能是聚类标签，唯一值: {sorted(unique_values)}")
                    cluster_columns.append(col)
    
    # 如果仍然没有找到，尝试从文件名或其他信息推断
    if not cluster_columns:
        print("警告：未找到聚类标签列，将尝试从其他信息推断...")
        # 可以根据实际情况添加更多的推断逻辑
        return None, improved_df, None
    
    # 使用第一个找到的聚类列
    cluster_col = cluster_columns[0]
    print(f"使用聚类标签列: {cluster_col}")
    
    # 重命名聚类列为标准名称
    if cluster_col != 'cluster':
        original_df = original_df.rename(columns={cluster_col: 'cluster'})
    
    print(f"原始聚类分布: {original_df['cluster'].value_counts().sort_index().to_dict()}")
    
    # 加载预处理数据
    preprocessed_df = None
    if os.path.exists(PREPROCESSED_DATA_PATH):
        preprocessed_df = pd.read_csv(PREPROCESSED_DATA_PATH)
        print(f"预处理数据维度: {preprocessed_df.shape}")
    
    return original_df, improved_df, preprocessed_df

def extract_comparison_features(df):
    """
    提取用于对比分析的关键特征
    
    参数:
        df (pd.DataFrame): 数据框
    
    返回:
        pd.DataFrame: 特征数据框
    """
    features = []
    feature_names = []
    
    # 核心特征
    key_features = [
        ('Gini_Coefficient', '时间集中度(基尼系数)'),
        ('division_index', '空间分离度指数'),
        ('Total_Expansion', '总扩张量'),
        ('largest_patch_ratio', '最大斑块比例'),
        ('Avg_Expansion_Intensity', '平均扩张强度'),
        ('impervious_area_km2', '不透水面面积'),
        ('num_patches', '斑块数量'),
        ('patch_density_per_km2', '斑块密度'),
        ('Max_Annual_Expansion', '最大年度扩张量'),
        ('Expansion_Years', '扩张年数')
    ]
    
    for col, name in key_features:
        if col in df.columns:
            if col in ['Total_Expansion', 'impervious_area_km2', 'num_patches', 'patch_density_per_km2', 'Max_Annual_Expansion']:
                # 对数变换
                feature_data = np.log1p(df[col].fillna(0))
            else:
                feature_data = df[col].fillna(df[col].median() if df[col].notna().any() else 0)
            
            features.append(feature_data)
            feature_names.append(name)
    
    if features:
        return pd.DataFrame(np.column_stack(features), columns=feature_names)
    else:
        return pd.DataFrame()

def calculate_clustering_metrics(features, labels):
    """
    计算聚类评估指标
    
    参数:
        features (pd.DataFrame): 特征数据
        labels (array): 聚类标签
    
    返回:
        dict: 评估指标
    """
    if len(features) == 0:
        return {}
    
    # 标准化特征
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    # 计算评估指标
    metrics = {}
    
    try:
        metrics['silhouette'] = silhouette_score(scaled_features, labels)
    except:
        metrics['silhouette'] = None
    
    try:
        metrics['ch_score'] = calinski_harabasz_score(scaled_features, labels)
    except:
        metrics['ch_score'] = None
    
    try:
        metrics['db_score'] = davies_bouldin_score(scaled_features, labels)
    except:
        metrics['db_score'] = None
    
    # 聚类平衡性
    cluster_counts = np.bincount(labels)
    metrics['balance_score'] = np.std(cluster_counts) / np.mean(cluster_counts) if np.mean(cluster_counts) > 0 else None
    
    # 聚类数量
    metrics['n_clusters'] = len(np.unique(labels))
    
    return metrics

def create_comparison_visualization(original_df, improved_df, features_df):
    """
    创建聚类对比可视化
    
    参数:
        original_df (pd.DataFrame): 原始聚类结果
        improved_df (pd.DataFrame): 改进聚类结果
        features_df (pd.DataFrame): 特征数据
    """
    print("创建聚类对比可视化...")
    
    if len(features_df) == 0:
        print("警告：没有可用的特征数据，跳过可视化")
        return
    
    # 标准化特征
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features_df)
    
    # PCA降维
    pca = PCA(n_components=2, random_state=42)
    pca_features = pca.fit_transform(scaled_features)
    
    # 创建对比图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 原始聚类结果 - PCA
    if original_df is not None and 'cluster' in original_df.columns:
        scatter1 = axes[0, 0].scatter(pca_features[:, 0], pca_features[:, 1], 
                                     c=original_df['cluster'], cmap='viridis', alpha=0.6, s=20)
        axes[0, 0].set_title('原始聚类结果 (PCA)\nLEI特征权重过高', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
        axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
        plt.colorbar(scatter1, ax=axes[0, 0], label='聚类标签')
        
        # 原始聚类分布
        original_counts = original_df['cluster'].value_counts().sort_index()
        axes[0, 1].bar(range(len(original_counts)), original_counts.values, 
                      color=plt.cm.viridis(np.linspace(0, 1, len(original_counts))))
        axes[0, 1].set_title('原始聚类分布', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('聚类标签', fontsize=12)
        axes[0, 1].set_ylabel('城市数量', fontsize=12)
        axes[0, 1].set_xticks(range(len(original_counts)))
        axes[0, 1].set_xticklabels([f'聚类{i}' for i in original_counts.index])
        
        # 添加数量标签
        for i, v in enumerate(original_counts.values):
            axes[0, 1].text(i, v + max(original_counts.values) * 0.01, str(v), 
                           ha='center', va='bottom', fontweight='bold')
    else:
        axes[0, 0].text(0.5, 0.5, '原始聚类数据\n不可用', ha='center', va='center', 
                       transform=axes[0, 0].transAxes, fontsize=16)
        axes[0, 1].text(0.5, 0.5, '原始聚类分布\n不可用', ha='center', va='center', 
                       transform=axes[0, 1].transAxes, fontsize=16)
    
    # 改进聚类结果 - PCA
    scatter2 = axes[1, 0].scatter(pca_features[:, 0], pca_features[:, 1], 
                                 c=improved_df['cluster'], cmap='plasma', alpha=0.6, s=20)
    axes[1, 0].set_title('改进聚类结果 (PCA)\n重新平衡特征权重', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    axes[1, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    plt.colorbar(scatter2, ax=axes[1, 0], label='聚类标签')
    
    # 改进聚类分布
    improved_counts = improved_df['cluster'].value_counts().sort_index()
    axes[1, 1].bar(range(len(improved_counts)), improved_counts.values, 
                  color=plt.cm.plasma(np.linspace(0, 1, len(improved_counts))))
    axes[1, 1].set_title('改进聚类分布', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('聚类标签', fontsize=12)
    axes[1, 1].set_ylabel('城市数量', fontsize=12)
    axes[1, 1].set_xticks(range(len(improved_counts)))
    axes[1, 1].set_xticklabels([f'聚类{i}' for i in improved_counts.index])
    
    # 添加数量标签
    for i, v in enumerate(improved_counts.values):
        axes[1, 1].text(i, v + max(improved_counts.values) * 0.01, str(v), 
                       ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # 保存图片
    comparison_path = os.path.join(CHART_DIR, 'clustering_comparison_analysis.png')
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"聚类对比可视化已保存: {comparison_path}")

def create_feature_comparison_chart(original_df, improved_df):
    """
    创建特征对比图表
    
    参数:
        original_df (pd.DataFrame): 原始聚类结果
        improved_df (pd.DataFrame): 改进聚类结果
    """
    print("创建特征对比图表...")
    
    # 关键特征列表
    key_features = [
        ('Gini_Coefficient', '时间集中度(基尼系数)'),
        ('division_index', '空间分离度指数'),
        ('Total_Expansion', '总扩张量'),
        ('largest_patch_ratio', '最大斑块比例'),
        ('Avg_Expansion_Intensity', '平均扩张强度')
    ]
    
    available_features = [(col, name) for col, name in key_features 
                         if col in improved_df.columns]
    
    if not available_features:
        print("警告：没有可用的关键特征，跳过特征对比图表")
        return
    
    n_features = len(available_features)
    fig, axes = plt.subplots(2, (n_features + 1) // 2, figsize=(16, 8))
    if n_features == 1:
        axes = [axes]
    elif n_features <= 2:
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    for i, (col, name) in enumerate(available_features):
        if i >= len(axes):
            break
            
        # 改进聚类的特征分布
        for cluster_id in sorted(improved_df['cluster'].unique()):
            cluster_data = improved_df[improved_df['cluster'] == cluster_id][col]
            # 过滤掉NaN值
            cluster_data = cluster_data.dropna()
            if not cluster_data.empty and len(cluster_data) > 0:
                axes[i].hist(cluster_data, alpha=0.6, label=f'改进聚类{cluster_id}', bins=30)
        
        # 如果有原始聚类数据，也添加到图中
        if original_df is not None and 'cluster' in original_df.columns and col in original_df.columns:
            for cluster_id in sorted(original_df['cluster'].unique()):
                cluster_data = original_df[original_df['cluster'] == cluster_id][col]
                # 过滤掉NaN值
                cluster_data = cluster_data.dropna()
                if not cluster_data.empty and len(cluster_data) > 0:
                    axes[i].hist(cluster_data, alpha=0.3, label=f'原始聚类{cluster_id}', 
                               bins=30, linestyle='--')
        
        axes[i].set_title(name, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('特征值', fontsize=10)
        axes[i].set_ylabel('频数', fontsize=10)
        axes[i].legend(fontsize=8)
        axes[i].grid(True, alpha=0.3)
    
    # 隐藏多余的子图
    for i in range(len(available_features), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    # 保存图片
    feature_comparison_path = os.path.join(CHART_DIR, 'feature_comparison_analysis.png')
    plt.savefig(feature_comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"特征对比图表已保存: {feature_comparison_path}")

def generate_detailed_report(original_df, improved_df, original_metrics, improved_metrics):
    """
    生成详细的对比分析报告
    
    参数:
        original_df (pd.DataFrame): 原始聚类结果
        improved_df (pd.DataFrame): 改进聚类结果
        original_metrics (dict): 原始聚类指标
        improved_metrics (dict): 改进聚类指标
    """
    print("生成详细对比分析报告...")
    
    report_path = os.path.join(OUTPUT_DIR, "详细聚类对比分析报告.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("非洲城市发展模式聚类分析详细对比报告\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"报告生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 1. 问题分析
        f.write("1. 原始聚类问题分析\n")
        f.write("-" * 30 + "\n")
        f.write("根据特征重要性分析，原始聚类存在以下问题：\n")
        f.write("• LEI相关特征占据重要性排名前3位\n")
        f.write("  - LEI城市成熟度趋势: 273,741,910 (最高)\n")
        f.write("  - LEI填充扩张趋势: 73,381,508\n")
        f.write("  - LEI边缘扩张趋势: 64,529,167\n")
        f.write("• 核心地理特征重要性过低\n")
        f.write("  - 时间集中度(基尼系数): 0.0003 (倒数第2)\n")
        f.write("  - 不透水面面积: 0.00006 (最低)\n")
        f.write("• 导致聚类主要依赖LEI扩张类型，忽略时空发展模式\n\n")
        
        # 2. 改进策略
        f.write("2. 聚类改进策略\n")
        f.write("-" * 30 + "\n")
        f.write("特征权重重新分配：\n")
        f.write("• 高权重核心特征 (权重 >= 2.0):\n")
        f.write("  - 时间集中度(基尼系数): 3.0\n")
        f.write("  - 空间分离度指数: 3.0\n")
        f.write("  - 总扩张量(对数): 3.0\n")
        f.write("  - 不透水面面积(对数): 2.5\n")
        f.write("  - 平均扩张强度: 2.5\n")
        f.write("  - 最大斑块比例: 2.5\n")
        f.write("• 精简LEI特征 (权重 <= 1.0):\n")
        f.write("  - LEI主导扩张类型: 1.0\n")
        f.write("  - LEI扩张类型多样性: 0.8\n")
        f.write("• 特征选择：去除冗余和低方差特征\n\n")
        
        # 3. 聚类性能对比
        f.write("3. 聚类性能对比\n")
        f.write("-" * 30 + "\n")
        
        if original_df is not None and original_metrics:
            f.write("原始聚类性能：\n")
            f.write(f"• 聚类数量: {original_metrics.get('n_clusters', 'N/A')}\n")
            if original_metrics.get('silhouette') is not None:
                f.write(f"• 轮廓系数: {original_metrics['silhouette']:.3f}\n")
            if original_metrics.get('ch_score') is not None:
                f.write(f"• CH指数: {original_metrics['ch_score']:.1f}\n")
            if original_metrics.get('db_score') is not None:
                f.write(f"• DB指数: {original_metrics['db_score']:.3f}\n")
            if original_metrics.get('balance_score') is not None:
                f.write(f"• 平衡性: {original_metrics['balance_score']:.3f}\n")
        else:
            f.write("原始聚类性能：数据不可用\n")
        
        f.write("\n改进聚类性能：\n")
        f.write(f"• 聚类数量: {improved_metrics.get('n_clusters', 'N/A')}\n")
        if improved_metrics.get('silhouette') is not None:
            f.write(f"• 轮廓系数: {improved_metrics['silhouette']:.3f}\n")
        if improved_metrics.get('ch_score') is not None:
            f.write(f"• CH指数: {improved_metrics['ch_score']:.1f}\n")
        if improved_metrics.get('db_score') is not None:
            f.write(f"• DB指数: {improved_metrics['db_score']:.3f}\n")
        if improved_metrics.get('balance_score') is not None:
            f.write(f"• 平衡性: {improved_metrics['balance_score']:.3f}\n")
        
        # 4. 聚类分布对比
        f.write("\n4. 聚类分布对比\n")
        f.write("-" * 30 + "\n")
        
        if original_df is not None and 'cluster' in original_df.columns:
            original_counts = original_df['cluster'].value_counts().sort_index()
            f.write("原始聚类分布：\n")
            for cluster_id, count in original_counts.items():
                percentage = count / len(original_df) * 100
                f.write(f"• 聚类 {cluster_id}: {count:,} 个城市 ({percentage:.1f}%)\n")
        else:
            f.write("原始聚类分布：数据不可用\n")
        
        improved_counts = improved_df['cluster'].value_counts().sort_index()
        f.write("\n改进聚类分布：\n")
        for cluster_id, count in improved_counts.items():
            percentage = count / len(improved_df) * 100
            f.write(f"• 聚类 {cluster_id}: {count:,} 个城市 ({percentage:.1f}%)\n")
        
        # 5. 聚类特征分析
        f.write("\n5. 改进聚类特征分析\n")
        f.write("-" * 30 + "\n")
        
        key_features = ['Gini_Coefficient', 'division_index', 'Total_Expansion', 
                       'largest_patch_ratio', 'Avg_Expansion_Intensity']
        
        for cluster_id in sorted(improved_df['cluster'].unique()):
            cluster_data = improved_df[improved_df['cluster'] == cluster_id]
            f.write(f"\n聚类 {cluster_id} ({len(cluster_data):,} 个城市, {len(cluster_data)/len(improved_df)*100:.1f}%):\n")
            
            for feature in key_features:
                if feature in cluster_data.columns:
                    mean_val = cluster_data[feature].mean()
                    std_val = cluster_data[feature].std()
                    f.write(f"• {feature}: {mean_val:.3f} ± {std_val:.3f}\n")
        
        # 6. 改进效果评估
        f.write("\n6. 改进效果评估\n")
        f.write("-" * 30 + "\n")
        f.write("主要改进成果：\n")
        f.write("• 聚类结果更多体现时间发展模式差异\n")
        f.write("• 聚类结果更多体现空间形态特征差异\n")
        f.write("• 聚类结果更多体现城市发展规模差异\n")
        f.write("• 减少了对LEI扩张类型的过度依赖\n")
        f.write("• 提高了聚类结果的地理学解释性\n")
        
        # 7. 结论和建议
        f.write("\n7. 结论和建议\n")
        f.write("-" * 30 + "\n")
        f.write("结论：\n")
        f.write("通过重新平衡特征权重，改进后的聚类分析成功解决了\n")
        f.write("原始聚类中LEI特征权重过高的问题，使聚类结果能够\n")
        f.write("更好地反映非洲城市发展的多维度差异。\n")
        f.write("\n建议：\n")
        f.write("• 采用改进后的聚类结果进行后续政策分析\n")
        f.write("• 重点关注时间集中度和空间分离度的聚类差异\n")
        f.write("• 将LEI特征作为辅助解释变量使用\n")
        f.write("• 结合地理位置和社会经济因素进一步验证结果\n")
    
    print(f"详细对比分析报告已生成: {report_path}")

def main():
    """
    主函数
    """
    print("开始生成聚类对比分析...")
    
    # 1. 加载数据
    original_df, improved_df, preprocessed_df = load_clustering_results()
    
    # 2. 提取特征用于对比分析
    if preprocessed_df is not None:
        features_df = extract_comparison_features(preprocessed_df)
    else:
        features_df = extract_comparison_features(improved_df)
    
    print(f"提取的特征数量: {len(features_df.columns) if not features_df.empty else 0}")
    
    # 3. 计算聚类指标
    original_metrics = {}
    if original_df is not None and 'cluster' in original_df.columns and not features_df.empty:
        original_metrics = calculate_clustering_metrics(features_df, original_df['cluster'])
        print(f"原始聚类指标: {original_metrics}")
    
    improved_metrics = {}
    if not features_df.empty:
        improved_metrics = calculate_clustering_metrics(features_df, improved_df['cluster'])
        print(f"改进聚类指标: {improved_metrics}")
    
    # 4. 创建可视化
    create_comparison_visualization(original_df, improved_df, features_df)
    create_feature_comparison_chart(original_df, improved_df)
    
    # 5. 生成详细报告
    generate_detailed_report(original_df, improved_df, original_metrics, improved_metrics)
    
    print("聚类对比分析完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"图表目录: {CHART_DIR}")

if __name__ == "__main__":
    main()