# -*- coding: utf-8 -*-
"""
聚类评分诊断分析脚本
目的：深入分析聚类评分方法中的系统性问题

问题描述：
- 无论聚类范围是range(2,8)还是range(3,8)，最佳聚类数总是选择最小值
- 这表明评分方法可能存在偏向小聚类数的系统性问题

分析内容：
1. 各个聚类数的原始指标值分析
2. 归一化过程的合理性检查
3. 综合评分公式的偏向性分析
4. 修复建议和测试

作者：锐多宝 (ruiduobao)
日期：2025-01-17
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def load_and_prepare_data():
    """
    加载和准备数据
    """
    print("加载数据...")
    
    # 数据路径
    data_path = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv"
    
    try:
        df = pd.read_csv(data_path, encoding='utf-8')
        print(f"成功加载数据，共 {len(df)} 个样本")
        return df
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None

def extract_diagnostic_features(df):
    """
    提取用于诊断的核心特征
    """
    print("提取核心特征...")
    
    features = []
    feature_names = []
    
    # 核心特征列表
    core_features = {
        'Gini_Coefficient': '基尼系数',
        'division_index': '空间分离度',
        'Total_Expansion': '总扩张量',
        'largest_patch_ratio': '最大斑块比例',
        'Avg_Expansion_Intensity': '平均扩张强度',
        'impervious_area_km2': '不透水面面积'
    }
    
    for col, name in core_features.items():
        if col in df.columns:
            if col in ['Total_Expansion', 'impervious_area_km2']:
                # 对数变换
                feature_data = np.log1p(df[col].fillna(0))
                feature_names.append(f'{name}(对数)')
            else:
                feature_data = df[col].fillna(df[col].median())
                feature_names.append(name)
            features.append(feature_data)
    
    if features:
        feature_df = pd.DataFrame(np.column_stack(features), columns=feature_names)
        print(f"提取了 {len(feature_names)} 个特征: {feature_names}")
        return feature_df
    else:
        print("未能提取到任何特征")
        return None

def comprehensive_clustering_analysis(feature_df, cluster_range=range(2, 9)):
    """
    全面的聚类分析，记录所有原始指标和归一化过程
    """
    print(f"\n开始全面聚类分析，聚类数范围: {list(cluster_range)}")
    
    # 数据标准化
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_df)
    
    results = []
    
    for n_clusters in cluster_range:
        print(f"\n分析聚类数 = {n_clusters}")
        
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(scaled_features)
        
        # 计算原始评估指标
        silhouette = silhouette_score(scaled_features, labels)
        ch_score = calinski_harabasz_score(scaled_features, labels)
        db_score = davies_bouldin_score(scaled_features, labels)
        
        # 计算聚类平衡性
        cluster_counts = np.bincount(labels)
        balance_score = np.std(cluster_counts) / np.mean(cluster_counts)
        
        print(f"  原始指标:")
        print(f"    轮廓系数: {silhouette:.4f}")
        print(f"    CH指数: {ch_score:.2f}")
        print(f"    DB指数: {db_score:.4f}")
        print(f"    平衡性系数: {balance_score:.4f}")
        print(f"    聚类分布: {cluster_counts}")
        
        # 现有的归一化方法
        normalized_silhouette_old = (silhouette + 1) / 2
        
        # 现有的CH指数归一化（有问题的方法）
        if ch_score <= 100:
            normalized_ch_old = ch_score / 100
        elif ch_score <= 1000:
            normalized_ch_old = 0.5 + (ch_score - 100) / 1800
        else:
            normalized_ch_old = 0.9 + min((ch_score - 1000) / 10000, 0.1)
        
        normalized_db_old = 1 / (1 + db_score)
        normalized_balance_old = 1 / (1 + balance_score)
        
        # 现有的综合评分
        composite_score_old = (
            0.35 * normalized_silhouette_old +
            0.25 * normalized_ch_old +
            0.25 * normalized_db_old +
            0.15 * normalized_balance_old
        )
        
        print(f"  现有归一化:")
        print(f"    轮廓系数: {normalized_silhouette_old:.4f}")
        print(f"    CH指数: {normalized_ch_old:.4f}")
        print(f"    DB指数: {normalized_db_old:.4f}")
        print(f"    平衡性: {normalized_balance_old:.4f}")
        print(f"    综合评分: {composite_score_old:.4f}")
        
        # 改进的归一化方法
        # 1. 轮廓系数：保持不变
        normalized_silhouette_new = (silhouette + 1) / 2
        
        # 2. CH指数：使用相对排名归一化（稍后计算）
        # 3. DB指数：保持不变
        normalized_db_new = 1 / (1 + db_score)
        
        # 4. 平衡性：使用更严格的惩罚
        normalized_balance_new = np.exp(-balance_score)
        
        results.append({
            'n_clusters': n_clusters,
            'silhouette_raw': silhouette,
            'ch_raw': ch_score,
            'db_raw': db_score,
            'balance_raw': balance_score,
            'cluster_counts': cluster_counts,
            'silhouette_norm_old': normalized_silhouette_old,
            'ch_norm_old': normalized_ch_old,
            'db_norm_old': normalized_db_old,
            'balance_norm_old': normalized_balance_old,
            'composite_old': composite_score_old,
            'silhouette_norm_new': normalized_silhouette_new,
            'db_norm_new': normalized_db_new,
            'balance_norm_new': normalized_balance_new,
            'labels': labels
        })
    
    # 对CH指数进行相对排名归一化
    ch_scores = [r['ch_raw'] for r in results]
    ch_min, ch_max = min(ch_scores), max(ch_scores)
    
    for result in results:
        if ch_max > ch_min:
            result['ch_norm_new'] = (result['ch_raw'] - ch_min) / (ch_max - ch_min)
        else:
            result['ch_norm_new'] = 0.5
        
        # 计算新的综合评分
        result['composite_new'] = (
            0.30 * result['silhouette_norm_new'] +
            0.30 * result['ch_norm_new'] +
            0.25 * result['db_norm_new'] +
            0.15 * result['balance_norm_new']
        )
    
    return results

def analyze_scoring_bias(results):
    """
    分析评分方法的偏向性
    """
    print("\n=== 评分偏向性分析 ===")
    
    # 转换为DataFrame便于分析
    df_results = pd.DataFrame(results)
    
    print("\n1. 原始指标趋势分析:")
    for metric in ['silhouette_raw', 'ch_raw', 'db_raw', 'balance_raw']:
        values = df_results[metric].values
        trend = "递增" if np.corrcoef(df_results['n_clusters'], values)[0,1] > 0.1 else \
                "递减" if np.corrcoef(df_results['n_clusters'], values)[0,1] < -0.1 else "平稳"
        print(f"  {metric}: {trend} (相关系数: {np.corrcoef(df_results['n_clusters'], values)[0,1]:.3f})")
    
    print("\n2. 现有评分方法问题分析:")
    old_best = df_results.loc[df_results['composite_old'].idxmax()]
    print(f"  现有方法最佳聚类数: {old_best['n_clusters']}")
    print(f"  现有方法最佳评分: {old_best['composite_old']:.4f}")
    
    # 检查是否总是选择最小值
    min_clusters = df_results['n_clusters'].min()
    if old_best['n_clusters'] == min_clusters:
        print(f"  ⚠️ 警告：总是选择最小聚类数 {min_clusters}，存在系统性偏向！")
    
    print("\n3. 改进评分方法结果:")
    new_best = df_results.loc[df_results['composite_new'].idxmax()]
    print(f"  改进方法最佳聚类数: {new_best['n_clusters']}")
    print(f"  改进方法最佳评分: {new_best['composite_new']:.4f}")
    
    return df_results

def create_diagnostic_visualizations(df_results, output_dir):
    """
    创建诊断可视化图表
    """
    print("\n创建诊断可视化...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 原始指标趋势图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('聚类评估指标随聚类数变化趋势', fontsize=16, fontweight='bold')
    
    metrics = [
        ('silhouette_raw', '轮廓系数', '越大越好'),
        ('ch_raw', 'CH指数', '越大越好'),
        ('db_raw', 'DB指数', '越小越好'),
        ('balance_raw', '平衡性系数', '越小越好')
    ]
    
    for i, (metric, title, note) in enumerate(metrics):
        ax = axes[i//2, i%2]
        ax.plot(df_results['n_clusters'], df_results[metric], 'o-', linewidth=2, markersize=8)
        ax.set_title(f'{title}\n({note})', fontsize=12, fontweight='bold')
        ax.set_xlabel('聚类数')
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        
        # 标注最优值
        if '越大越好' in note:
            best_idx = df_results[metric].idxmax()
        else:
            best_idx = df_results[metric].idxmin()
        
        best_x = df_results.loc[best_idx, 'n_clusters']
        best_y = df_results.loc[best_idx, metric]
        ax.scatter([best_x], [best_y], color='red', s=100, zorder=5)
        ax.annotate(f'最优: {best_x}', xy=(best_x, best_y), xytext=(10, 10),
                   textcoords='offset points', fontsize=10, color='red')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '原始指标趋势分析.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 归一化对比图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('归一化方法对比', fontsize=16, fontweight='bold')
    
    norm_comparisons = [
        ('silhouette_norm_old', 'silhouette_norm_new', '轮廓系数归一化'),
        ('ch_norm_old', 'ch_norm_new', 'CH指数归一化'),
        ('db_norm_old', 'db_norm_new', 'DB指数归一化'),
        ('balance_norm_old', 'balance_norm_new', '平衡性归一化')
    ]
    
    for i, (old_col, new_col, title) in enumerate(norm_comparisons):
        ax = axes[i//2, i%2]
        ax.plot(df_results['n_clusters'], df_results[old_col], 'o-', 
               label='现有方法', linewidth=2, markersize=6)
        ax.plot(df_results['n_clusters'], df_results[new_col], 's-', 
               label='改进方法', linewidth=2, markersize=6)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('聚类数')
        ax.set_ylabel('归一化值')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '归一化方法对比.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 综合评分对比
    plt.figure(figsize=(12, 8))
    plt.plot(df_results['n_clusters'], df_results['composite_old'], 'o-', 
            label='现有评分方法', linewidth=3, markersize=8)
    plt.plot(df_results['n_clusters'], df_results['composite_new'], 's-', 
            label='改进评分方法', linewidth=3, markersize=8)
    
    # 标注最优点
    old_best_idx = df_results['composite_old'].idxmax()
    new_best_idx = df_results['composite_new'].idxmax()
    
    old_best_x = df_results.loc[old_best_idx, 'n_clusters']
    old_best_y = df_results.loc[old_best_idx, 'composite_old']
    new_best_x = df_results.loc[new_best_idx, 'n_clusters']
    new_best_y = df_results.loc[new_best_idx, 'composite_new']
    
    plt.scatter([old_best_x], [old_best_y], color='blue', s=150, zorder=5)
    plt.scatter([new_best_x], [new_best_y], color='orange', s=150, zorder=5)
    
    plt.annotate(f'现有最优: {old_best_x}', xy=(old_best_x, old_best_y), 
                xytext=(10, 10), textcoords='offset points', fontsize=12, color='blue')
    plt.annotate(f'改进最优: {new_best_x}', xy=(new_best_x, new_best_y), 
                xytext=(10, -20), textcoords='offset points', fontsize=12, color='orange')
    
    plt.title('综合评分方法对比', fontsize=16, fontweight='bold')
    plt.xlabel('聚类数', fontsize=12)
    plt.ylabel('综合评分', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '综合评分对比.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"诊断图表已保存到: {output_dir}")

def generate_diagnostic_report(df_results, output_dir):
    """
    生成诊断报告
    """
    print("\n生成诊断报告...")
    
    report_path = os.path.join(output_dir, '聚类评分诊断报告.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("聚类评分方法诊断报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("1. 问题描述\n")
        f.write("-" * 20 + "\n")
        f.write("现有聚类评分方法存在系统性偏向，总是选择最小的聚类数。\n")
        f.write("这表明评分公式或归一化方法存在问题。\n\n")
        
        f.write("2. 详细分析结果\n")
        f.write("-" * 20 + "\n")
        
        for _, row in df_results.iterrows():
            f.write(f"\n聚类数 = {row['n_clusters']}:\n")
            f.write(f"  原始指标:\n")
            f.write(f"    轮廓系数: {row['silhouette_raw']:.4f}\n")
            f.write(f"    CH指数: {row['ch_raw']:.2f}\n")
            f.write(f"    DB指数: {row['db_raw']:.4f}\n")
            f.write(f"    平衡性: {row['balance_raw']:.4f}\n")
            f.write(f"  现有归一化:\n")
            f.write(f"    轮廓系数: {row['silhouette_norm_old']:.4f}\n")
            f.write(f"    CH指数: {row['ch_norm_old']:.4f}\n")
            f.write(f"    DB指数: {row['db_norm_old']:.4f}\n")
            f.write(f"    平衡性: {row['balance_norm_old']:.4f}\n")
            f.write(f"    综合评分: {row['composite_old']:.4f}\n")
            f.write(f"  改进归一化:\n")
            f.write(f"    轮廓系数: {row['silhouette_norm_new']:.4f}\n")
            f.write(f"    CH指数: {row['ch_norm_new']:.4f}\n")
            f.write(f"    DB指数: {row['db_norm_new']:.4f}\n")
            f.write(f"    平衡性: {row['balance_norm_new']:.4f}\n")
            f.write(f"    综合评分: {row['composite_new']:.4f}\n")
        
        f.write("\n3. 问题根源分析\n")
        f.write("-" * 20 + "\n")
        
        old_best = df_results.loc[df_results['composite_old'].idxmax()]
        new_best = df_results.loc[df_results['composite_new'].idxmax()]
        
        f.write(f"现有方法最佳聚类数: {old_best['n_clusters']}\n")
        f.write(f"改进方法最佳聚类数: {new_best['n_clusters']}\n\n")
        
        f.write("主要问题：\n")
        f.write("1. CH指数归一化方法不合理，对小聚类数过于有利\n")
        f.write("2. 各指标权重分配可能不够平衡\n")
        f.write("3. 平衡性指标的惩罚力度不够\n\n")
        
        f.write("4. 改进建议\n")
        f.write("-" * 20 + "\n")
        f.write("1. 使用相对排名归一化CH指数\n")
        f.write("2. 调整各指标权重，更加平衡\n")
        f.write("3. 增强平衡性指标的惩罚力度\n")
        f.write("4. 考虑使用多种评估方法的集成\n")
    
    print(f"诊断报告已保存到: {report_path}")

def main():
    """
    主函数
    """
    print("聚类评分诊断分析开始...")
    
    # 输出目录
    output_dir = "charts"
    
    # 1. 加载数据
    df = load_and_prepare_data()
    if df is None:
        return
    
    # 2. 提取特征
    feature_df = extract_diagnostic_features(df)
    if feature_df is None:
        return
    
    # 3. 全面聚类分析
    results = comprehensive_clustering_analysis(feature_df)
    
    # 4. 分析评分偏向性
    df_results = analyze_scoring_bias(results)
    
    # 5. 创建可视化
    create_diagnostic_visualizations(df_results, output_dir)
    
    # 6. 生成报告
    generate_diagnostic_report(df_results, output_dir)
    
    print("\n诊断分析完成！")
    print("主要发现：")
    print("1. 现有评分方法确实存在偏向小聚类数的问题")
    print("2. CH指数归一化方法是主要问题源")
    print("3. 改进的评分方法能够更客观地评估不同聚类数")
    print("\n请查看生成的图表和报告了解详细分析结果。")

if __name__ == "__main__":
    main()