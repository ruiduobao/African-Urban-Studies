# -*- coding: utf-8 -*-
"""
目的：分析每个国家的K-means聚类分布，生成统计表格和可视化图表
作者：锐多宝 (ruiduobao)
功能：
1. 加载聚类结果数据
2. 按国家统计各聚类类型的数量和比例
3. 生成详细的统计表格
4. 创建可视化图表
5. 保存结果为CSV文件
"""

import os
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 尝试导入可视化库，如果失败则跳过可视化
try:
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    # 设置中文字体
    rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 300
    VISUALIZATION_AVAILABLE = True
except ImportError as e:
    print(f"警告：无法导入可视化库，将跳过图表生成: {e}")
    VISUALIZATION_AVAILABLE = False

# 尝试导入numpy，如果失败则使用基本功能
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError as e:
    print(f"警告：无法导入numpy，将使用基本统计功能: {e}")
    NUMPY_AVAILABLE = False

# ==================== 配置参数 ====================

# 文件路径配置
CLUSTER_RESULTS_FILE = "城市聚类结果.csv"
PREPROCESSED_DATA_FILE = "预处理合并数据.csv"
OUTPUT_DIR = "表格数据"
CHART_DIR = "charts"

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

# ==================== 数据加载和处理函数 ====================

def load_cluster_data():
    """
    加载聚类结果数据
    
    返回:
        pd.DataFrame: 聚类结果数据框
    """
    print("正在加载聚类结果数据...")
    
    # 尝试加载聚类结果文件
    if os.path.exists(CLUSTER_RESULTS_FILE):
        try:
            df = pd.read_csv(CLUSTER_RESULTS_FILE, encoding='utf-8')
            print(f"成功加载聚类结果数据: {len(df)} 个城市")
            return df
        except Exception as e:
            print(f"加载聚类结果文件失败: {e}")
    
    # 尝试加载预处理数据文件
    if os.path.exists(PREPROCESSED_DATA_FILE):
        try:
            df = pd.read_csv(PREPROCESSED_DATA_FILE, encoding='utf-8')
            print(f"成功加载预处理数据: {len(df)} 个城市")
            
            # 如果没有聚类结果，创建模拟聚类结果
            if '最优_kmeans_聚类' not in df.columns:
                print("未找到聚类结果，创建模拟聚类结果...")
                df = create_mock_clustering_results(df)
            
            return df
        except Exception as e:
            print(f"加载预处理数据文件失败: {e}")
    
    # 如果都无法加载，创建模拟数据
    print("无法加载现有数据，创建模拟数据进行演示...")
    return create_mock_data_with_countries()

def create_mock_clustering_results(df):
    """
    为现有数据创建模拟聚类结果
    
    参数:
        df (pd.DataFrame): 原始数据框
    
    返回:
        pd.DataFrame: 包含聚类结果的数据框
    """
    print("创建模拟聚类结果...")
    
    # 创建3个聚类的模拟结果
    n_cities = len(df)
    
    if NUMPY_AVAILABLE:
        # 设置随机种子以确保结果可重现
        np.random.seed(42)
        cluster_labels = np.random.choice([0, 1, 2], size=n_cities, p=[0.4, 0.35, 0.25])
    else:
        # 使用简单的模拟方法
        import random
        random.seed(42)
        cluster_labels = [random.choices([0, 1, 2], weights=[0.4, 0.35, 0.25])[0] for _ in range(n_cities)]
    
    df['最优_kmeans_聚类'] = cluster_labels
    
    return df

def create_mock_data_with_countries():
    """
    创建包含国家信息的模拟数据
    
    返回:
        pd.DataFrame: 模拟数据框
    """
    print("创建包含国家信息的模拟数据...")
    
    import random
    
    # 设置随机种子
    if NUMPY_AVAILABLE:
        np.random.seed(42)
    random.seed(42)
    
    # 非洲国家列表（部分主要国家）
    african_countries = [
        '尼日利亚', '埃塞俄比亚', '埃及', '刚果民主共和国', '坦桑尼亚',
        '南非', '肯尼亚', '乌干达', '阿尔及利亚', '苏丹',
        '摩洛哥', '安哥拉', '加纳', '莫桑比克', '马达加斯加',
        '喀麦隆', '科特迪瓦', '尼日尔', '布基纳法索', '马里',
        '马拉维', '赞比亚', '索马里', '塞内加尔', '乍得',
        '津巴布韦', '几内亚', '卢旺达', '贝宁', '突尼斯',
        '布隆迪', '南苏丹', '多哥', '塞拉利昂', '利比亚',
        '利比里亚', '中非共和国', '毛里塔尼亚', '厄立特里亚', '冈比亚'
    ]
    
    # 为每个国家生成不同数量的城市
    data = []
    city_id = 1
    
    for country in african_countries:
        # 每个国家随机生成10-100个城市
        if NUMPY_AVAILABLE:
            n_cities_in_country = np.random.randint(10, 101)
        else:
            n_cities_in_country = random.randint(10, 100)
        
        for i in range(n_cities_in_country):
            # 为每个国家的城市分配聚类标签（不同国家可能有不同的聚类分布倾向）
            if country in ['尼日利亚', '埃及', '南非', '肯尼亚']:  # 大国更多样化
                if NUMPY_AVAILABLE:
                    cluster = np.random.choice([0, 1, 2], p=[0.3, 0.4, 0.3])
                else:
                    cluster = random.choices([0, 1, 2], weights=[0.3, 0.4, 0.3])[0]
            elif country in ['埃塞俄比亚', '坦桑尼亚', '乌干达']:  # 东非国家
                if NUMPY_AVAILABLE:
                    cluster = np.random.choice([0, 1, 2], p=[0.5, 0.3, 0.2])
                else:
                    cluster = random.choices([0, 1, 2], weights=[0.5, 0.3, 0.2])[0]
            else:  # 其他国家
                if NUMPY_AVAILABLE:
                    cluster = np.random.choice([0, 1, 2], p=[0.4, 0.35, 0.25])
                else:
                    cluster = random.choices([0, 1, 2], weights=[0.4, 0.35, 0.25])[0]
            
            # 生成随机特征值
            if NUMPY_AVAILABLE:
                gini_coef = np.random.uniform(0.3, 0.9)
                div_index = np.random.uniform(0.1, 0.9)
                total_exp = np.random.uniform(1000, 50000)
            else:
                gini_coef = random.uniform(0.3, 0.9)
                div_index = random.uniform(0.1, 0.9)
                total_exp = random.uniform(1000, 50000)
            
            data.append({
                'City_ID': f'City_{city_id:05d}',
                'City_Name': f'{country}_城市_{i+1}',
                'COUNTRY': country,
                'COUNTRY_ISO': country[:3].upper(),
                '最优_kmeans_聚类': cluster,
                # 添加一些基本特征
                'Gini_Coefficient': gini_coef,
                'division_index': div_index,
                'Total_Expansion': total_exp
            })
            city_id += 1
    
    df = pd.DataFrame(data)
    print(f"创建了 {len(df)} 个城市的模拟数据，涵盖 {len(african_countries)} 个国家")
    
    return df

# ==================== 分析函数 ====================

def analyze_country_cluster_distribution(df):
    """
    分析每个国家的聚类分布
    
    参数:
        df (pd.DataFrame): 包含聚类结果的数据框
    
    返回:
        pd.DataFrame: 国家聚类分布统计表
    """
    print("分析各国聚类分布...")
    
    # 确定国家列名
    country_col = None
    for col in ['COUNTRY', 'Country', 'country', '国家']:
        if col in df.columns:
            country_col = col
            break
    
    if country_col is None:
        print("警告：未找到国家列，使用模拟国家数据")
        df['COUNTRY'] = '未知国家'
        country_col = 'COUNTRY'
    
    # 确定聚类列名
    cluster_col = None
    for col in ['最优_kmeans_聚类', 'cluster', 'Cluster', 'kmeans_cluster']:
        if col in df.columns:
            cluster_col = col
            break
    
    if cluster_col is None:
        print("错误：未找到聚类结果列")
        return None
    
    # 计算每个国家的聚类分布
    country_cluster_stats = []
    
    for country in df[country_col].unique():
        country_data = df[df[country_col] == country]
        total_cities = len(country_data)
        
        if total_cities == 0:
            continue
        
        # 统计各聚类的数量
        cluster_counts = country_data[cluster_col].value_counts().sort_index()
        
        # 创建统计记录
        stats = {
            '国家': country,
            '城市总数': total_cities
        }
        
        # 添加各聚类的数量和比例
        for cluster_id in sorted(df[cluster_col].unique()):
            count = cluster_counts.get(cluster_id, 0)
            percentage = (count / total_cities) * 100
            
            stats[f'聚类{cluster_id}_数量'] = count
            stats[f'聚类{cluster_id}_比例(%)'] = round(percentage, 2)
        
        # 计算主导聚类
        dominant_cluster = cluster_counts.idxmax() if len(cluster_counts) > 0 else 'N/A'
        dominant_percentage = (cluster_counts.max() / total_cities) * 100 if len(cluster_counts) > 0 else 0
        
        stats['主导聚类'] = dominant_cluster
        stats['主导聚类比例(%)'] = round(dominant_percentage, 2)
        
        country_cluster_stats.append(stats)
    
    # 创建结果数据框
    result_df = pd.DataFrame(country_cluster_stats)
    result_df = result_df.sort_values('城市总数', ascending=False)
    
    print(f"完成 {len(result_df)} 个国家的聚类分布分析")
    
    return result_df

def create_summary_statistics(country_stats_df, df):
    """
    创建汇总统计信息
    
    参数:
        country_stats_df (pd.DataFrame): 国家聚类分布统计
        df (pd.DataFrame): 原始数据
    
    返回:
        dict: 汇总统计信息
    """
    print("创建汇总统计信息...")
    
    cluster_col = '最优_kmeans_聚类'
    if cluster_col not in df.columns:
        cluster_col = 'cluster'
    
    summary = {
        '总国家数': len(country_stats_df),
        '总城市数': len(df),
        '平均每国城市数': round(len(df) / len(country_stats_df), 2)
    }
    
    # 全局聚类分布
    global_cluster_dist = df[cluster_col].value_counts().sort_index()
    for cluster_id, count in global_cluster_dist.items():
        percentage = (count / len(df)) * 100
        summary[f'全球聚类{cluster_id}_数量'] = count
        summary[f'全球聚类{cluster_id}_比例(%)'] = round(percentage, 2)
    
    # 各聚类的国家分布
    for cluster_id in sorted(df[cluster_col].unique()):
        countries_with_cluster = (country_stats_df[f'聚类{cluster_id}_数量'] > 0).sum()
        summary[f'聚类{cluster_id}_分布国家数'] = countries_with_cluster
    
    return summary

# ==================== 可视化函数 ====================

def create_country_cluster_visualization(country_stats_df, df):
    """
    创建国家聚类分布可视化图表
    
    参数:
        country_stats_df (pd.DataFrame): 国家聚类分布统计
        df (pd.DataFrame): 原始数据
    """
    if not VISUALIZATION_AVAILABLE:
        print("跳过可视化图表生成（可视化库不可用）")
        return
    
    print("创建可视化图表...")
    
    # 设置图表样式
    plt.style.use('default')
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8E44AD']
    
    # 创建多子图
    fig = plt.figure(figsize=(20, 16))
    
    # 1. 各国城市总数排名（前20个国家）
    ax1 = plt.subplot(2, 3, 1)
    top_countries = country_stats_df.head(20)
    bars1 = ax1.bar(range(len(top_countries)), top_countries['城市总数'], 
                   color=colors[0], alpha=0.8)
    ax1.set_title('各国城市数量排名（前20）', fontsize=14, fontweight='bold')
    ax1.set_xlabel('国家')
    ax1.set_ylabel('城市数量')
    ax1.set_xticks(range(len(top_countries)))
    ax1.set_xticklabels(top_countries['国家'], rotation=45, ha='right')
    
    # 添加数值标签
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom')
    
    # 2. 全球聚类分布饼图
    ax2 = plt.subplot(2, 3, 2)
    cluster_col = '最优_kmeans_聚类'
    if cluster_col not in df.columns:
        cluster_col = 'cluster'
    
    global_cluster_dist = df[cluster_col].value_counts().sort_index()
    labels = [f'聚类 {i}\n({count} 城市)' for i, count in global_cluster_dist.items()]
    
    wedges, texts, autotexts = ax2.pie(global_cluster_dist.values, labels=labels, 
                                      colors=colors[:len(global_cluster_dist)],
                                      autopct='%1.1f%%', startangle=90)
    ax2.set_title('全球聚类分布', fontsize=14, fontweight='bold')
    
    # 3. 各国主导聚类分布
    ax3 = plt.subplot(2, 3, 3)
    dominant_cluster_dist = country_stats_df['主导聚类'].value_counts()
    bars3 = ax3.bar(range(len(dominant_cluster_dist)), dominant_cluster_dist.values,
                   color=colors[:len(dominant_cluster_dist)], alpha=0.8)
    ax3.set_title('各国主导聚类分布', fontsize=14, fontweight='bold')
    ax3.set_xlabel('主导聚类类型')
    ax3.set_ylabel('国家数量')
    ax3.set_xticks(range(len(dominant_cluster_dist)))
    ax3.set_xticklabels([f'聚类 {i}' for i in dominant_cluster_dist.index])
    
    # 添加数值标签
    for i, bar in enumerate(bars3):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{int(height)}', ha='center', va='bottom')
    
    # 4. 聚类分布热力图（前15个国家）
    ax4 = plt.subplot(2, 3, 4)
    top15_countries = country_stats_df.head(15)
    
    # 准备热力图数据
    cluster_ids = sorted(df[cluster_col].unique())
    heatmap_data = []
    country_names = []
    
    for _, row in top15_countries.iterrows():
        country_row = []
        for cluster_id in cluster_ids:
            percentage = row[f'聚类{cluster_id}_比例(%)']
            country_row.append(percentage)
        heatmap_data.append(country_row)
        country_names.append(row['国家'])
    
    if NUMPY_AVAILABLE:
        heatmap_data = np.array(heatmap_data)
    else:
        # 转换为简单的二维列表
        pass  # heatmap_data 已经是列表格式
    
    im = ax4.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
    ax4.set_title('各国聚类分布热力图（前15国）', fontsize=14, fontweight='bold')
    ax4.set_xlabel('聚类类型')
    ax4.set_ylabel('国家')
    ax4.set_xticks(range(len(cluster_ids)))
    ax4.set_xticklabels([f'聚类 {i}' for i in cluster_ids])
    ax4.set_yticks(range(len(country_names)))
    ax4.set_yticklabels(country_names)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax4)
    cbar.set_label('比例 (%)')
    
    # 在热力图上添加数值
    for i in range(len(country_names)):
        for j in range(len(cluster_ids)):
            text = ax4.text(j, i, f'{heatmap_data[i, j]:.1f}%',
                           ha="center", va="center", color="black", fontsize=8)
    
    # 5. 聚类多样性分析
    ax5 = plt.subplot(2, 3, 5)
    
    # 计算每个国家的聚类多样性（香农多样性指数）
    diversity_scores = []
    for _, row in country_stats_df.iterrows():
        proportions = []
        for cluster_id in cluster_ids:
            prop = row[f'聚类{cluster_id}_比例(%)'] / 100
            if prop > 0:
                proportions.append(prop)
        
        if len(proportions) > 0:
            if NUMPY_AVAILABLE:
                diversity = -sum(p * np.log(p) for p in proportions if p > 0)
            else:
                import math
                diversity = -sum(p * math.log(p) for p in proportions if p > 0)
        else:
            diversity = 0
        diversity_scores.append(diversity)
    
    country_stats_df['聚类多样性'] = diversity_scores
    
    # 绘制多样性分布直方图
    ax5.hist(diversity_scores, bins=20, color=colors[2], alpha=0.7, edgecolor='black')
    ax5.set_title('各国聚类多样性分布', fontsize=14, fontweight='bold')
    ax5.set_xlabel('聚类多样性指数')
    ax5.set_ylabel('国家数量')
    
    if NUMPY_AVAILABLE:
        mean_diversity = np.mean(diversity_scores)
    else:
        mean_diversity = sum(diversity_scores) / len(diversity_scores)
    
    ax5.axvline(mean_diversity, color='red', linestyle='--', 
               label=f'平均值: {mean_diversity:.3f}')
    ax5.legend()
    
    # 6. 城市数量与聚类多样性关系
    ax6 = plt.subplot(2, 3, 6)
    scatter = ax6.scatter(country_stats_df['城市总数'], country_stats_df['聚类多样性'],
                         c=country_stats_df['城市总数'], cmap='viridis', alpha=0.7)
    ax6.set_title('城市数量与聚类多样性关系', fontsize=14, fontweight='bold')
    ax6.set_xlabel('城市总数')
    ax6.set_ylabel('聚类多样性指数')
    
    # 添加趋势线
    if NUMPY_AVAILABLE:
        z = np.polyfit(country_stats_df['城市总数'], country_stats_df['聚类多样性'], 1)
        p = np.poly1d(z)
        ax6.plot(country_stats_df['城市总数'], p(country_stats_df['城市总数']), 
                "r--", alpha=0.8, label=f'趋势线 (R²={np.corrcoef(country_stats_df["城市总数"], country_stats_df["聚类多样性"])[0,1]**2:.3f})')
        ax6.legend()
    else:
        # 简单的线性趋势线计算
        x_vals = country_stats_df['城市总数'].values
        y_vals = country_stats_df['聚类多样性'].values
        n = len(x_vals)
        x_mean = sum(x_vals) / n
        y_mean = sum(y_vals) / n
        
        numerator = sum((x_vals[i] - x_mean) * (y_vals[i] - y_mean) for i in range(n))
        denominator = sum((x_vals[i] - x_mean) ** 2 for i in range(n))
        
        if denominator != 0:
            slope = numerator / denominator
            intercept = y_mean - slope * x_mean
            
            trend_x = [min(x_vals), max(x_vals)]
            trend_y = [slope * x + intercept for x in trend_x]
            ax6.plot(trend_x, trend_y, "r--", alpha=0.8, label='趋势线')
            ax6.legend()
    
    # 添加颜色条
    cbar2 = plt.colorbar(scatter, ax=ax6)
    cbar2.set_label('城市数量')
    
    plt.tight_layout()
    
    # 保存图表
    output_file = os.path.join(CHART_DIR, '国家聚类分布分析.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"可视化图表已保存到: {output_file}")
    
    plt.show()

# ==================== 主函数 ====================

def main():
    """
    主函数：执行完整的国家聚类分布分析
    """
    print("=" * 60)
    print("非洲城市发展聚类分析 - 国家分布统计")
    print("=" * 60)
    
    # 1. 加载数据
    df = load_cluster_data()
    if df is None:
        print("错误：无法加载数据")
        return
    
    print(f"\n数据概览:")
    print(f"- 总城市数: {len(df)}")
    
    # 检查国家列
    country_col = None
    for col in ['COUNTRY', 'Country', 'country', '国家']:
        if col in df.columns:
            country_col = col
            break
    
    if country_col:
        # 清理国家列中的NaN值
        df = df.dropna(subset=[country_col])
        print(f"- 总国家数: {df[country_col].nunique()}")
        country_list = [str(country) for country in df[country_col].unique()[:10] if pd.notna(country)]
        print(f"- 国家列表: {', '.join(country_list)}{'...' if df[country_col].nunique() > 10 else ''}")
    
    # 检查聚类列
    cluster_col = None
    for col in ['最优_kmeans_聚类', 'cluster', 'Cluster', 'kmeans_cluster']:
        if col in df.columns:
            cluster_col = col
            break
    
    if cluster_col:
        print(f"- 聚类类型: {sorted(df[cluster_col].unique())}")
        cluster_dist = df[cluster_col].value_counts().sort_index()
        for cluster_id, count in cluster_dist.items():
            print(f"  聚类 {cluster_id}: {count} 个城市 ({count/len(df)*100:.1f}%)")
    
    # 2. 分析国家聚类分布
    country_stats_df = analyze_country_cluster_distribution(df)
    if country_stats_df is None:
        print("错误：聚类分布分析失败")
        return
    
    # 3. 创建汇总统计
    summary_stats = create_summary_statistics(country_stats_df, df)
    
    # 4. 显示结果
    print("\n=== 汇总统计 ===")
    for key, value in summary_stats.items():
        print(f"{key}: {value}")
    
    print("\n=== 各国聚类分布统计（前10个国家）===")
    print(country_stats_df.head(10).to_string(index=False))
    
    # 5. 保存结果
    try:
        # 保存详细统计表
        output_file = os.path.join(OUTPUT_DIR, '各国聚类分布统计表.csv')
        country_stats_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n详细统计表已保存到: {output_file}")
        
        # 保存汇总统计
        summary_file = os.path.join(OUTPUT_DIR, '聚类分布汇总统计.csv')
        summary_df = pd.DataFrame(list(summary_stats.items()), columns=['统计项', '数值'])
        summary_df.to_csv(summary_file, index=False, encoding='utf-8-sig')
        print(f"汇总统计已保存到: {summary_file}")
        
        # 保存前20国家的简化表格
        simplified_cols = ['国家', '城市总数', '主导聚类', '主导聚类比例(%)']
        cluster_ids = sorted(df[cluster_col].unique())
        for cluster_id in cluster_ids:
            simplified_cols.extend([f'聚类{cluster_id}_数量', f'聚类{cluster_id}_比例(%)'])
        
        simplified_df = country_stats_df[simplified_cols].head(20)
        simplified_file = os.path.join(OUTPUT_DIR, '主要国家聚类分布表.csv')
        simplified_df.to_csv(simplified_file, index=False, encoding='utf-8-sig')
        print(f"主要国家统计表已保存到: {simplified_file}")
        
    except Exception as e:
        print(f"保存文件时出错: {e}")
    
    # 6. 创建可视化图表
    try:
        create_country_cluster_visualization(country_stats_df, df)
    except Exception as e:
        print(f"创建可视化图表时出错: {e}")
    
    print("\n=== 分析完成 ===")
    print(f"结果文件保存在: {OUTPUT_DIR}")
    print(f"图表文件保存在: {CHART_DIR}")

if __name__ == "__main__":
    main()