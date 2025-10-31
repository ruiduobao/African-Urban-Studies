# -*- coding: utf-8 -*-
"""
目的：测试改进后的聚类评分方法
功能：
1. 模拟不同范围的聚类评估指标值
2. 测试新的归一化方法的效果
3. 验证综合评分的合理性
4. 对比新旧评分方法的差异

作者：锐多宝 (ruiduobao)
日期：2025-01-17
版本：v1.0
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def old_scoring_method(silhouette, ch_score, db_score, balance_score):
    """
    原始的评分方法
    """
    normalized_silhouette = (silhouette + 1) / 2  # 归一化到[0,1]
    normalized_ch = np.log(ch_score) / 10  # 对数归一化
    normalized_db = 1 / (1 + db_score)  # 倒数归一化
    normalized_balance = 1 / (1 + balance_score)  # 倒数归一化
    
    composite_score = (
        0.4 * normalized_silhouette + 
        0.2 * normalized_ch + 
        0.2 * normalized_db + 
        0.2 * normalized_balance
    )
    
    return composite_score, {
        'silhouette': normalized_silhouette,
        'ch': normalized_ch,
        'db': normalized_db,
        'balance': normalized_balance
    }

def new_scoring_method(silhouette, ch_score, db_score, balance_score):
    """
    改进的评分方法
    """
    # 1. 轮廓系数归一化：从[-1,1]映射到[0,1]
    normalized_silhouette = (silhouette + 1) / 2
    
    # 2. CH指数归一化：使用更稳健的方法
    # CH指数通常在几十到几千之间，使用分段线性归一化
    if ch_score <= 100:
        normalized_ch = ch_score / 100  # 小值线性映射
    elif ch_score <= 1000:
        normalized_ch = 0.5 + (ch_score - 100) / 1800  # 中值压缩映射
    else:
        normalized_ch = 0.9 + min((ch_score - 1000) / 10000, 0.1)  # 大值限制映射
    
    # 3. DB指数归一化：值越小越好，使用改进的倒数归一化
    normalized_db = 1 / (1 + db_score)
    
    # 4. 平衡性归一化：标准差系数越小越好
    normalized_balance = 1 / (1 + balance_score)
    
    # 5. 综合评分：调整权重，更加平衡各指标
    composite_score = (
        0.35 * normalized_silhouette +   # 轮廓系数权重略降
        0.25 * normalized_ch +          # CH指数权重提升
        0.25 * normalized_db +          # DB指数权重提升
        0.15 * normalized_balance       # 平衡性权重适中
    )
    
    return composite_score, {
        'silhouette': normalized_silhouette,
        'ch': normalized_ch,
        'db': normalized_db,
        'balance': normalized_balance
    }

def generate_test_data():
    """
    生成测试数据：模拟不同范围的聚类评估指标
    """
    np.random.seed(42)
    
    # 生成不同质量的聚类结果
    test_cases = []
    
    # 案例1：高质量聚类（高轮廓系数，高CH指数，低DB指数，低平衡性）
    for i in range(10):
        test_cases.append({
            'case_type': '高质量聚类',
            'silhouette': np.random.uniform(0.5, 0.8),
            'ch_score': np.random.uniform(500, 2000),
            'db_score': np.random.uniform(0.5, 1.0),
            'balance_score': np.random.uniform(0.1, 0.3)
        })
    
    # 案例2：中等质量聚类
    for i in range(10):
        test_cases.append({
            'case_type': '中等质量聚类',
            'silhouette': np.random.uniform(0.2, 0.5),
            'ch_score': np.random.uniform(100, 500),
            'db_score': np.random.uniform(1.0, 2.0),
            'balance_score': np.random.uniform(0.3, 0.6)
        })
    
    # 案例3：低质量聚类
    for i in range(10):
        test_cases.append({
            'case_type': '低质量聚类',
            'silhouette': np.random.uniform(-0.2, 0.2),
            'ch_score': np.random.uniform(10, 100),
            'db_score': np.random.uniform(2.0, 4.0),
            'balance_score': np.random.uniform(0.6, 1.2)
        })
    
    # 案例4：极端CH指数值测试
    for i in range(5):
        test_cases.append({
            'case_type': '极高CH指数',
            'silhouette': np.random.uniform(0.3, 0.7),
            'ch_score': np.random.uniform(5000, 20000),
            'db_score': np.random.uniform(0.8, 1.5),
            'balance_score': np.random.uniform(0.2, 0.5)
        })
    
    # 案例5：极低CH指数值测试
    for i in range(5):
        test_cases.append({
            'case_type': '极低CH指数',
            'silhouette': np.random.uniform(0.1, 0.4),
            'ch_score': np.random.uniform(1, 20),
            'db_score': np.random.uniform(1.5, 3.0),
            'balance_score': np.random.uniform(0.4, 0.8)
        })
    
    return pd.DataFrame(test_cases)

def test_scoring_methods():
    """
    测试新旧评分方法
    """
    print("=" * 60)
    print("聚类评分方法测试")
    print("=" * 60)
    
    # 生成测试数据
    test_data = generate_test_data()
    print(f"生成 {len(test_data)} 个测试案例")
    
    # 计算新旧评分
    results = []
    
    for idx, row in test_data.iterrows():
        # 原始方法
        old_score, old_components = old_scoring_method(
            row['silhouette'], row['ch_score'], row['db_score'], row['balance_score']
        )
        
        # 改进方法
        new_score, new_components = new_scoring_method(
            row['silhouette'], row['ch_score'], row['db_score'], row['balance_score']
        )
        
        results.append({
            'case_type': row['case_type'],
            'silhouette': row['silhouette'],
            'ch_score': row['ch_score'],
            'db_score': row['db_score'],
            'balance_score': row['balance_score'],
            'old_score': old_score,
            'new_score': new_score,
            'score_diff': new_score - old_score,
            'old_ch_norm': old_components['ch'],
            'new_ch_norm': new_components['ch'],
            'ch_norm_diff': new_components['ch'] - old_components['ch']
        })
    
    results_df = pd.DataFrame(results)
    
    # 输出统计结果
    print("\n各类型聚类的评分对比:")
    print("-" * 60)
    
    for case_type in results_df['case_type'].unique():
        subset = results_df[results_df['case_type'] == case_type]
        print(f"\n{case_type} ({len(subset)} 个案例):")
        print(f"  原始评分: {subset['old_score'].mean():.3f} ± {subset['old_score'].std():.3f}")
        print(f"  改进评分: {subset['new_score'].mean():.3f} ± {subset['new_score'].std():.3f}")
        print(f"  评分差异: {subset['score_diff'].mean():.3f} ± {subset['score_diff'].std():.3f}")
        print(f"  CH归一化差异: {subset['ch_norm_diff'].mean():.3f} ± {subset['ch_norm_diff'].std():.3f}")
    
    # 创建可视化
    create_comparison_plots(results_df)
    
    return results_df

def create_comparison_plots(results_df):
    """
    创建对比图表
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 新旧评分对比散点图
    axes[0, 0].scatter(results_df['old_score'], results_df['new_score'], 
                      c=results_df['case_type'].astype('category').cat.codes, 
                      alpha=0.7, s=50)
    axes[0, 0].plot([0, 1], [0, 1], 'r--', alpha=0.5)  # 对角线
    axes[0, 0].set_xlabel('原始评分方法')
    axes[0, 0].set_ylabel('改进评分方法')
    axes[0, 0].set_title('新旧评分方法对比')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. CH指数归一化对比
    axes[0, 1].scatter(results_df['ch_score'], results_df['old_ch_norm'], 
                      alpha=0.7, s=30, label='原始方法', color='blue')
    axes[0, 1].scatter(results_df['ch_score'], results_df['new_ch_norm'], 
                      alpha=0.7, s=30, label='改进方法', color='red')
    axes[0, 1].set_xlabel('CH指数原始值')
    axes[0, 1].set_ylabel('归一化后的值')
    axes[0, 1].set_title('CH指数归一化方法对比')
    axes[0, 1].set_xscale('log')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 不同类型聚类的评分分布
    case_types = results_df['case_type'].unique()
    x_pos = np.arange(len(case_types))
    
    old_means = [results_df[results_df['case_type'] == ct]['old_score'].mean() for ct in case_types]
    new_means = [results_df[results_df['case_type'] == ct]['new_score'].mean() for ct in case_types]
    old_stds = [results_df[results_df['case_type'] == ct]['old_score'].std() for ct in case_types]
    new_stds = [results_df[results_df['case_type'] == ct]['new_score'].std() for ct in case_types]
    
    width = 0.35
    axes[1, 0].bar(x_pos - width/2, old_means, width, yerr=old_stds, 
                  label='原始方法', alpha=0.7, capsize=5)
    axes[1, 0].bar(x_pos + width/2, new_means, width, yerr=new_stds, 
                  label='改进方法', alpha=0.7, capsize=5)
    axes[1, 0].set_xlabel('聚类类型')
    axes[1, 0].set_ylabel('综合评分')
    axes[1, 0].set_title('不同聚类类型的评分对比')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(case_types, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 评分差异分布
    axes[1, 1].hist(results_df['score_diff'], bins=20, alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(x=0, color='red', linestyle='--', alpha=0.7)
    axes[1, 1].set_xlabel('评分差异 (新方法 - 原方法)')
    axes[1, 1].set_ylabel('频次')
    axes[1, 1].set_title('评分差异分布')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'charts/评分方法对比分析_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n对比图表已保存到: charts/评分方法对比分析_{timestamp}.png")

def analyze_ch_normalization():
    """
    专门分析CH指数归一化的改进效果
    """
    print("\n=" * 60)
    print("CH指数归一化方法分析")
    print("=" * 60)
    
    # 生成CH指数测试范围
    ch_values = np.logspace(0, 4, 100)  # 从1到10000
    
    old_normalized = []
    new_normalized = []
    
    for ch in ch_values:
        # 原始方法
        old_norm = np.log(ch) / 10
        old_normalized.append(old_norm)
        
        # 改进方法
        if ch <= 100:
            new_norm = ch / 100
        elif ch <= 1000:
            new_norm = 0.5 + (ch - 100) / 1800
        else:
            new_norm = 0.9 + min((ch - 1000) / 10000, 0.1)
        new_normalized.append(new_norm)
    
    # 创建对比图
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.semilogx(ch_values, old_normalized, 'b-', label='原始方法 (log/10)', linewidth=2)
    plt.semilogx(ch_values, new_normalized, 'r-', label='改进方法 (分段线性)', linewidth=2)
    plt.xlabel('CH指数原始值')
    plt.ylabel('归一化后的值')
    plt.title('CH指数归一化方法对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.2)
    
    plt.subplot(2, 1, 2)
    diff = np.array(new_normalized) - np.array(old_normalized)
    plt.semilogx(ch_values, diff, 'g-', linewidth=2)
    plt.xlabel('CH指数原始值')
    plt.ylabel('归一化差异 (新方法 - 原方法)')
    plt.title('归一化方法差异')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    # 保存图片
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'charts/CH指数归一化对比_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nCH指数归一化对比图已保存到: charts/CH指数归一化对比_{timestamp}.png")
    
    # 输出关键点的对比
    key_points = [10, 50, 100, 500, 1000, 5000, 10000]
    print("\n关键CH指数值的归一化对比:")
    print("-" * 40)
    print(f"{'CH指数':<8} {'原始方法':<10} {'改进方法':<10} {'差异':<8}")
    print("-" * 40)
    
    for ch in key_points:
        old_norm = np.log(ch) / 10
        if ch <= 100:
            new_norm = ch / 100
        elif ch <= 1000:
            new_norm = 0.5 + (ch - 100) / 1800
        else:
            new_norm = 0.9 + min((ch - 1000) / 10000, 0.1)
        
        diff = new_norm - old_norm
        print(f"{ch:<8} {old_norm:<10.3f} {new_norm:<10.3f} {diff:<8.3f}")

if __name__ == "__main__":
    # 确保输出目录存在
    import os
    os.makedirs('charts', exist_ok=True)
    
    # 运行测试
    print("开始测试改进的聚类评分方法...")
    
    # 1. 测试新旧评分方法
    results_df = test_scoring_methods()
    
    # 2. 专门分析CH指数归一化
    analyze_ch_normalization()
    
    # 3. 保存测试结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_df.to_csv(f'评分方法测试结果_{timestamp}.csv', index=False, encoding='utf-8-sig')
    print(f"\n测试结果已保存到: 评分方法测试结果_{timestamp}.csv")
    
    print("\n测试完成！")
    print("\n主要改进:")
    print("1. CH指数使用分段线性归一化，避免了对数方法的不稳定性")
    print("2. 调整了综合评分权重，更加平衡各个指标")
    print("3. 增加了详细的归一化值输出，便于调试和分析")