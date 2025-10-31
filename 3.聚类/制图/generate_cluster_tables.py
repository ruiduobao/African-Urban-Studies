# -*- coding: utf-8 -*-
"""
聚类特征数据表格生成器

目的：读取聚类特征数据CSV文件，按照Cluster_Label进行分组，
     为每个特征生成单独的表格，每个表格的列名为不同的聚类标签
     
新增功能：
     - 为LEI发展类型特征（如LEI_2020-2015发展类型）自动生成频数统计表
     - 统计每个cluster中不同发展类型值（1、2、3等）的出现频数和百分比
     - 生成三种类型的表格：原始数据、统计信息、频数统计（仅LEI发展类型特征）

作者：锐多宝 (ruiduobao)
日期：2025年
"""

import pandas as pd
import os
import numpy as np
from datetime import datetime

def generate_cluster_feature_tables(csv_path: str, output_dir: str = 'table'):
    """
    读取CSV文件，按照Cluster_Label分组，为每个特征生成单独的表格
    
    Args:
        csv_path (str): 输入CSV文件路径
        output_dir (str): 输出目录路径
    """
    
    # --- 1. 创建日志记录 ---
    log_messages = []
    start_time = datetime.now()
    log_messages.append(f"开始处理时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # --- 2. 读取CSV数据 ---
        print("正在读取CSV文件...")
        df = pd.read_csv(csv_path, encoding='utf-8')
        log_messages.append(f"成功读取CSV文件: {csv_path}")
        log_messages.append(f"数据形状: {df.shape}")
        
        # --- 3. 检查数据结构 ---
        print(f"数据形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        
        # 确保Cluster_Label列存在
        if 'Cluster_Label' not in df.columns:
            raise ValueError("数据中未找到'Cluster_Label'列")
        
        # --- 4. 创建输出目录 ---
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"创建输出目录: {output_dir}")
            log_messages.append(f"创建输出目录: {output_dir}")
        
        # --- 5. 识别特征列（排除City_ID和Cluster_Label） ---
        exclude_columns = ['City_ID', 'Cluster_Label']
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        print(f"识别到 {len(feature_columns)} 个特征列:")
        for i, col in enumerate(feature_columns, 1):
            print(f"  {i}. {col}")
        
        log_messages.append(f"特征列数量: {len(feature_columns)}")
        log_messages.append(f"特征列: {feature_columns}")
        
        # --- 6. 获取所有聚类标签并排序 ---
        cluster_labels = sorted(df['Cluster_Label'].unique())
        print(f"\n聚类标签: {cluster_labels}")
        log_messages.append(f"聚类标签: {cluster_labels}")
        
        # --- 7. 为每个特征生成表格 ---
        print("\n开始生成特征表格...")
        
        for i, feature in enumerate(feature_columns, 1):
            print(f"\n处理特征 {i}/{len(feature_columns)}: {feature}")
            
            # 创建一个新的DataFrame来存储该特征的聚类数据
            feature_table = pd.DataFrame()
            
            # 为每个聚类标签创建一列
            for cluster in cluster_labels:
                # 获取该聚类的该特征数据
                cluster_data = df[df['Cluster_Label'] == cluster][feature].values
                
                # 将数据添加到表格中（用NaN填充较短的列）
                if feature_table.empty:
                    feature_table[cluster] = pd.Series(cluster_data)
                else:
                    # 确保所有列长度一致
                    max_len = max(len(feature_table), len(cluster_data))
                    
                    # 扩展现有DataFrame
                    if len(feature_table) < max_len:
                        feature_table = feature_table.reindex(range(max_len))
                    
                    # 添加新列
                    new_series = pd.Series(cluster_data)
                    if len(new_series) < max_len:
                        new_series = new_series.reindex(range(max_len))
                    
                    feature_table[cluster] = new_series
            
            # --- 8. 计算统计信息 ---
            stats_table = pd.DataFrame()
            for cluster in cluster_labels:
                cluster_stats = {
                    '数量': feature_table[cluster].count(),
                    '均值': feature_table[cluster].mean(),
                    '标准差': feature_table[cluster].std(),
                    '最小值': feature_table[cluster].min(),
                    '25%分位数': feature_table[cluster].quantile(0.25),
                    '中位数': feature_table[cluster].median(),
                    '75%分位数': feature_table[cluster].quantile(0.75),
                    '最大值': feature_table[cluster].max()
                }
                stats_table[cluster] = pd.Series(cluster_stats)
            
            # --- 8.1 针对LEI发展类型特征添加频数统计 ---
            frequency_table = None
            if 'LEI 2020-2015发展类型' in feature or 'LEI发展类型' in feature:
                print(f"  检测到LEI发展类型特征，生成频数统计表...")
                frequency_table = pd.DataFrame()
                
                # 获取所有可能的发展类型值
                all_values = sorted(df[feature].dropna().unique())
                print(f"  发现的发展类型值: {all_values}")
                
                # 为每个聚类计算频数统计
                for cluster in cluster_labels:
                    cluster_data = feature_table[cluster].dropna()
                    value_counts = cluster_data.value_counts().sort_index()
                    
                    # 确保所有可能的值都包含在频数统计中（缺失的值设为0）
                    frequency_stats = {}
                    for value in all_values:
                        frequency_stats[f'值_{int(value)}_频数'] = value_counts.get(value, 0)
                    
                    # 添加百分比统计
                    total_count = cluster_data.count()
                    if total_count > 0:
                        for value in all_values:
                            count = value_counts.get(value, 0)
                            percentage = (count / total_count) * 100
                            frequency_stats[f'值_{int(value)}_百分比'] = round(percentage, 2)
                    
                    frequency_table[cluster] = pd.Series(frequency_stats)
                
                log_messages.append(f"为特征 {feature} 生成了频数统计表")
            
            # --- 9. 保存原始数据表格 ---
            # 清理特征名称，使其适合作为文件名
            safe_feature_name = "".join([c if c.isalnum() or c in '()_-' else "_" for c in feature])
            
            # 保存原始数据
            raw_output_path = os.path.join(output_dir, f"{safe_feature_name}_原始数据.csv")
            feature_table.to_csv(raw_output_path, index=False, encoding='utf-8-sig')
            print(f"  保存原始数据: {raw_output_path}")
            
            # 保存统计信息
            stats_output_path = os.path.join(output_dir, f"{safe_feature_name}_统计信息.csv")
            stats_table.to_csv(stats_output_path, encoding='utf-8-sig')
            print(f"  保存统计信息: {stats_output_path}")
            
            # --- 9.1 保存频数统计表（如果存在） ---
            if frequency_table is not None:
                frequency_output_path = os.path.join(output_dir, f"{safe_feature_name}_频数统计.csv")
                frequency_table.to_csv(frequency_output_path, encoding='utf-8-sig')
                print(f"  保存频数统计: {frequency_output_path}")
                log_messages.append(f"为特征 {feature} 保存了频数统计表")
            
            log_messages.append(f"处理完成特征: {feature}")
        
        # --- 10. 生成汇总报告 ---
        print("\n生成汇总报告...")
        summary_report = []
        summary_report.append("=" * 60)
        summary_report.append("聚类特征数据表格生成报告")
        summary_report.append("=" * 60)
        summary_report.append(f"处理时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_report.append(f"输入文件: {csv_path}")
        summary_report.append(f"输出目录: {output_dir}")
        summary_report.append(f"数据形状: {df.shape}")
        summary_report.append(f"聚类数量: {len(cluster_labels)}")
        summary_report.append(f"聚类标签: {cluster_labels}")
        summary_report.append(f"特征数量: {len(feature_columns)}")
        summary_report.append("\n特征列表:")
        for i, feature in enumerate(feature_columns, 1):
            summary_report.append(f"  {i:2d}. {feature}")
        
        summary_report.append("\n每个聚类的样本数量:")
        cluster_counts = df['Cluster_Label'].value_counts().sort_index()
        for cluster, count in cluster_counts.items():
            summary_report.append(f"  {cluster}: {count} 个样本")
        
        end_time = datetime.now()
        processing_time = end_time - start_time
        summary_report.append(f"\n处理完成时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_report.append(f"总处理时间: {processing_time}")
        summary_report.append("=" * 60)
        
        # 保存汇总报告
        report_path = os.path.join(output_dir, "聚类特征表格生成报告.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(summary_report))
        
        print(f"\n汇总报告已保存: {report_path}")
        
        # --- 11. 保存处理日志 ---
        log_messages.extend(summary_report)
        log_path = os.path.join(output_dir, "处理日志.txt")
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(log_messages))
        
        print(f"\n=== 处理完成 ===")
        print(f"共处理 {len(feature_columns)} 个特征")
        print(f"生成表格文件：")
        print(f"  - {len(feature_columns)} 个原始数据表格")
        print(f"  - {len(feature_columns)} 个统计信息表格")
        
        # 检查是否有LEI发展类型特征
        lei_features = [f for f in feature_columns if 'LEI_2020-2015发展类型' in f or 'LEI发展类型' in f]
        if lei_features:
            print(f"  - {len(lei_features)} 个频数统计表格（LEI发展类型特征）")
            print(f"  LEI发展类型特征: {lei_features}")
        
        print(f"所有文件已保存到: {output_dir}")
        
    except Exception as e:
        error_msg = f"处理过程中发生错误: {str(e)}"
        print(f"错误: {error_msg}")
        log_messages.append(error_msg)
        
        # 保存错误日志
        if 'output_dir' in locals():
            error_log_path = os.path.join(output_dir, "错误日志.txt")
            with open(error_log_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(log_messages))
            print(f"错误日志已保存: {error_log_path}")
        
        raise e


if __name__ == '__main__':
    # --- 配置文件路径 ---
    CSV_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\results\results_20250811_112427\表格数据\聚类特征数据表.csv"
    OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\制图\table"
    
    # --- 运行主函数 ---
    print("聚类特征数据表格生成器")
    print("=" * 40)
    
    generate_cluster_feature_tables(
        csv_path=CSV_PATH,
        output_dir=OUTPUT_DIR
    )