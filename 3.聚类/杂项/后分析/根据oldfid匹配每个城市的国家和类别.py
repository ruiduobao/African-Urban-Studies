import pandas as pd
import os

def match_country_and_cluster_by_oldfid():
    """
    根据old_fid匹配每个城市的国家和聚类类别
    """
    
    # 定义文件路径
    base_path = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\results\最终聚类结果_2025.08.11\表格数据"
    
    cluster_file = os.path.join(base_path, "ID和聚类结果对应表.csv")
    country_file = os.path.join(base_path, "oldfid和国家区域结果对应表.csv")
    
    # 检查文件是否存在
    if not os.path.exists(cluster_file):
        print(f"错误：找不到聚类结果文件: {cluster_file}")
        return None
        
    if not os.path.exists(country_file):
        print(f"错误：找不到国家区域文件: {country_file}")
        return None
    
    try:
        # 读取CSV文件
        print("正在读取聚类结果文件...")
        cluster_df = pd.read_csv(cluster_file)
        print(f"聚类结果数据形状: {cluster_df.shape}")
        
        print("正在读取国家区域文件...")
        country_df = pd.read_csv(country_file)
        print(f"国家区域数据形状: {country_df.shape}")
        
        # 显示数据预览
        print("\n聚类结果数据预览:")
        print(cluster_df.head())
        print("\n国家区域数据预览:")
        print(country_df.head())
        
        # 根据old_fid合并数据
        print("\n正在根据old_fid合并数据...")
        merged_df = pd.merge(cluster_df, country_df, on='old_fid', how='inner')
        print(f"合并后数据形状: {merged_df.shape}")
        
        # 检查合并结果
        if merged_df.empty:
            print("警告：合并后的数据为空，请检查old_fid列是否匹配")
            return None
            
        # 显示合并后的数据预览
        print("\n合并后数据预览:")
        print(merged_df.head(10))
        
        # 统计分析
        print("\n=== 数据统计分析 ===")
        print(f"总城市数量: {len(merged_df)}")
        print(f"涉及国家数量: {merged_df['COUNTRY'].nunique()}")
        print(f"聚类类别数量: {merged_df['Cluster_Label'].nunique()}")
        
        # 按国家统计
        print("\n按国家统计城市数量:")
        country_stats = merged_df['COUNTRY'].value_counts()
        print(country_stats.head(10))
        
        # 按聚类类别统计
        print("\n按聚类类别统计城市数量:")
        cluster_stats = merged_df['Cluster_Label'].value_counts().sort_index()
        print(cluster_stats)
        
        # 国家与聚类的交叉统计
        print("\n国家与聚类类别的交叉统计:")
        cross_stats = pd.crosstab(merged_df['COUNTRY'], merged_df['Cluster_Label'], margins=True)
        print(cross_stats)
        
        # 保存合并后的结果
        output_file = os.path.join(base_path, "城市国家聚类完整对应表.csv")
        merged_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n合并结果已保存到: {output_file}")
        
        # 保存统计分析结果
        stats_file = os.path.join(base_path, "国家聚类统计分析.txt")
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write("=== 城市国家聚类统计分析报告 ===\n\n")
            f.write(f"总城市数量: {len(merged_df)}\n")
            f.write(f"涉及国家数量: {merged_df['COUNTRY'].nunique()}\n")
            f.write(f"聚类类别数量: {merged_df['Cluster_Label'].nunique()}\n\n")
            
            f.write("按国家统计城市数量:\n")
            f.write(str(country_stats))
            f.write("\n\n按聚类类别统计城市数量:\n")
            f.write(str(cluster_stats))
            f.write("\n\n国家与聚类类别的交叉统计:\n")
            f.write(str(cross_stats))
            
        print(f"统计分析报告已保存到: {stats_file}")
        
        return merged_df
        
    except Exception as e:
        print(f"处理过程中出现错误: {str(e)}")
        return None

def generate_country_cluster_summary_table(merged_df, base_path):
    """
    生成每个国家的聚类统计汇总表
    包含：国家全称、简称、各聚类的个数和比例
    """
    if merged_df is None:
        print("错误：没有可用的合并数据")
        return None
        
    print("\n=== 生成国家聚类汇总表 ===")
    
    # 获取所有国家
    countries = merged_df[['COUNTRY_ISO', 'COUNTRY']].drop_duplicates().sort_values('COUNTRY')
    
    # 初始化结果列表
    summary_data = []
    
    # 遍历每个国家
    for _, row in countries.iterrows():
        country_iso = row['COUNTRY_ISO']  # 国家简称
        country_name = row['COUNTRY']     # 国家全称
        
        # 获取该国家的数据
        country_data = merged_df[merged_df['COUNTRY'] == country_name]
        
        if country_data.empty:
            continue
            
        # 计算总城市数（只计算聚类0、1、2的城市，不包括聚类10）
        main_clusters_data = country_data[country_data['Cluster_Label'].isin([0, 1, 2])]
        total_main_cities = len(main_clusters_data)
        
        # 统计各聚类的数量
        cluster_counts = country_data['Cluster_Label'].value_counts().sort_index()
        
        # 获取各聚类的数量
        cluster_0_count = cluster_counts.get(0, 0)
        cluster_1_count = cluster_counts.get(1, 0)
        cluster_2_count = cluster_counts.get(2, 0)
        cluster_10_count = cluster_counts.get(10, 0)
        
        # 计算比例（基于聚类0、1、2的总和）
        if total_main_cities > 0:
            cluster_0_ratio = (cluster_0_count / total_main_cities) * 100
            cluster_1_ratio = (cluster_1_count / total_main_cities) * 100
            cluster_2_ratio = (cluster_2_count / total_main_cities) * 100
        else:
            cluster_0_ratio = cluster_1_ratio = cluster_2_ratio = 0
        
        # 添加到结果列表
        summary_data.append({
            '国家简称': country_iso,
            '国家全称': country_name,
            '聚类0个数': cluster_0_count,
            '聚类0比例(%)': round(cluster_0_ratio, 2),
            '聚类1个数': cluster_1_count,
            '聚类1比例(%)': round(cluster_1_ratio, 2),
            '聚类2个数': cluster_2_count,
            '聚类2比例(%)': round(cluster_2_ratio, 2),
            '聚类10个数': cluster_10_count,
            '主要聚类总数(0+1+2)': total_main_cities,
            '总城市数': len(country_data)
        })
    
    # 创建DataFrame
    summary_df = pd.DataFrame(summary_data)
    
    # 按总城市数排序（降序）
    summary_df = summary_df.sort_values('总城市数', ascending=False)
    
    # 显示结果
    print(f"\n生成了 {len(summary_df)} 个国家的聚类统计表")
    print("\n前10个国家的统计结果:")
    print(summary_df.head(10).to_string(index=False))
    
    # 保存到CSV文件
    output_file = os.path.join(base_path, "各国家聚类统计汇总表.csv")
    summary_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n国家聚类汇总表已保存到: {output_file}")
    
    # 保存到Excel文件（更好的格式）
    excel_file = os.path.join(base_path, "各国家聚类统计汇总表.xlsx")
    with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='国家聚类统计', index=False)
    print(f"Excel格式文件已保存到: {excel_file}")
    
    # 生成详细的统计报告
    report_file = os.path.join(base_path, "国家聚类汇总分析报告.txt")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=== 各国家聚类统计汇总分析报告 ===\n\n")
        f.write(f"统计时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"统计国家数量: {len(summary_df)}\n")
        f.write(f"总城市数量: {summary_df['总城市数'].sum()}\n")
        f.write(f"主要聚类城市数量(0+1+2): {summary_df['主要聚类总数(0+1+2)'].sum()}\n")
        f.write(f"聚类10城市数量: {summary_df['聚类10个数'].sum()}\n\n")
        
        f.write("说明:\n")
        f.write("- 聚类0、1、2比例是基于这三个聚类的总和计算的\n")
        f.write("- 聚类10被单独统计，不参与比例计算\n")
        f.write("- 国家按总城市数量降序排列\n\n")
        
        f.write("完整统计表:\n")
        f.write(summary_df.to_string(index=False))
        
    print(f"详细分析报告已保存到: {report_file}")
    
    return summary_df

def analyze_specific_country(merged_df, country_name):
    """
    分析特定国家的聚类分布
    """
    if merged_df is None:
        print("错误：没有可用的合并数据")
        return
        
    country_data = merged_df[merged_df['COUNTRY'] == country_name]
    
    if country_data.empty:
        print(f"未找到国家 '{country_name}' 的数据")
        available_countries = merged_df['COUNTRY'].unique()
        print(f"可用的国家列表: {list(available_countries)[:10]}...")  # 显示前10个
        return
        
    print(f"\n=== {country_name} 聚类分析 ===")
    print(f"城市总数: {len(country_data)}")
    
    cluster_dist = country_data['Cluster_Label'].value_counts().sort_index()
    print("\n聚类分布:")
    for cluster, count in cluster_dist.items():
        percentage = (count / len(country_data)) * 100
        print(f"聚类 {cluster}: {count} 个城市 ({percentage:.1f}%)")

def main():
    """
    主函数
    """
    print("开始根据old_fid匹配城市的国家和聚类类别...")
    
    # 定义基础路径
    base_path = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\results\最终聚类结果_2025.08.11\表格数据"
    
    # 执行匹配和合并
    merged_data = match_country_and_cluster_by_oldfid()
    
    if merged_data is not None:
        print("\n匹配完成！")
        
        # 生成国家聚类汇总表
        summary_table = generate_country_cluster_summary_table(merged_data, base_path)
        
        # 示例：分析尼日利亚的聚类分布
        analyze_specific_country(merged_data, 'Nigeria')
        
        # 可以继续分析其他国家
        # analyze_specific_country(merged_data, '其他国家名称')
        
        print("\n=== 处理完成 ===")
        print("生成的文件:")
        print("1. 城市国家聚类完整对应表.csv - 完整的城市数据")
        print("2. 各国家聚类统计汇总表.csv - 国家聚类统计表")
        print("3. 各国家聚类统计汇总表.xlsx - Excel格式的统计表")
        print("4. 国家聚类统计分析.txt - 基础统计报告")
        print("5. 国家聚类汇总分析报告.txt - 详细汇总报告")
        
    else:
        print("匹配失败，请检查数据文件")

if __name__ == "__main__":
    main()