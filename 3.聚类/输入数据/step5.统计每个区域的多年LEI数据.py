# 脚本目的：基于LEI统计结果_完整信息.csv文件，统计每个区域在每个时期不同城市增长类型的占比，并为每个区域绘制趋势图。
# 时间段如'1978-1972'将被解析为中点年份用于X轴。
# 按区域分组，为每个区域生成单独的图表。

import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os
import numpy as np
import matplotlib

# 设置字体为Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# 定义输入CSV文件路径
csv_path = 'F:\\BaiduSyncdisk\\论文\\非洲城市发展和驱动力分析\\代码\\基于GISA不透水面分析_2025.07.16\\1.数据处理和数据提取\\计算LEI\\给各个城市汇总所在区域\\LEI统计结果_含区域信息.csv'  # 输入CSV路径

# 读取CSV文件
df = pd.read_csv(csv_path, keep_default_na=False)  # 使用pandas读取CSV数据，确保NA不被解释为缺失值
print(f"数据加载完成，共{len(df)}条记录")  # 打印数据加载信息
print(f"包含的区域: {df['Region'].unique()}")  # 打印包含的区域

# 解析时期为年份：假设'1978-1972'，取最大年份
df['year'] = df['period'].apply(lambda x: max(int(x.split('-')[0]), int(x.split('-')[1])))  # 计算时期的最大年份

# 获取所有区域，过滤掉空值
regions = df['Region'].dropna().unique()  # 获取所有唯一区域
print(f"发现的区域: {regions}")

# 定义区域名称映射
region_names = {
    'WA': 'West Africa',
    'EA': 'East Africa', 
    'CA': 'Central Africa',
    'SA': 'Southern Africa',
    'NA': 'North Africa'
}

# 创建输出目录
output_path = os.path.dirname(csv_path)  # 输出目录
region_output_path = os.path.join(output_path, '各区域LEI趋势图')  # 区域图表输出目录
if not os.path.exists(region_output_path):
    os.makedirs(region_output_path)  # 创建目录
    print(f"创建输出目录: {region_output_path}")  # 打印目录创建信息

# 定义颜色和标签，匹配图片：假设Outlying为Leap-frogging (light blue), Infilling (light green), Edge-expansion (dark green)
colors = {'Outlying Dominant': '#add8e6', 'Infilling Dominant': '#90ee90', 'Edge-expansion Dominant': '#006400'}  # 浅蓝、浅绿、深绿
labels = {'Outlying Dominant': 'Leap-frogging', 'Infilling Dominant': 'Infilling', 'Edge-expansion Dominant': 'Edge-expansion'}

# 排序类型以匹配堆叠顺序：底部Edge-expansion, 中间Infilling, 顶部Outlying
types_order = ['Edge-expansion Dominant', 'Infilling Dominant', 'Outlying Dominant']

# 为每个区域生成图表
for region in regions:
    # 跳过空值区域
    if pd.isna(region) or region == '' or str(region).lower() == 'nan':
        continue
        
    print(f"\n正在处理区域: {region} ({region_names.get(region, region)})")  # 打印当前处理的区域
    
    # 筛选当前区域的数据
    region_df = df[df['Region'] == region].copy()  # 筛选区域数据
    print(f"区域 {region} 共有 {len(region_df)} 条记录")  # 打印区域记录数
    
    # 按年份和增长类型分组统计城市数量
    grouped = region_df.groupby(['year', 'growth_type']).size().unstack(fill_value=0)  # 分组并计算每个年份各类型的城市数
    
    # 计算每个年份的总城市数
    total_cities = grouped.sum(axis=1)  # 每年的总城市数
    
    # 计算占比
    percentages = grouped.div(total_cities, axis=0) * 100  # 计算百分比
    
    # 准备绘图
    plt.figure(figsize=(12, 8))  # 设置图大小
    
    # 定义years和x
    years = percentages.index
    x = np.arange(len(years))
    
    # 绘制堆叠柱状图
    bottom = np.zeros(len(years))
    for growth_type in types_order:
        if growth_type in percentages.columns:
            plt.bar(x, percentages[growth_type], bottom=bottom, label=labels.get(growth_type, growth_type), color=colors[growth_type])  # 堆叠柱状
            bottom += percentages[growth_type]
    
    # 添加每个年份的总城市数标签
    for i, total in enumerate(total_cities):
        plt.text(x[i], 100 + 2, f'N={int(total)}', ha='center', va='bottom', fontsize=10)

    # 设置图表标题和标签
    plt.xticks(x, years.astype(int))  # 设置X轴标签为整数年份
    plt.xlabel('Year', fontsize=16)  # X轴标签
    plt.ylabel('Percentage (%)', fontsize=16)  # Y轴标签
    plt.title(f'Impervious Expansion Types in {region_names.get(region, region)}', fontsize=18, fontweight='bold')  # 区域标题
    plt.legend(loc='upper left', fontsize=15)  # 图例位置
    plt.ylim(0, 110)  # 设置Y轴范围
    
    # 添加网格
    plt.grid(True, alpha=0.3)  # 添加网格
    
    # 保存图片
    region_filename = f'{region}_{region_names.get(region, region).replace(" ", "_").replace("(", "").replace(")", "")}_LEI趋势图.png'
    region_file_path = os.path.join(region_output_path, region_filename)  # 区域图表文件路径
    plt.tight_layout()  # 调整布局
    plt.savefig(region_file_path, dpi=300, bbox_inches='tight')  # 保存为高质量PNG
    print(f"区域 {region} 图表已保存: {region_file_path}")  # 打印保存信息
    
    plt.close()  # 关闭图表释放内存
    
    # 准备统计数据用于保存到CSV
    stats_data = []
    
    # 打印该区域的统计信息
    print(f"区域 {region} 统计信息:")
    for year in sorted(years):
        if year in total_cities.index:
            print(f"  {year}年: 总城市数 {total_cities[year]}")
            
            # 获取各类型的数量和百分比
            edge_count = grouped.loc[year, 'Edge-expansion Dominant'] if 'Edge-expansion Dominant' in grouped.columns and year in grouped.index else 0
            infilling_count = grouped.loc[year, 'Infilling Dominant'] if 'Infilling Dominant' in grouped.columns and year in grouped.index else 0
            outlying_count = grouped.loc[year, 'Outlying Dominant'] if 'Outlying Dominant' in grouped.columns and year in grouped.index else 0
            
            edge_pct = percentages.loc[year, 'Edge-expansion Dominant'] if 'Edge-expansion Dominant' in percentages.columns and year in percentages.index else 0
            infilling_pct = percentages.loc[year, 'Infilling Dominant'] if 'Infilling Dominant' in percentages.columns and year in percentages.index else 0
            outlying_pct = percentages.loc[year, 'Outlying Dominant'] if 'Outlying Dominant' in percentages.columns and year in percentages.index else 0
            
            for growth_type in types_order:
                if growth_type in percentages.columns and year in percentages.index:
                    print(f"    {labels.get(growth_type, growth_type)}: {percentages.loc[year, growth_type]:.1f}%")
            
            # 添加到统计数据列表
            stats_data.append({
                'Region': region_names.get(region, region),
                'Year': year,
                'Total_Cities': int(total_cities[year]),
                'Edge_expansion_Count': int(edge_count),
                'Infilling_Count': int(infilling_count),
                'Leap_frogging_Count': int(outlying_count),
                'Edge_expansion_Percent': round(edge_pct, 1),
                'Infilling_Percent': round(infilling_pct, 1),
                'Leap_frogging_Percent': round(outlying_pct, 1)
            })
    
    # 保存统计数据到CSV文件
    if stats_data:
        stats_df = pd.DataFrame(stats_data)
        stats_csv_filename = f'{region}_{region_names.get(region, region).replace(" ", "_").replace("(", "").replace(")", "")}_统计数据.csv'
        stats_csv_path = os.path.join(region_output_path, stats_csv_filename)
        stats_df.to_csv(stats_csv_path, index=False, encoding='utf-8-sig')
        print(f"区域 {region} 统计数据已保存到: {stats_csv_path}")

print("\n所有区域图表生成完成！")
print(f"图表保存位置: {region_output_path}")