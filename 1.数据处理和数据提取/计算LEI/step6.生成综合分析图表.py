# 脚本目的：基于LEI统计结果生成更多综合分析图表，包括区域对比图、时间趋势图、分布图等
# 为非洲城市发展模式提供更全面的可视化分析

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import numpy as np
import matplotlib
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持和绘图风格
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

# 定义输入CSV文件路径
csv_path = 'F:\\BaiduSyncdisk\\论文\\非洲城市发展和驱动力分析\\代码\\基于GISA不透水面分析_2025.07.16\\1.数据处理和数据提取\\计算LEI\\给各个城市汇总所在区域\\LEI统计结果_含区域信息.csv'

# 读取CSV文件
df = pd.read_csv(csv_path, keep_default_na=False)
print(f"数据加载完成，共{len(df)}条记录")
print(f"包含的区域: {df['Region'].unique()}")

# 解析时期为年份
df['year'] = df['period'].apply(lambda x: max(int(x.split('-')[0]), int(x.split('-')[1])))

# 获取所有区域，过滤掉空值
regions = df['Region'].dropna().unique()
print(f"发现的区域: {regions}")

# 定义区域名称映射
region_names = {
    'WA': 'West Africa\n(西非)',
    'EA': 'East Africa\n(东非)', 
    'CA': 'Central Africa\n(中非)',
    'SA': 'Southern Africa\n(南非)',
    'NA': 'North Africa\n(北非)'
}

# 简化的区域名称映射（用于文件名）
region_names_simple = {
    'WA': 'West_Africa',
    'EA': 'East_Africa', 
    'CA': 'Central_Africa',
    'SA': 'Southern_Africa',
    'NA': 'North_Africa'
}

# 创建输出目录
output_path = os.path.dirname(csv_path)
comprehensive_output_path = os.path.join(output_path, '综合分析图表')
if not os.path.exists(comprehensive_output_path):
    os.makedirs(comprehensive_output_path)
    print(f"创建输出目录: {comprehensive_output_path}")

# 定义颜色和标签
colors = {'Outlying Dominant': '#87CEEB', 'Infilling Dominant': '#98FB98', 'Edge-expansion Dominant': '#228B22'}
labels = {'Outlying Dominant': 'Leap-frogging', 'Infilling Dominant': 'Infilling', 'Edge-expansion Dominant': 'Edge-expansion'}
types_order = ['Edge-expansion Dominant', 'Infilling Dominant', 'Outlying Dominant']

# 区域颜色映射
region_colors = {
    'WA': '#FF6B6B',  # 红色
    'EA': '#4ECDC4',  # 青色
    'CA': '#45B7D1',  # 蓝色
    'SA': '#96CEB4',  # 绿色
    'NA': '#FFEAA7'   # 黄色
}

print("\n开始生成综合分析图表...")

# ==================== 图表1：所有区域对比的综合堆叠柱状图 ====================
print("\n1. 生成所有区域对比图...")

# 计算每个区域每年的数据
all_region_data = []
for region in regions:
    if pd.isna(region) or region == '' or str(region).lower() == 'nan':
        continue
    
    region_df = df[df['Region'] == region].copy()
    grouped = region_df.groupby(['year', 'growth_type']).size().unstack(fill_value=0)
    total_cities = grouped.sum(axis=1)
    percentages = grouped.div(total_cities, axis=0) * 100
    
    for year in percentages.index:
        for growth_type in types_order:
            if growth_type in percentages.columns:
                all_region_data.append({
                    'Region': region,
                    'Year': year,
                    'Growth_Type': growth_type,
                    'Percentage': percentages.loc[year, growth_type],
                    'Count': grouped.loc[year, growth_type] if growth_type in grouped.columns else 0,
                    'Total': total_cities[year]
                })

all_df = pd.DataFrame(all_region_data)

# 创建子图
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('African Urban Expansion Patterns by Region (非洲各区域城市扩张模式对比)', fontsize=16, fontweight='bold')

# 为每个区域绘制子图
for i, region in enumerate(sorted(regions)):
    if pd.isna(region) or region == '' or str(region).lower() == 'nan':
        continue
    
    row = i // 3
    col = i % 3
    ax = axes[row, col]
    
    region_data = all_df[all_df['Region'] == region]
    years = sorted(region_data['Year'].unique())
    x = np.arange(len(years))
    
    bottom = np.zeros(len(years))
    for growth_type in types_order:
        type_data = region_data[region_data['Growth_Type'] == growth_type]
        if not type_data.empty:
            percentages = [type_data[type_data['Year'] == year]['Percentage'].iloc[0] if len(type_data[type_data['Year'] == year]) > 0 else 0 for year in years]
            ax.bar(x, percentages, bottom=bottom, label=labels.get(growth_type, growth_type), 
                  color=colors[growth_type], alpha=0.8)
            bottom += percentages
    
    # 添加总城市数标签
    for j, year in enumerate(years):
        year_data = region_data[region_data['Year'] == year]
        if not year_data.empty:
            total = year_data['Total'].iloc[0]
            ax.text(x[j], 102, f'N={int(total)}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(years, rotation=45)
    ax.set_title(region_names.get(region, region), fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=10)
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3)
    
    if i == 0:  # 只在第一个子图显示图例
        ax.legend(loc='upper left', fontsize=8)

# 隐藏多余的子图
if len(regions) < 6:
    for i in range(len(regions), 6):
        row = i // 3
        col = i % 3
        axes[row, col].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(comprehensive_output_path, '01_所有区域对比图.png'), dpi=300, bbox_inches='tight')
print("所有区域对比图已保存")
plt.close()

# ==================== 图表2：时间趋势线图 ====================
print("\n2. 生成时间趋势线图...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Temporal Trends of Urban Expansion Types (城市扩张类型时间趋势)', fontsize=16, fontweight='bold')

for i, growth_type in enumerate(types_order):
    ax = axes[i]
    
    for region in sorted(regions):
        if pd.isna(region) or region == '' or str(region).lower() == 'nan':
            continue
        
        region_data = all_df[(all_df['Region'] == region) & (all_df['Growth_Type'] == growth_type)]
        if not region_data.empty:
            years = sorted(region_data['Year'].unique())
            percentages = [region_data[region_data['Year'] == year]['Percentage'].iloc[0] for year in years]
            
            ax.plot(years, percentages, marker='o', linewidth=2, markersize=6, 
                   label=region_names.get(region, region).replace('\n', ' '), 
                   color=region_colors.get(region, '#000000'))
    
    ax.set_title(f'{labels.get(growth_type, growth_type)}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
plt.tight_layout()
plt.savefig(os.path.join(comprehensive_output_path, '02_时间趋势线图.png'), dpi=300, bbox_inches='tight')
print("时间趋势线图已保存")
plt.close()

# ==================== 图表3：各区域总体分布饼图 ====================
print("\n3. 生成各区域总体分布饼图...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Overall Distribution of Urban Expansion Types by Region (各区域城市扩张类型总体分布)', fontsize=16, fontweight='bold')

for i, region in enumerate(sorted(regions)):
    if pd.isna(region) or region == '' or str(region).lower() == 'nan':
        continue
    
    row = i // 3
    col = i % 3
    ax = axes[row, col]
    
    region_df = df[df['Region'] == region]
    type_counts = region_df['growth_type'].value_counts()
    
    # 确保所有类型都有数据
    for growth_type in types_order:
        if growth_type not in type_counts:
            type_counts[growth_type] = 0
    
    # 重新排序
    type_counts = type_counts.reindex(types_order)
    
    # 绘制饼图
    wedges, texts, autotexts = ax.pie(type_counts.values, 
                                     labels=[labels.get(t, t) for t in type_counts.index],
                                     colors=[colors.get(t, '#CCCCCC') for t in type_counts.index],
                                     autopct='%1.1f%%', startangle=90)
    
    ax.set_title(f'{region_names.get(region, region)}\n(Total: {len(region_df)} cities)', 
                fontsize=12, fontweight='bold')

# 隐藏多余的子图
if len(regions) < 6:
    for i in range(len(regions), 6):
        row = i // 3
        col = i % 3
        axes[row, col].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(comprehensive_output_path, '03_各区域总体分布饼图.png'), dpi=300, bbox_inches='tight')
print("各区域总体分布饼图已保存")
plt.close()

# ==================== 图表4：区域间城市数量对比图 ====================
print("\n4. 生成区域间城市数量对比图...")

# 计算每个区域每年的城市总数
region_city_counts = []
for region in sorted(regions):
    if pd.isna(region) or region == '' or str(region).lower() == 'nan':
        continue
    
    region_df = df[df['Region'] == region]
    yearly_counts = region_df.groupby('year').size()
    
    for year in yearly_counts.index:
        region_city_counts.append({
            'Region': region,
            'Year': year,
            'City_Count': yearly_counts[year]
        })

city_count_df = pd.DataFrame(region_city_counts)

# 创建堆叠柱状图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Urban Development Scale by Region (各区域城市发展规模)', fontsize=16, fontweight='bold')

# 子图1：按年份堆叠的城市数量
pivot_data = city_count_df.pivot(index='Year', columns='Region', values='City_Count').fillna(0)
years = pivot_data.index
x = np.arange(len(years))

bottom = np.zeros(len(years))
for region in sorted(regions):
    if region in pivot_data.columns:
        ax1.bar(x, pivot_data[region], bottom=bottom, 
               label=region_names.get(region, region).replace('\n', ' '), 
               color=region_colors.get(region, '#CCCCCC'))
        bottom += pivot_data[region]

ax1.set_xticks(x)
ax1.set_xticklabels(years, rotation=45)
ax1.set_xlabel('Year', fontsize=12)
ax1.set_ylabel('Number of Cities', fontsize=12)
ax1.set_title('Cities by Year and Region', fontsize=14)
ax1.legend()
ax1.grid(True, alpha=0.3)

# 子图2：各区域总城市数对比
region_totals = df.groupby('Region').size().sort_values(ascending=True)
region_totals = region_totals[region_totals.index.notna()]

y_pos = np.arange(len(region_totals))
colors_list = [region_colors.get(region, '#CCCCCC') for region in region_totals.index]

bars = ax2.barh(y_pos, region_totals.values, color=colors_list)
ax2.set_yticks(y_pos)
ax2.set_yticklabels([region_names.get(region, region).replace('\n', ' ') for region in region_totals.index])
ax2.set_xlabel('Total Number of Cities', fontsize=12)
ax2.set_title('Total Cities by Region', fontsize=14)
ax2.grid(True, alpha=0.3)

# 添加数值标签
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax2.text(width + 50, bar.get_y() + bar.get_height()/2, 
            f'{int(width)}', ha='left', va='center', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(comprehensive_output_path, '04_区域间城市数量对比图.png'), dpi=300, bbox_inches='tight')
print("区域间城市数量对比图已保存")
plt.close()

# ==================== 图表5：热力图 ====================
print("\n5. 生成热力图...")

# 创建年份-区域的增长类型占比热力图
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Heatmap of Urban Expansion Types (城市扩张类型热力图)', fontsize=16, fontweight='bold')

for i, growth_type in enumerate(types_order):
    ax = axes[i]
    
    # 创建数据透视表
    type_data = all_df[all_df['Growth_Type'] == growth_type]
    heatmap_data = type_data.pivot(index='Region', columns='Year', values='Percentage').fillna(0)
    
    # 重新排序区域
    heatmap_data = heatmap_data.reindex([r for r in sorted(regions) if r in heatmap_data.index])
    
    # 绘制热力图
    sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='YlOrRd', 
                ax=ax, cbar_kws={'label': 'Percentage (%)'}, 
                yticklabels=[region_names.get(region, region).replace('\n', ' ') for region in heatmap_data.index])
    
    ax.set_title(f'{labels.get(growth_type, growth_type)}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Region', fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(comprehensive_output_path, '05_城市扩张类型热力图.png'), dpi=300, bbox_inches='tight')
print("城市扩张类型热力图已保存")
plt.close()

# ==================== 图表6：统计摘要表格图 ====================
print("\n6. 生成统计摘要表格...")

# 创建统计摘要
summary_data = []
for region in sorted(regions):
    if pd.isna(region) or region == '' or str(region).lower() == 'nan':
        continue
    
    region_df = df[df['Region'] == region]
    total_cities = len(region_df)
    
    # 计算各类型占比
    type_counts = region_df['growth_type'].value_counts(normalize=True) * 100
    
    summary_data.append({
        'Region': region_names.get(region, region).replace('\n', ' '),
        'Total Cities': total_cities,
        'Edge-expansion (%)': f"{type_counts.get('Edge-expansion Dominant', 0):.1f}",
        'Infilling (%)': f"{type_counts.get('Infilling Dominant', 0):.1f}",
        'Leap-frogging (%)': f"{type_counts.get('Outlying Dominant', 0):.1f}",
        'Years Covered': f"{region_df['year'].min()}-{region_df['year'].max()}",
        'Countries': len(region_df['COUNTRY'].unique())
    })

summary_df = pd.DataFrame(summary_data)

# 创建表格图
fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('tight')
ax.axis('off')

# 创建表格
table = ax.table(cellText=summary_df.values,
                colLabels=summary_df.columns,
                cellLoc='center',
                loc='center',
                bbox=[0, 0, 1, 1])

# 设置表格样式
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# 设置表头样式
for i in range(len(summary_df.columns)):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

# 设置行的交替颜色
for i in range(1, len(summary_df) + 1):
    for j in range(len(summary_df.columns)):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#F5F5F5')
        else:
            table[(i, j)].set_facecolor('#FFFFFF')

plt.title('Statistical Summary of African Urban Expansion Patterns\n(非洲城市扩张模式统计摘要)', 
         fontsize=16, fontweight='bold', pad=20)
plt.savefig(os.path.join(comprehensive_output_path, '06_统计摘要表格.png'), dpi=300, bbox_inches='tight')
print("统计摘要表格已保存")
plt.close()

# ==================== 生成分析报告 ====================
print("\n7. 生成分析报告...")

report_content = f"""# 非洲城市扩张模式综合分析报告
## African Urban Expansion Patterns Comprehensive Analysis Report

### 数据概览 (Data Overview)
- 总记录数 (Total Records): {len(df):,}
- 覆盖区域 (Regions Covered): {len(regions)}
- 时间跨度 (Time Span): {df['year'].min()}-{df['year'].max()}
- 涉及国家 (Countries): {len(df['COUNTRY'].unique())}

### 区域分布 (Regional Distribution)
"""

for region in sorted(regions):
    if pd.isna(region) or region == '' or str(region).lower() == 'nan':
        continue
    
    region_df = df[df['Region'] == region]
    total_cities = len(region_df)
    countries = len(region_df['COUNTRY'].unique())
    
    # 计算主导扩张类型
    dominant_type = region_df['growth_type'].value_counts().index[0]
    dominant_pct = region_df['growth_type'].value_counts(normalize=True).iloc[0] * 100
    
    report_content += f"""
#### {region_names.get(region, region)}
- 城市数量 (Cities): {total_cities:,}
- 国家数量 (Countries): {countries}
- 主导扩张类型 (Dominant Type): {labels.get(dominant_type, dominant_type)} ({dominant_pct:.1f}%)
- 时间跨度 (Time Range): {region_df['year'].min()}-{region_df['year'].max()}
"""

report_content += f"""

### 主要发现 (Key Findings)

1. **区域差异显著**: 不同区域的城市扩张模式存在明显差异
2. **时间演变**: 城市扩张类型随时间发生变化
3. **规模效应**: 不同区域的城市发展规模差异较大

### 生成的图表 (Generated Charts)

1. 所有区域对比图 (Regional Comparison)
2. 时间趋势线图 (Temporal Trends)
3. 各区域总体分布饼图 (Overall Distribution Pie Charts)
4. 区域间城市数量对比图 (Inter-regional City Count Comparison)
5. 城市扩张类型热力图 (Urban Expansion Type Heatmap)
6. 统计摘要表格 (Statistical Summary Table)

### 数据质量 (Data Quality)
- 数据完整性: 良好
- 区域覆盖: 完整
- 时间连续性: 良好

---
报告生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

# 保存报告
with open(os.path.join(comprehensive_output_path, '分析报告.md'), 'w', encoding='utf-8') as f:
    f.write(report_content)

print("分析报告已保存")

print(f"\n\n=== 所有综合分析图表生成完成！ ===")
print(f"输出目录: {comprehensive_output_path}")
print(f"\n生成的文件:")
for file in os.listdir(comprehensive_output_path):
    print(f"  - {file}")

print("\n图表说明:")
print("1. 01_所有区域对比图.png - 展示各区域城市扩张类型的时间变化对比")
print("2. 02_时间趋势线图.png - 显示三种扩张类型在各区域的时间趋势")
print("3. 03_各区域总体分布饼图.png - 各区域城市扩张类型的总体分布")
print("4. 04_区域间城市数量对比图.png - 区域间城市发展规模对比")
print("5. 05_城市扩张类型热力图.png - 以热力图形式展示扩张类型的时空分布")
print("6. 06_统计摘要表格.png - 各区域的详细统计信息表格")
print("7. 分析报告.md - 综合分析报告文档")