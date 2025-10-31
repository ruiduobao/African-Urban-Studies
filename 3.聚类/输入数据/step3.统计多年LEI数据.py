# 脚本目的：基于city_growth_types_summary.csv文件，统计每个时期不同城市增长类型的占比，并绘制类似于提供的图片的趋势图。
# 时间段如'1978-1972'将被解析为中点年份用于X轴。
# 忽略缺失时间段。

import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os
import numpy as np

# 定义输入CSV文件路径
csv_path = 'f:\\BaiduSyncdisk\\论文\\非洲城市发展和驱动力分析\\代码\\基于GISA不透水面分析_2025.07.16\\1.数据处理和数据提取\\计算LEI\\城市汇总LEI_2年一次\\city_growth_types_summary.csv'  # 输入CSV路径

# 读取CSV文件
df = pd.read_csv(csv_path)  # 使用pandas读取CSV数据

# 解析时期为年份：假设'1978-1972'，取最大年份
df['year'] = df['period'].apply(lambda x: max(int(x.split('-')[0]), int(x.split('-')[1])))  # 计算时期的最大年份

# 按年份和增长类型分组统计城市数量
grouped = df.groupby(['year', 'growth_type']).size().unstack(fill_value=0)  # 分组并计算每个年份各类型的城市数

# 计算每个年份的总城市数
total_cities = grouped.sum(axis=1)  # 每年的总城市数

# 计算占比
percentages = grouped.div(total_cities, axis=0) * 100  # 计算百分比

# 准备绘图
plt.figure(figsize=(12, 8))  # 设置图大小

# 定义颜色和标签，匹配图片：假设Outlying为Leap-frogging (light blue), Infilling (light green), Edge-expansion (dark green)
colors = {'Outlying Dominant': '#add8e6', 'Infilling Dominant': '#90ee90', 'Edge-expansion Dominant': '#006400'}  # 浅蓝、浅绿、深绿
labels = {'Outlying Dominant': 'Leap-frogging', 'Infilling Dominant': 'Infilling', 'Edge-expansion Dominant': 'Edge-expansion'}

# 排序类型以匹配堆叠顺序：底部Edge-expansion, 中间Infilling, 顶部Outlying
types_order = ['Edge-expansion Dominant', 'Infilling Dominant', 'Outlying Dominant']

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

# 添加两条回归线：假设一条线性 for Edge-expansion, 一条二次 for Outlying
# 对于Edge-expansion (linear)
# if 'Edge-expansion Dominant' in percentages.columns:
#     slope, intercept, r_value, p_value, _ = stats.linregress(years, percentages['Edge-expansion Dominant'])
#     plt.plot(x, slope * years + intercept, color='green', linestyle='--', label='Linear Regression')
#     plt.text(x[0] + 0.5, 20, f'y={slope:.4f}x + {intercept:.4f}\nAdjusted R²={r_value**2:.3f}, P<0.05', bbox=dict(facecolor='white', alpha=0.5))

# 对于Outlying (quadratic)
# if 'Outlying Dominant' in percentages.columns:
#     coeffs = np.polyfit(years, percentages['Outlying Dominant'], 2)
#     p = np.poly1d(coeffs)
#     plt.plot(x, p(years), color='brown', linestyle='--', label='Quadratic Regression')  # 调整颜色为棕色以匹配参考
#     # 计算Adjusted R² (简化)
#     y = percentages['Outlying Dominant']
#     y_pred = p(years)
#     ss_res = np.sum((y - y_pred)**2)
#     ss_tot = np.sum((y - np.mean(y))**2)
#     r2 = 1 - (ss_res / ss_tot)
#     adj_r2 = 1 - (1 - r2) * (len(y) - 1) / (len(y) - 3)  # for quadratic
#     plt.text(x[1], 70, f'y={coeffs[0]:.4f}x² + {coeffs[1]:.4f}x + {coeffs[2]:.4f}\nAdjusted R²={adj_r2:.3f}, P<0.05', bbox=dict(facecolor='white', alpha=0.5))

plt.xticks(x, years.astype(int))  # 设置X轴标签为整数年份
plt.xlabel('Year')  # X轴标签
plt.ylabel('Percentage (%)')  # Y轴标签
plt.title('Urban Expansion Types in Africa')  # 标题调整回Africa或根据需要
plt.legend(loc='upper left')  # 图例位置
# 移除网格
# plt.grid(True)  # 已注释掉

# 保存图片
output_path = os.path.dirname(csv_path)  # 输出目录
plt.savefig(os.path.join(output_path, 'urban_expansion_trends.png'))  # 保存为PNG
plt.show()  # 显示图