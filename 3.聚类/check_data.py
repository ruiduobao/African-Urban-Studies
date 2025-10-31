#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd

# 读取预处理合并数据
df = pd.read_csv(r'F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv')

print('数据维度:', df.shape)
print('\n前10列名:')
print(df.columns[:10].tolist())

# 查找包含年度扩张的列
expansion_cols = [col for col in df.columns if 'is_' in col and col.replace('is_', '').isdigit()]
print('\n包含年度扩张的列:')
print(expansion_cols)

# 查找包含年度数据的列
year_cols = [col for col in df.columns if any(str(year) in col for year in range(2000, 2021))]
print('\n包含年度数据的列:')
print(year_cols)

# 查找可能的扩张相关列
expansion_related = [col for col in df.columns if any(keyword in col.lower() for keyword in ['expansion', 'growth', 'area', 'impervious'])]
print('\n可能的扩张相关列:')
print(expansion_related)

# 保存完整列名到文件
with open('data_columns.txt', 'w', encoding='utf-8') as f:
    f.write('所有列名:\n')
    for i, col in enumerate(df.columns):
        f.write(f'{i+1:3d}. {col}\n')

print('\n完整列名已保存到 data_columns.txt')