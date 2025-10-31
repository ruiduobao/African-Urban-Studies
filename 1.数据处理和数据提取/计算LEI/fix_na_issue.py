import pandas as pd
import os

# 定义文件路径
data_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\给各个城市汇总所在区域"
country_region_file = os.path.join(data_dir, '国家和区域对照表.csv')

print("修复NA读取问题...")

# 使用keep_default_na=False来防止'NA'被解释为缺失值
df = pd.read_csv(country_region_file, keep_default_na=False)

print("修复后的北非国家信息:")
north_africa = ['MAR', 'TUN', 'LBY', 'DZA', 'EGY', 'SDN']

for country in north_africa:
    row = df[df['GID_0'] == country]
    if not row.empty:
        print(f'{country}: Region = "{row.iloc[0]["Region"]}"')
    else:
        print(f'{country}: 未找到')

print(f"\nRegion列唯一值: {df['Region'].unique()}")
print(f"Region列中'NA'的数量: {(df['Region'] == 'NA').sum()}")
print(f"Region列中空字符串的数量: {(df['Region'] == '').sum()}")

# 将空字符串替换为'NA'
df['Region'] = df['Region'].replace('', 'NA')

# 保存修复后的文件
output_file = os.path.join(data_dir, '国家和区域对照表_修复版.csv')
df.to_csv(output_file, index=False)
print(f"\n修复后的文件已保存到: {output_file}")

print("\n修复后再次检查北非国家:")
for country in north_africa:
    row = df[df['GID_0'] == country]
    if not row.empty:
        print(f'{country}: Region = "{row.iloc[0]["Region"]}"')
    else:
        print(f'{country}: 未找到')