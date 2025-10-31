import pandas as pd

# 加载国家区域对照表
df = pd.read_csv(r'f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\给各个城市汇总所在区域\国家和区域对照表.csv')

print('北非国家的完整信息:')
north_africa = ['MAR', 'TUN', 'LBY', 'DZA', 'EGY', 'SDN']

for country in north_africa:
    row = df[df['GID_0'] == country]
    if not row.empty:
        print(f'{country}: {row.iloc[0].to_dict()}')
    else:
        print(f'{country}: 未找到')

print('\n检查Region列的数据类型和唯一值:')
print(f'Region列数据类型: {df["Region"].dtype}')
print(f'Region列唯一值: {df["Region"].unique()}')
print(f'Region列空值数量: {df["Region"].isna().sum()}')

print('\n显示前10行数据:')
print(df.head(10))