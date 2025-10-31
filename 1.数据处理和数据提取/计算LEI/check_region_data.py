import pandas as pd
import os

# 设置文件路径
base_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\给各个城市汇总所在区域"
lei_file = os.path.join(base_dir, "LEI统计结果_含区域信息.csv")

print(f"正在检查文件: {lei_file}")
print(f"文件是否存在: {os.path.exists(lei_file)}")

if os.path.exists(lei_file):
    # 加载数据，确保不将NA解释为缺失值
    df = pd.read_csv(lei_file, keep_default_na=False)
    
    print(f"\n数据总条数: {len(df)}")
    print(f"所有区域: {df['Region'].unique()}")
    print(f"各区域数据条数:")
    region_counts = df['Region'].value_counts()
    for region, count in region_counts.items():
        print(f"  {region}: {count}条")
    
    # 检查北非数据
    na_data = df[df['Region'] == 'NA']
    print(f"\n北非(NA)数据条数: {len(na_data)}")
    
    if len(na_data) > 0:
        print("北非数据的国家代码:")
        na_countries = na_data['COUNTRY_ISO'].unique()
        for country in na_countries:
            count = len(na_data[na_data['COUNTRY_ISO'] == country])
            print(f"  {country}: {count}条")
    
    # 检查空值或其他异常值
    empty_region = df[df['Region'] == '']
    print(f"\n空字符串区域数据条数: {len(empty_region)}")
    
    nan_region = df[df['Region'] == 'nan']
    print(f"字符串'nan'区域数据条数: {len(nan_region)}")
    
else:
    print("文件不存在！")