import pandas as pd
import os

# 定义文件路径
data_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\给各个城市汇总所在区域"
lei_file = os.path.join(data_dir, 'LEI统计结果.csv')
city_country_file = os.path.join(data_dir, '城市国家对照表.csv')
country_region_file = os.path.join(data_dir, '国家和区域对照表.csv')

# 加载数据
print("加载数据...")
lei_df = pd.read_csv(lei_file)
city_country_df = pd.read_csv(city_country_file)
country_region_df = pd.read_csv(country_region_file)

print(f"LEI统计结果: {len(lei_df)} 行")
print(f"城市国家对照表: {len(city_country_df)} 行")
print(f"国家区域对照表: {len(country_region_df)} 行")

# 第一步合并
print("\n第一步合并...")
merged_step1 = pd.merge(
    lei_df,
    city_country_df[['old_fid', 'COUNTRY_ISO', 'COUNTRY']],
    left_on='city_id',
    right_on='old_fid',
    how='left'
)

print(f"第一步合并后: {len(merged_step1)} 行")
print(f"成功匹配国家信息: {merged_step1['COUNTRY_ISO'].notna().sum()} 条")

# 检查北非国家在第一步合并后的情况
north_africa_countries = ['MAR', 'TUN', 'LBY', 'DZA', 'EGY', 'SDN']
print("\n北非国家在第一步合并后的情况:")
for country in north_africa_countries:
    count = merged_step1[merged_step1['COUNTRY_ISO'] == country].shape[0]
    print(f"  {country}: {count} 条记录")

# 检查国家区域对照表中的北非国家
print("\n国家区域对照表中的北非国家:")
for country in north_africa_countries:
    region_info = country_region_df[country_region_df['GID_0'] == country]
    if not region_info.empty:
        print(f"  {country}: {region_info['Region'].iloc[0]}")
    else:
        print(f"  {country}: 未找到")

# 检查字符串是否有隐藏字符
print("\n检查字符串格式:")
mar_in_city = merged_step1[merged_step1['COUNTRY_ISO'] == 'MAR']['COUNTRY_ISO'].iloc[0] if len(merged_step1[merged_step1['COUNTRY_ISO'] == 'MAR']) > 0 else None
mar_in_region = country_region_df[country_region_df['GID_0'] == 'MAR']['GID_0'].iloc[0] if len(country_region_df[country_region_df['GID_0'] == 'MAR']) > 0 else None

if mar_in_city and mar_in_region:
    print(f"城市表中MAR: '{mar_in_city}' (长度: {len(mar_in_city)})")
    print(f"区域表中MAR: '{mar_in_region}' (长度: {len(mar_in_region)})")
    print(f"是否相等: {mar_in_city == mar_in_region}")
    print(f"城市表MAR的ASCII: {[ord(c) for c in mar_in_city]}")
    print(f"区域表MAR的ASCII: {[ord(c) for c in mar_in_region]}")

# 第二步合并
print("\n第二步合并...")
final_merged = pd.merge(
    merged_step1,
    country_region_df[['GID_0', 'Region']],
    left_on='COUNTRY_ISO',
    right_on='GID_0',
    how='left'
)

print(f"第二步合并后: {len(final_merged)} 行")
print(f"成功匹配区域信息: {final_merged['Region'].notna().sum()} 条")

# 检查北非国家在最终合并后的情况
print("\n北非国家在最终合并后的情况:")
for country in north_africa_countries:
    total_count = final_merged[final_merged['COUNTRY_ISO'] == country].shape[0]
    with_region = final_merged[(final_merged['COUNTRY_ISO'] == country) & (final_merged['Region'].notna())].shape[0]
    print(f"  {country}: 总计 {total_count} 条，有区域信息 {with_region} 条")

print("\n调试完成！")