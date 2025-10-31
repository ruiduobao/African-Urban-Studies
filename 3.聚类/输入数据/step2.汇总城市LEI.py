# 对计算得到的每个城市的斑块LEI进行汇总，方法为综合判断规则

import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def determine_city_growth_type(city_data):
    # 计算总面积
    total_area = city_data['patch_area_sqm'].sum()
    # 计算每个增长类型的面积
    infilling_area = city_data[city_data['growth_type'] == 'Infilling']['patch_area_sqm'].sum()
    edge_area = city_data[city_data['growth_type'] == 'Edge-expansion']['patch_area_sqm'].sum()
    outlying_area = city_data[city_data['growth_type'] == 'Outlying']['patch_area_sqm'].sum()
    # 计算占比
    infilling_pct = infilling_area / total_area if total_area > 0 else 0
    edge_pct = edge_area / total_area if total_area > 0 else 0
    outlying_pct = outlying_area / total_area if total_area > 0 else 0
    # 根据占比判断整体增长类型
    if infilling_pct > 0.5:
        return 'Infilling Dominant'
    elif edge_pct > 0.5:
        return 'Edge-expansion Dominant'
    elif outlying_pct > 0.5:
        return 'Outlying Dominant'
    else:
        # 如果没有超过0.5，取占比最大的类型
        max_pct = max(infilling_pct, edge_pct, outlying_pct)
        if max_pct == infilling_pct:
            return 'Infilling Dominant'
        elif max_pct == edge_pct:
            return 'Edge-expansion Dominant'
        else:
            return 'Outlying Dominant'
    return 'Mixed'

def main():
    input_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\LEI分析结果_两年一次\备份")
    output_file =  r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\城市汇总LEI_2年一次\city_growth_types_summary.csv"
    
    results = []
    
    for csv_file in tqdm(input_dir.glob("lei_analysis_*.csv")):  # 遍历输入目录下所有以'lei_analysis_'开头并以'.csv'结尾的文件。这些文件是LEI分析的原始斑块级数据文件。
        df = pd.read_csv(csv_file)  # 使用pandas读取当前CSV文件的内容到DataFrame对象df中。df包含了如city_id、period、growth_type等列的数据。
        period = df['period'].iloc[0] if not df.empty else csv_file.stem.split('_')[2]  # 提取时期信息：如果df不为空，从第一行获取'period'列的值；否则，从文件名中解析（文件名格式如lei_analysis_1978-1972.csv，split('_')[2]得到'1978-1972'）。这确保即使文件为空也能获取时期。
    
        for city_id, city_data in tqdm(df.groupby('city_id')):  # 使用groupby按'city_id'分组，遍历每个城市ID及其对应的子DataFrame（city_data）。city_data包含该城市所有斑块的数据。
            growth_type = determine_city_growth_type(city_data)  # 调用预定义函数determine_city_growth_type，传入该城市的斑块数据，计算并返回该城市的整体增长类型（基于面积占比等规则）。
            results.append({  # 将计算结果追加到results列表中，这是一个字典，包含city_id、period和growth_type。
                'city_id': city_id,
                'period': period,
                'growth_type': growth_type
            })
    
    results_df = pd.DataFrame(results)  # 循环结束后，将results列表转换为pandas DataFrame对象results_df，用于后续保存。
    results_df.to_csv(output_file, index=False)  # 将results_df保存到指定的output_file路径的CSV文件中，不包含索引列。这实现了所有城市-时期组合的增长类型汇总输出。
    print(f"汇总结果已保存到: {output_file}")

if __name__ == "__main__":
    main()