import pandas as pd
from pathlib import Path

# 检查配置文件中指定的数据文件
file_path = Path(r'F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\要素提取值_2025.05.21\总共提取到的要素值\cities_with_dem_ntl_coords_ocean_distance_cal_landscan_OceanDistance_ERA5_coordinates_RiverDistance_Countries_addname.csv')

print('文件存在:', file_path.exists())

if file_path.exists():
    try:
        df = pd.read_csv(file_path)
        print('列名数量:', len(df.columns))
        print('数据行数:', len(df))
        
        # 查找包含imperv或pixel的列名
        imperv_cols = [col for col in df.columns if 'imperv' in col.lower() or 'pixel' in col.lower()]
        print('\n包含imperv或pixel的列名:')
        for col in imperv_cols[:20]:  # 显示前20个
            print(f'  - {col}')
        
        # 查找年份相关的列名
        year_cols = [col for col in df.columns if any(str(year) in col for year in range(1985, 2025))]
        print('\n包含年份的列名（前20个）:')
        for col in year_cols[:20]:
            print(f'  - {col}')
            
        # 显示所有列名的前50个
        print('\n所有列名（前50个）:')
        for i, col in enumerate(df.columns[:50]):
            print(f'  {i+1:2d}. {col}')
            
    except Exception as e:
        print(f'读取文件时出错: {e}')
else:
    print('文件不存在，请检查路径')