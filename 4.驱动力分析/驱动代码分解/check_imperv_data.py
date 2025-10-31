import pandas as pd
from pathlib import Path

# 检查不透水面统计文件
file_path = Path(r'F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市不透水面统计结果\imperv_pixels_stats_1972_2021.csv')

print('文件存在:', file_path.exists())

if file_path.exists():
    try:
        df = pd.read_csv(file_path)
        print('列名数量:', len(df.columns))
        print('数据行数:', len(df))
        
        # 查找包含Imperv_Pixels的列名
        imperv_cols = [col for col in df.columns if 'Imperv_Pixels' in col]
        print('\n包含Imperv_Pixels的列名:')
        for col in imperv_cols[:20]:  # 显示前20个
            print(f'  - {col}')
        
        # 显示所有列名的前30个
        print('\n所有列名（前30个）:')
        for i, col in enumerate(df.columns[:30]):
            print(f'  {i+1:2d}. {col}')
            
        # 显示数据的前几行
        print('\n数据前5行:')
        print(df.head())
            
    except Exception as e:
        print(f'读取文件时出错: {e}')
else:
    print('文件不存在，请检查路径')