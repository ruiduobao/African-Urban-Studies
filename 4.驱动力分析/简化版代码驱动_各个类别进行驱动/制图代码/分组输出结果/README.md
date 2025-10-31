# 驱动要素分组统计结果说明

## 功能概述

本目录用于保存SHAP分析中驱动要素分组的统计结果。分组统计功能已集成到`shap_pic.py`脚本中。

## 驱动要素分组定义

```python
factor_groups = {
    'Topographic Factors': ['DEM_MEAN', 'SLOPE_MEAN', 'ASPECT_MEA', 'DEM_std'],
    'Locational Factors': ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
    'Climatic Factors': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
    'Political & Historical Factors': ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER', 'is_capital'],
    'Socio-Economic Core': ['landscan_sum', 'NTL']
}
```

## 使用方法

### 方法1：运行完整分析
```bash
python shap_pic.py
# 选择选项 [1] 生成所有图表
```
这将自动生成所有SHAP图表并计算分组统计结果。

### 方法2：仅计算分组统计
```bash
python shap_pic.py
# 选择选项 [7] 计算分组统计结果
```
这将仅计算和保存分组统计结果，不生成其他图表。

### 方法3：编程调用
```python
from shap_pic import SHAPVisualizer

# 创建可视化器
visualizer = SHAPVisualizer()

# 加载模型和数据
visualizer.load_model_and_data()
visualizer.load_shap_data()  # 或 visualizer.load_original_data()

# 计算分组统计
group_stats, group_details, group_ranking = visualizer.calculate_and_save_group_statistics()
```

## 输出文件说明

运行分组统计后，将在此目录生成以下文件：

### 1. 分组汇总统计 (`group_summary_statistics_YYYYMMDD_HHMMSS.csv`)
包含各分组的汇总统计信息：
- `total_importance`: 分组总重要性
- `mean_importance`: 分组平均重要性
- `max_importance`: 分组最大重要性
- `min_importance`: 分组最小重要性
- `feature_count`: 分组特征数量
- `std_importance`: 分组重要性标准差

### 2. 分组详细结果 (`group_details_[GroupName]_YYYYMMDD_HHMMSS.csv`)
每个分组的详细特征重要性信息，按重要性降序排列。

### 3. 分组重要性排名 (`group_importance_ranking_YYYYMMDD_HHMMSS.csv`)
各分组按总重要性排序的排名表。

### 4. 分组统计报告 (`group_statistics_report_YYYYMMDD_HHMMSS.txt`)
包含完整分析结果的文本报告。

### 5. 分组重要性图表 (`group_importance_chart_YYYYMMDD_HHMMSS.png`)
可视化展示各分组的总重要性和平均重要性。

## 注意事项

1. 确保已正确加载SHAP模型和数据
2. 如果某个分组中的特征在数据中不存在，会在日志中显示警告
3. 所有输出文件都使用UTF-8编码，支持中文显示
4. 文件名包含时间戳，避免覆盖之前的结果

## 技术支持

如有问题，请检查：
1. SHAP模型是否正确加载
2. 特征名称是否与分组定义匹配
3. 数据格式是否正确
4. 日志文件中的错误信息