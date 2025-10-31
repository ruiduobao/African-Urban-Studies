# 论文制图代码说明

本文件夹包含了生成论文"1972-2024年非洲城市扩张类型和驱动力分析"所需的所有可视化代码。

## 文件结构

```
制图等代码/
├── 1.时空分析图表生成.py          # 时空分析可视化
├── 2.聚类分析可视化.py            # 聚类分析可视化
├── 3.驱动力分析可视化.py          # 驱动力分析可视化
├── 4.论文主要图表生成.py          # 论文主图表统一生成
└── README.md                     # 本说明文件
```

## 代码功能说明

### 1. 时空分析图表生成.py

**主要功能：**
- 非洲城市扩张总览图
- 时间序列变化趋势图
- 空间格局分析图
- 重心转移轨迹图
- 区域对比分析图

**主要类：**
- `UrbanSpatioTemporalVisualizer`: 时空分析可视化器

**关键方法：**
- `plot_africa_overview()`: 生成非洲总览图
- `plot_temporal_analysis()`: 生成时间趋势分析
- `plot_spatial_analysis()`: 生成空间格局分析
- `plot_centroid_migration()`: 生成重心转移图

### 2. 聚类分析可视化.py

**主要功能：**
- 城市发展类型聚类结果图
- 聚类特征对比图
- LEI（景观扩张指数）分析图
- 典型城市案例分析图
- 交互式聚类可视化

**主要类：**
- `UrbanClusteringVisualizer`: 聚类分析可视化器

**关键方法：**
- `plot_cluster_overview()`: 生成聚类总览图
- `plot_cluster_characteristics()`: 生成特征对比图
- `plot_lei_analysis()`: 生成LEI分析图
- `plot_case_studies()`: 生成案例分析图

### 3. 驱动力分析可视化.py

**主要功能：**
- 驱动因子重要性排序图
- 时变驱动力分析图
- 空间异质性分析图
- 驱动机制网络图
- 因子相关性分析图

**主要类：**
- `UrbanDrivingForceVisualizer`: 驱动力分析可视化器

**关键方法：**
- `plot_driving_factors_importance()`: 生成因子重要性图
- `plot_spatial_heterogeneity()`: 生成空间异质性图
- `plot_temporal_dynamics()`: 生成时变动态图
- `plot_driving_mechanism_network()`: 生成机制网络图

### 4. 论文主要图表生成.py

**主要功能：**
- 统一生成论文所有主要图表
- 自动化图表生成流程
- 生成图表说明文档
- 创建图表汇总表

**主要类：**
- `PaperFigureGenerator`: 论文图表生成器

**生成的图表：**
- Figure 1: 非洲城市扩张总览图
- Figure 2: 时间变化趋势图
- Figure 3: 空间格局分析图
- Figure 4: 重心转移轨迹图
- Figure 5: 聚类分析结果图
- Figure 6: 聚类特征对比图
- Figure 7: LEI分析图
- Figure 8: 驱动力分析图
- Figure 9: 空间异质性分析图
- Figure 10: 时变驱动力动态图
- Figure S1: 案例研究图（补充）
- Figure S2: 驱动机制网络图（补充）

## 使用方法

### 环境要求

```python
# 必需的Python包
pandas >= 1.3.0
numpy >= 1.21.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
scikit-learn >= 1.0.0
plotly >= 5.0.0
networkx >= 2.6.0
scipy >= 1.7.0
```

### 安装依赖

```bash
pip install pandas numpy matplotlib seaborn scikit-learn plotly networkx scipy
```

### 快速开始

#### 方法1：生成所有图表（推荐）

```python
from 论文主要图表生成 import PaperFigureGenerator

# 创建图表生成器
generator = PaperFigureGenerator(
    output_dir="./paper_figures",  # 输出目录
    data_dir="../"                 # 数据目录
)

# 生成所有图表
generator.generate_all_figures()
```

#### 方法2：单独生成特定类型图表

```python
# 时空分析图表
from 时空分析图表生成 import UrbanSpatioTemporalVisualizer

viz = UrbanSpatioTemporalVisualizer()
viz.plot_africa_overview("data.csv", "output.png")

# 聚类分析图表
from 聚类分析可视化 import UrbanClusteringVisualizer

viz = UrbanClusteringVisualizer()
viz.plot_cluster_overview("cluster_data.csv", "cluster_output.png")

# 驱动力分析图表
from 驱动力分析可视化 import UrbanDrivingForceVisualizer

viz = UrbanDrivingForceVisualizer()
viz.plot_driving_factors_importance("panel_data.csv", "driving_output.png")
```

## 数据文件要求

### 时空分析所需数据

1. **不透水面统计数据** (`impervious_area_statistics.csv`)
   - 列：Year, Total_Area, Annual_Growth, Region
   
2. **重心数据** (`centroid_results.csv`)
   - 列：Year, Centroid_X, Centroid_Y, Distance_Moved
   
3. **扩张强度数据** (`expansion_intensity_results.csv`)
   - 列：City_Name, Year, Expansion_Rate, Cumulative_Area

### 聚类分析所需数据

1. **聚类结果数据** (`clustering_results.csv`)
   - 列：City_Name, Cluster_Type, Total_Expansion, Peak_Year, Gini_Coefficient, Division_Index
   
2. **LEI数据** (`lei_results.csv`)
   - 列：City_Name, Year, LEI_Infilling, LEI_Edge, LEI_Outlying

### 驱动力分析所需数据

1. **面板数据** (`panel_data_results.csv`)
   - 列：City_Name, Year, Urban_Expansion_Rate, Population_Growth, GDP_Per_Capita, Distance_to_Coast, Elevation, Road_Density, Political_Stability
   
2. **空间分析数据** (`spatial_analysis_results.csv`)
   - 列：City_Name, Region, City_Size, Population_Growth, GDP_Per_Capita, Urban_Expansion_Rate

## 图表样式设置

所有图表采用统一的学术期刊标准样式：

- **字体**: Arial
- **分辨率**: 300 DPI
- **颜色方案**: 色盲友好的调色板
- **图表尺寸**: 适合期刊版面的标准尺寸
- **文件格式**: PNG（高质量）

## 自定义设置

### 修改颜色方案

```python
# 在各个可视化类中修改颜色字典
cluster_colors = {
    'Steady Growth': '#2ECC71',      # 绿色
    'Rapid Expansion': '#3498DB',    # 蓝色
    'Explosive Growth': '#E74C3C'    # 红色
}
```

### 调整图表尺寸

```python
# 在绘图函数中修改figsize参数
fig, axes = plt.subplots(2, 2, figsize=(16, 12))  # 宽度16英寸，高度12英寸
```

### 更改输出格式

```python
# 保存为不同格式
plt.savefig(save_path, dpi=300, bbox_inches='tight', format='pdf')  # PDF格式
plt.savefig(save_path, dpi=300, bbox_inches='tight', format='svg')  # SVG格式
```

## 故障排除

### 常见问题

1. **数据文件未找到**
   - 检查数据文件路径是否正确
   - 确保数据文件存在且格式正确

2. **内存不足**
   - 减少同时处理的数据量
   - 关闭不必要的程序释放内存

3. **图表显示异常**
   - 检查数据是否包含缺失值
   - 确认数据类型是否正确

4. **中文字体显示问题**
   - 安装中文字体包
   - 修改matplotlib字体设置

### 调试模式

```python
# 启用详细输出
import logging
logging.basicConfig(level=logging.DEBUG)

# 显示警告信息
import warnings
warnings.filterwarnings('default')
```

## 输出文件说明

生成的文件包括：

1. **图片文件**: PNG格式的高质量图表
2. **说明文档**: `Figure_Captions.txt` - 包含所有图表的标题和说明
3. **汇总表**: `Figure_Summary.csv` - 图表信息汇总表
4. **交互式图表**: HTML格式的交互式可视化（部分图表）

## 版本信息

- **版本**: 1.0
- **创建日期**: 2025年
- **适用论文**: "1972-2024年非洲城市扩张类型和驱动力分析"
- **数据源**: GISA不透水面数据

## 联系方式

如有问题或建议，请联系研究团队。

---

**注意**: 使用前请确保所有数据文件路径正确，并根据实际数据结构调整代码中的列名和参数设置。