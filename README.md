# African Urban Studies - 非洲城市发展研究

## 项目简介 / Project Overview

基于GISA不透水面数据的非洲城市发展和驱动力分析研究项目。本项目通过遥感数据分析非洲城市的时空发展模式，并探索其驱动因素。

This project analyzes African urban development patterns and driving forces using GISA impervious surface data through remote sensing techniques.

## 项目结构 / Project Structure

```
├── 1.数据处理和数据提取/          # 数据预处理和特征提取
│   ├── 裁剪转矢量差值/           # 数据裁剪和格式转换
│   ├── 计算LEI/                 # 景观扩张指数计算
│   ├── 计算不透水面转移重心/      # 重心迁移分析
│   └── 计算基础属性/            # 基础景观指数计算
├── 2.制图/                     # 地图制作和可视化
├── 3.聚类/                     # 城市发展模式聚类分析
├── 4.驱动力分析/               # 驱动因素分析
├── 5.article/                  # 论文相关文件
├── 6.制图/                     # 图表制作
└── 杂项/                       # 辅助工具和测试代码
```

## 主要功能 / Main Features

### 1. 数据处理 / Data Processing
- 不透水面数据预处理
- 矢量数据裁剪和转换
- 景观指数计算 (LEI, Landscape Expansion Index)
- 城市重心迁移分析

### 2. 聚类分析 / Clustering Analysis
- 基于多维指标的城市发展模式聚类
- K-means, 层次聚类等多种算法对比
- 聚类结果可视化和评估

### 3. 驱动力分析 / Driving Force Analysis
- 机器学习模型构建
- SHAP值分析
- 空间异质性分析
- 多尺度驱动因素识别

### 4. 可视化制图 / Visualization
- 时空发展趋势图
- 聚类结果地图
- 驱动力分析图表
- 学术论文图表生成

## 技术栈 / Technology Stack

- **Python**: 主要编程语言
- **GeoPandas**: 空间数据处理
- **Scikit-learn**: 机器学习和聚类
- **SHAP**: 模型解释性分析
- **Matplotlib/Seaborn**: 数据可视化
- **Pandas**: 数据处理和分析

## 数据说明 / Data Description

- **GISA不透水面数据**: 1985-2020年非洲城市不透水面时间序列数据
- **城市边界数据**: 非洲主要城市行政边界
- **驱动因子数据**: 人口、经济、气候等多维驱动因子

## 使用说明 / Usage Instructions

1. **数据预处理**: 运行 `1.数据处理和数据提取/` 中的脚本
2. **聚类分析**: 执行 `3.聚类/` 中的分析代码
3. **驱动力分析**: 运行 `4.驱动力分析/` 中的模型代码
4. **结果可视化**: 使用 `6.制图/` 中的制图脚本

## 注意事项 / Notes

- 部分大文件（>50MB）已通过.gitignore过滤
- 完整数据集请联系项目维护者
- 代码支持多进程处理以提高效率

## 作者 / Author

锐多宝 (ruiduobao) - GIS和遥感科学研究

## 许可证 / License

本项目仅供学术研究使用 / For academic research use only

---

*最后更新: 2025年1月*