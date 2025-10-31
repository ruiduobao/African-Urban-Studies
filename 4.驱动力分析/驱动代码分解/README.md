# 非洲城市发展驱动力分析系统

## 项目概述

本项目是对原始`Step1.驱动力最终代码.py`的工程化重构，将单一的大型脚本拆分为多个模块化的组件，提高代码的可维护性、可复用性和可扩展性。

## 项目结构

```
驱动代码分解/
├── config.py              # 配置文件模块
├── utils.py                # 工具函数模块
├── data_processor.py       # 数据处理模块
├── panel_data_builder.py   # 面板数据构建模块
├── model_analyzer.py       # 模型分析模块
├── visualization.py        # 可视化模块
├── main.py                 # 主程序入口
└── README.md              # 项目说明文档
```

## 模块说明

### 1. config.py - 配置文件模块
- 包含所有分析所需的配置参数和路径设置
- 目标变量配置
- 特征分类配置
- 模型参数配置
- 可视化配置
- 日志配置

### 2. utils.py - 工具函数模块
- 日志设置
- 数据处理工具函数
- 统计分析函数
- 异常值检测
- 缺失值处理
- 特征标准化
- 文件操作函数

### 3. data_processor.py - 数据处理模块
- `DataProcessor`类：负责数据加载、清洗、预处理和特征工程
- 数据质量验证
- 特征创建（比率、滞后、交互、统计特征）
- 数据清洗（去重、缺失值、异常值处理）

### 4. panel_data_builder.py - 面板数据构建模块
- `PanelDataBuilder`类：构建面板数据结构和执行面板回归分析
- 支持多种面板回归模型（混合OLS、固定效应、随机效应）
- 诊断检验功能
- 回归结果格式化输出

### 5. model_analyzer.py - 模型分析模块
- `ModelAnalyzer`类：XGBoost模型训练、SHAP分析和特征重要性评估
- 多种特征重要性计算方法
- SHAP值计算和城市级别保存
- 模型性能评估和交叉验证

### 6. visualization.py - 可视化模块
- `Visualizer`类：创建各种图表和可视化分析结果
- 特征重要性图表
- SHAP分析图表
- 模型性能对比图
- 相关性分析图

### 7. main.py - 主程序入口
- `DriverAnalysisSystem`类：整合所有模块的主控制器
- 完整的分析流程管理
- 结果汇总和报告生成

## 使用方法

### 1. 环境准备

确保安装了以下Python包：
```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn
pip install linearmodels statsmodels scipy
```

### 2. 配置设置

在使用前，请根据实际情况修改`config.py`中的路径设置：

```python
# 修改基础路径
self.base_dir = Path(r"你的项目路径")

# 修改数据文件路径
self.data_files = {
    'main_data': self.data_dir / "你的数据文件.csv",
    # ...
}
```

### 3. 运行分析

#### 方法1：直接运行主程序
```bash
python main.py
```

#### 方法2：在Python脚本中使用
```python
from main import DriverAnalysisSystem

# 创建分析系统
system = DriverAnalysisSystem()

# 运行完整分析
results = system.run_complete_analysis()

# 获取分析摘要
summary = system.get_analysis_summary()
print(summary)
```

#### 方法3：使用单个模块
```python
from data_processor import DataProcessor
from model_analyzer import ModelAnalyzer
from config import config

# 数据处理
processor = DataProcessor(config)
processed_data = processor.process_data(raw_data)

# 模型分析
analyzer = ModelAnalyzer(config)
result = analyzer.run_xgboost_analysis(processed_data, 'target_variable')
```

## 输出文件

分析完成后，将在输出目录中生成以下文件：

### 数据文件
- `processed_data.csv`: 预处理后的数据
- `panel_data.csv`: 面板数据结构

### 分析结果
- `model_performance_summary.csv`: 模型性能摘要
- `panel_regression_summary.txt`: 面板回归结果
- `feature_importance_{target}.csv`: 各目标变量的特征重要性
- `shap_values_by_city_{target}.csv`: 各目标变量的城市级SHAP值
- `comprehensive_analysis_report.txt`: 综合分析报告

### 可视化图表
- 特征重要性图表
- SHAP分析图表
- 模型性能对比图表
- 相关性分析图表

## 主要改进

相比原始代码，重构后的系统具有以下优势：

1. **模块化设计**：代码按功能分离，便于维护和扩展
2. **配置集中管理**：所有参数在config.py中统一配置
3. **错误处理增强**：更完善的异常处理和日志记录
4. **代码复用性**：各模块可独立使用
5. **文档完善**：详细的中文注释和文档
6. **测试友好**：模块化结构便于单元测试
7. **扩展性强**：易于添加新的分析方法和可视化功能

## 注意事项

1. 首次运行前请确保数据文件路径正确
2. 大数据集分析可能需要较长时间，建议先用小样本测试
3. 确保有足够的磁盘空间存储输出文件
4. 如遇到内存不足，可在config.py中调整SHAP分析的样本大小

## 故障排除

### 常见问题

1. **导入错误**：确保所有依赖包已正确安装
2. **路径错误**：检查config.py中的路径设置
3. **内存不足**：减少SHAP分析的样本数量
4. **数据格式错误**：确保数据文件格式正确，包含必要的列

### 获取帮助

如果遇到问题，请检查：
1. 日志文件（analysis.log）中的错误信息
2. 确保数据文件格式符合要求
3. 验证所有依赖包版本兼容性

## 版本信息

- 版本：1.0.0
- 创建时间：2025年
- 基于：Step1.驱动力最终代码.py
- Python版本要求：3.7+