# 栅格数据处理脚本使用说明

本目录包含两个独立的Python脚本，用于处理栅格数据的裁剪和像素统计。

## 脚本说明

### 1_裁剪栅格数据.py
**功能**: 根据矢量文件中的每个要素裁剪栅格数据并保存为TIF文件

**主要特性**:
- 自动投影转换，确保矢量和栅格坐标系一致
- 多进程并行处理，提高效率
- 分块处理大要素，避免内存溢出
- 保持地理变换参数和投影信息
- 输出裁剪后的TIF文件到 `clipped_rasters` 目录

**输入文件**:
- 矢量文件: `完整region.shp`
- 栅格文件: `非洲_不透水面镶嵌_arcgis_等面积.tif`

**输出**:
- 裁剪后的TIF文件: `clipped_rasters/feature_{fid}_clipped.tif`
- 日志文件: `clip_raster_log_{timestamp}.txt`

### 2_统计像素个数.py
**功能**: 统计裁剪后TIF文件中1-39像素值的个数并输出到CSV文件

**主要特性**:
- 读取 `clipped_rasters` 目录中的所有TIF文件
- 多进程并行处理多个TIF文件
- 高效的numpy数组操作进行像素值统计
- 输出详细的统计结果和摘要

**输入**:
- TIF文件目录: `clipped_rasters/`

**输出**:
- 详细统计结果: `pixel_count_results_{timestamp}.csv`
- 统计摘要: `pixel_count_summary_{timestamp}.csv`
- 日志文件: `pixel_count_log_{timestamp}.txt`

## 使用步骤

### 步骤1: 裁剪栅格数据
```bash
python 1_裁剪栅格数据.py
```

这将:
1. 读取矢量文件中的所有要素
2. 对每个要素裁剪栅格数据
3. 将裁剪结果保存为TIF文件到 `clipped_rasters` 目录

### 步骤2: 统计像素个数
```bash
python 2_统计像素个数.py
```

这将:
1. 读取 `clipped_rasters` 目录中的所有TIF文件
2. 统计每个文件中像素值1-39的个数
3. 输出统计结果到CSV文件

## 输出文件说明

### 裁剪结果文件
- **文件名格式**: `feature_{fid}_clipped.tif`
- **内容**: 按要素形状裁剪的栅格数据
- **投影**: 保持与原始栅格相同的投影信息

### 统计结果文件
- **pixel_count_results_{timestamp}.csv**: 详细统计结果
  - `feature_fid`: 要素ID
  - `filename`: TIF文件名
  - `total_pixels`: 总像素数
  - `impervious_pixels`: 不透水面像素数（1-39）
  - `pixel_value_0` 到 `pixel_value_39`: 各像素值的个数

- **pixel_count_summary_{timestamp}.csv**: 统计摘要
  - 处理文件数
  - 总像素数
  - 不透水面像素数
  - 不透水面比例

## 性能优化

- **多进程处理**: 两个脚本都使用多进程并行处理，充分利用CPU资源
- **分块处理**: 第一个脚本对大要素使用分块处理，避免内存溢出
- **内存管理**: 及时释放GDAL数据集，避免内存泄漏
- **进度显示**: 实时显示处理进度和预计剩余时间

## 注意事项

1. **依赖库**: 需要安装 GDAL, numpy, pandas 等库
2. **文件路径**: 脚本中的文件路径需要根据实际情况修改
3. **内存使用**: 处理大文件时注意监控内存使用情况
4. **磁盘空间**: 确保有足够的磁盘空间存储裁剪后的TIF文件

## 错误处理

- 所有操作都有异常处理机制
- 详细的日志记录，便于问题排查
- 进度跟踪，可以了解处理状态

## 作者

锐多宝 (ruiduobao) - 2025年