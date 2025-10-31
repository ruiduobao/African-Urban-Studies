#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
步骤1: 将矢量转为FID栅格
将城市矢量边界转为与不透水面栅格相同坐标系统的FID栅格
FID值对应每个城市的编号，空值为-999

修改版：使用GDAL直接处理，避免内存溢出问题
高性能版：添加性能优化和多处理支持
直接使用原始old_fid字段版
"""

# 导入必要的库
import os
import numpy as np
from osgeo import gdal, ogr, osr
from tqdm import tqdm
import sys
import time
import multiprocessing as mp
import shutil  # 用于处理文件操作

# 设置GDAL配置参数以提高性能
gdal.SetConfigOption('GDAL_CACHEMAX', '2048')  # 设置GDAL缓存为2GB
gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'TRUE')  # 禁用目录打开时的读取
gdal.SetConfigOption('CPL_VSIL_CURL_ALLOWED_EXTENSIONS', '.tif')  # 加速远程TIF文件读取
gdal.SetConfigOption('GDAL_MAX_DATASET_POOL_SIZE', '256')  # 增加数据集池大小
gdal.SetConfigOption('VSI_CACHE', 'TRUE')  # 启用VSI缓存
gdal.SetConfigOption('VSI_CACHE_SIZE', '1073741824')  # VSI缓存大小设为1GB
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'TRUE'

# 获取可用CPU核心数量用于多处理
CPU_CORES = mp.cpu_count() - 1 or 1  # 保留一个核心给系统使用
print(f"检测到 {CPU_CORES} 个可用CPU核心，将使用多处理")

# 禁用GDAL错误报告，我们将手动处理错误
gdal.UseExceptions()  # 启用异常而不是错误代码
ogr.UseExceptions()

# 设置一个更小的目标栅格分辨率，而不是使用原始分辨率
TARGET_RESOLUTION_FACTOR = 1.0  # 设置为0.5可以将分辨率降低一半，使用1.0保持原始分辨率

# 设置输入输出路径
vector_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市矢量数据\vector_with_patterns_full_fields_2024.shp"
raster_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA\GISA_Africa_2021_binary.tif"
output_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市矢量数据"

# 创建输出目录
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 中间文件路径
fid_raster_path = os.path.join(output_dir, "fid_raster2.tif")

print("="*80)
print("步骤1: 将矢量转换为FID栅格 (空值为-999)")
print("="*80)

start_time = time.time()  # 记录开始时间

try:
    # 1. 读取参考栅格以获取几何信息
    print("读取参考栅格信息...")
    src_ds = gdal.Open(raster_path)
    if src_ds is None:
        raise ValueError(f"无法打开参考栅格: {raster_path}")

    # 获取参考栅格的大小、投影和地理变换
    width = src_ds.RasterXSize
    height = src_ds.RasterYSize
    projection = src_ds.GetProjection()
    geotransform = src_ds.GetGeoTransform()

    # 如果设置了分辨率因子，调整输出栅格的大小
    if TARGET_RESOLUTION_FACTOR != 1.0:
        width = int(width * TARGET_RESOLUTION_FACTOR)
        height = int(height * TARGET_RESOLUTION_FACTOR)
        # 调整地理变换
        new_geotransform = list(geotransform)
        new_geotransform[1] = geotransform[1] / TARGET_RESOLUTION_FACTOR  # 调整X方向像素大小
        new_geotransform[5] = geotransform[5] / TARGET_RESOLUTION_FACTOR  # 调整Y方向像素大小
        geotransform = tuple(new_geotransform)
        print(f"已调整输出分辨率为原始的 {TARGET_RESOLUTION_FACTOR} 倍")

    # 检查地理变换的有效性
    if not all(isinstance(x, (int, float)) for x in geotransform):
        raise ValueError(f"无效的地理变换参数: {geotransform}")

    print(f"栅格大小: {width} x {height} 像素")
    print(f"预计内存需求: {width * height * 4 / (1024**3):.2f} GB")

    # 2. 检查原始矢量数据是否有old_fid字段
    print("检查原始矢量数据的old_fid字段...")
    vector_ds = ogr.Open(vector_path)
    if vector_ds is None:
        raise ValueError(f"无法打开矢量数据: {vector_path}")

    vector_layer = vector_ds.GetLayer()
    feature_count = vector_layer.GetFeatureCount()
    print(f"读取到 {feature_count} 个矢量要素")
    
    # 获取图层定义并检查字段
    layer_defn = vector_layer.GetLayerDefn()
    has_old_fid = False
    fid_field_name = None
    
    for i in range(layer_defn.GetFieldCount()):
        field_defn = layer_defn.GetFieldDefn(i)
        field_name = field_defn.GetName()
        if field_name == "old_fid":
            has_old_fid = True
            fid_field_name = "old_fid"
            break
    
    if not has_old_fid:
        print("警告: 未找到old_fid字段，将使用FID作为栅格化值")
        fid_field_name = "FID"  # 使用OGR的内部FID
    
    print(f"将使用 {fid_field_name} 字段进行栅格化")

    # 3. 使用GDAL的栅格化功能将矢量转为栅格
    raster_start_time = time.time()
    print("开始栅格化矢量... (使用GDAL的栅格化功能)")

    try:
        # 检查目标位置是否可写
        test_path = os.path.join(output_dir, "test_write.txt")
        with open(test_path, 'w') as f:
            f.write("test")
        os.remove(test_path)
    except Exception as e:
        raise IOError(f"输出目录不可写: {output_dir}，错误: {e}")

    # 创建目标栅格 - 添加错误检查
    try:
        # 先确保目标路径不存在
        if os.path.exists(fid_raster_path):
            print(f"删除已存在的目标栅格: {fid_raster_path}")
            try:
                os.remove(fid_raster_path)
            except Exception as e:
                print(f"无法删除已存在的文件: {e}")
                # 尝试使用GDAL删除
                gdal.GetDriverByName('GTiff').Delete(fid_raster_path)
        
        # 检查输出目录是否存在并可写
        if not os.path.exists(os.path.dirname(fid_raster_path)):
            os.makedirs(os.path.dirname(fid_raster_path))
            
        print(f"创建目标栅格: {fid_raster_path}")
        target_driver = gdal.GetDriverByName('GTiff')
        
        # 创建栅格的选项 - 性能优化
        creation_options = [
            'BIGTIFF=YES',       # 支持大文件
            'COMPRESS=LZW',      # 使用LZW压缩，平衡压缩率和速度
            'TILED=YES',         # 使用瓦片组织
            'BLOCKXSIZE=512',    # 使用较大的块大小
            'BLOCKYSIZE=512',
            'NUM_THREADS=ALL_CPUS',  # 使用所有CPU进行压缩
            'SPARSE_OK=YES',     # 允许稀疏文件优化
            'PREDICTOR=2'        # 使用水平差分预测器，提高压缩率
        ]
        
        target_ds = target_driver.Create(
            fid_raster_path, width, height, 1, gdal.GDT_Int32,
            options=creation_options
        )
        
        if target_ds is None:
            raise IOError(f"无法创建目标栅格: {fid_raster_path}")
            
        # 设置目标栅格的地理变换和投影
        target_ds.SetGeoTransform(geotransform)
        target_ds.SetProjection(projection)

        # 设置无数据值
        band = target_ds.GetRasterBand(1)
        band.SetNoDataValue(-999)
        band.Fill(-999)  # 用-999填充整个栅格
    except Exception as e:
        print(f"创建目标栅格时出错: {e}")
        raise

    # 使用GDAL的栅格化功能
    print("正在进行栅格化，这可能需要一些时间...")
    try:
        # 设置栅格化选项 - 性能优化
        options = []
        
        # 根据字段情况设置栅格化选项
        if fid_field_name == "old_fid":
            options.append(f"ATTRIBUTE={fid_field_name}")  # 使用old_fid字段的值
        else:
            options.append("USE_OGR_FID=TRUE")  # 使用OGR的FID
        
        # 添加其他选项
        options.extend([
            "ALL_TOUCHED=TRUE",     # 将所有接触的像素包含进来，加快处理
            "MERGE_ALG=REPLACE",    # 处理重叠区域的方法
            f"NUM_THREADS={CPU_CORES}"  # 使用多线程加速
        ])
        
        print(f"栅格化选项: {options}")
        
        # 执行栅格化
        err = gdal.RasterizeLayer(
            target_ds,           # 目标栅格数据集
            [1],                # 要写入的波段列表
            vector_layer,       # 输入矢量图层
            options=options
        )
        
        if err != 0:
            raise RuntimeError(f"栅格化失败，错误代码: {err}")
            
    except Exception as e:
        print(f"栅格化过程中出错: {e}")
        # 清理可能部分创建的文件
        if target_ds is not None:
            target_ds = None
            gdal.GetDriverByName('GTiff').Delete(fid_raster_path)
        raise

    # 确保数据写入到磁盘
    target_ds.FlushCache()
    
    # 关闭数据源
    target_ds = None
    vector_ds = None
    src_ds = None

    # 验证输出文件
    if not os.path.exists(fid_raster_path):
        raise IOError(f"栅格化完成，但输出文件不存在: {fid_raster_path}")
    
    # 尝试打开生成的栅格以验证其有效性
    try:
        test_ds = gdal.Open(fid_raster_path)
        if test_ds is None:
            raise ValueError("无法打开生成的栅格文件")
        test_ds = None
        print(f"已验证FID栅格的有效性: {fid_raster_path}")
    except Exception as e:
        print(f"生成的栅格文件无效: {e}")
        raise

    # 计算并显示性能统计
    raster_time = time.time() - raster_start_time
    total_time = time.time() - start_time
    
    print(f"栅格化耗时: {raster_time:.2f} 秒 ({raster_time/60:.2f} 分钟)")
    print(f"总处理耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    print(f"FID栅格已保存到: {fid_raster_path}")
    print("步骤1完成!")

except Exception as e:
    import traceback
    print(f"处理过程中出错: {e}")
    traceback.print_exc()
    sys.exit(1) 