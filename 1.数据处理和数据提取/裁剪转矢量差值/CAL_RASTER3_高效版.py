# -*- coding: utf-8 -*-
"""
目的：将城市边界矢量文件栅格化为与GISA不透水面栅格相同坐标系和范围的栅格文件（高效版）
功能：
1. 读取城市边界矢量文件和模板栅格文件
2. 检查并处理坐标系投影
3. 将矢量数据栅格化，使用城市ID作为像元值
4. 输出与模板栅格具有相同元数据的GeoTIFF文件
5. 使用GDAL的RasterizeLayer函数一次性完成栅格化，避免分块处理的性能问题

性能优势：
- 使用GDAL的RasterizeLayer函数，在C++层面一次性完成栅格化
- 避免Python循环和分块处理的开销
- 利用GDAL内置的多线程和优化算法
- 减少内存碎片化和I/O操作

输入数据：
- 城市边界矢量文件：包含城市边界多边形和唯一ID字段
- 模板栅格文件：提供输出栅格的坐标系、范围、变换和尺寸

输出数据：
- 栅格化的城市ID文件：像元值为城市ID，背景为NoData值

作者：锐多宝 (ruiduobao)
日期：2025-07-17
版本：高效版 v1.0
"""

import os
import sys
import time
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
from osgeo import gdal, ogr, osr
import warnings
warnings.filterwarnings('ignore')

# 启用GDAL异常
gdal.UseExceptions()
ogr.UseExceptions()

# ==================== 配置参数 ====================

# 输入文件路径配置
VECTOR_FILE = Path(r"/work/home/chengrui1075/AFA_sci/data/vector_with_patterns_full_fields_2024.shp")
TEMPLATE_RASTER = Path(r"/work/home/chengrui1075/AFA_sci/data/GISA_Africa_2021_binary.tif")

# 输出文件路径配置
OUTPUT_DIR = Path(r"/work/home/chengrui1075/AFA_sci/data")
OUTPUT_FILE = OUTPUT_DIR / "city_id_raster_efficient2.tif"
LOG_DIR = OUTPUT_DIR / "logs"

# 处理参数配置
CITY_ID_FIELD = "old_fid"  # 城市ID字段名
NODATA_VALUE = -99  # NoData值
OUTPUT_DTYPE = gdal.GDT_Int16  # 输出数据类型

# GDAL性能优化配置
gdal.SetConfigOption('GDAL_CACHEMAX', '4096')  # 设置GDAL缓存为4GB
gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'TRUE')  # 禁用目录读取
gdal.SetConfigOption('GDAL_MAX_DATASET_POOL_SIZE', '512')  # 增加数据集池大小
gdal.SetConfigOption('VSI_CACHE', 'TRUE')  # 启用VSI缓存
gdal.SetConfigOption('VSI_CACHE_SIZE', '2147483648')  # VSI缓存大小设为2GB

# ==================== 日志配置 ====================

def setup_logging():
    """
    设置日志记录系统
    
    返回:
        str: 日志文件路径
    """
    # 创建日志目录
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # 设置日志文件名（包含时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"city_rasterization_efficient_{timestamp}.log"
    
    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return str(log_file)

# ==================== 核心处理函数 ====================

def check_and_reproject_vector(vector_path, target_crs):
    """
    检查矢量数据的坐标系，如果与目标坐标系不一致则进行重投影
    
    参数:
        vector_path (Path): 矢量文件路径
        target_crs: 目标坐标系
    
    返回:
        str: 重投影后的矢量文件路径（如果需要重投影）或原始路径
    """
    # 打开矢量数据
    vector_ds = ogr.Open(str(vector_path))
    if vector_ds is None:
        raise ValueError(f"无法打开矢量数据: {vector_path}")
    
    vector_layer = vector_ds.GetLayer()
    vector_srs = vector_layer.GetSpatialRef()
    
    logging.info(f"矢量数据原始坐标系: {vector_srs}")
    logging.info(f"目标坐标系: {target_crs}")
    
    # 检查坐标系是否一致
    target_srs = osr.SpatialReference()
    target_srs.ImportFromWkt(target_crs)
    
    if vector_srs.IsSame(target_srs):
        logging.info("坐标系一致，无需重投影")
        vector_ds = None
        return str(vector_path)
    else:
        logging.info("坐标系不一致，开始重投影...")
        start_time = time.time()
        
        # 创建重投影后的临时文件
        temp_vector_path = OUTPUT_DIR / "temp_reprojected_vector.shp"
        
        # 创建输出数据源
        driver = ogr.GetDriverByName("ESRI Shapefile")
        if temp_vector_path.exists():
            driver.DeleteDataSource(str(temp_vector_path))
        
        out_ds = driver.CreateDataSource(str(temp_vector_path))
        out_layer = out_ds.CreateLayer("reprojected", target_srs, ogr.wkbPolygon)
        
        # 复制字段定义
        layer_defn = vector_layer.GetLayerDefn()
        for i in range(layer_defn.GetFieldCount()):
            field_defn = layer_defn.GetFieldDefn(i)
            out_layer.CreateField(field_defn)
        
        # 创建坐标变换
        transform = osr.CoordinateTransformation(vector_srs, target_srs)
        
        # 重投影要素
        vector_layer.ResetReading()
        for feature in vector_layer:
            geom = feature.GetGeometryRef()
            if geom:
                geom.Transform(transform)
                
            # 创建新要素
            out_feature = ogr.Feature(out_layer.GetLayerDefn())
            out_feature.SetGeometry(geom)
            
            # 复制属性
            for i in range(layer_defn.GetFieldCount()):
                out_feature.SetField(i, feature.GetField(i))
            
            out_layer.CreateFeature(out_feature)
            out_feature = None
        
        # 关闭数据源
        vector_ds = None
        out_ds = None
        
        reproject_time = time.time() - start_time
        logging.info(f"重投影完成，耗时: {reproject_time:.2f} 秒")
        
        return str(temp_vector_path)

def validate_city_id_field(vector_path, id_field):
    """
    验证城市ID字段的有效性
    
    参数:
        vector_path (str): 矢量文件路径
        id_field (str): ID字段名
    
    返回:
        bool: 验证是否通过
    """
    vector_ds = ogr.Open(vector_path)
    if vector_ds is None:
        logging.error(f"无法打开矢量数据: {vector_path}")
        return False
    
    vector_layer = vector_ds.GetLayer()
    layer_defn = vector_layer.GetLayerDefn()
    
    # 检查字段是否存在
    field_index = layer_defn.GetFieldIndex(id_field)
    if field_index == -1:
        logging.error(f"字段 '{id_field}' 不存在于矢量数据中")
        available_fields = [layer_defn.GetFieldDefn(i).GetName() for i in range(layer_defn.GetFieldCount())]
        logging.info(f"可用字段: {available_fields}")
        vector_ds = None
        return False
    
    # 检查字段数据类型
    field_defn = layer_defn.GetFieldDefn(field_index)
    field_type = field_defn.GetType()
    if field_type not in [ogr.OFTInteger, ogr.OFTInteger64]:
        logging.error(f"字段 '{id_field}' 不是整数类型，当前类型: {field_type}")
        vector_ds = None
        return False
    
    # 统计字段值
    feature_count = vector_layer.GetFeatureCount()
    min_id = float('inf')
    max_id = float('-inf')
    null_count = 0
    unique_values = set()
    
    vector_layer.ResetReading()
    for feature in vector_layer:
        value = feature.GetField(id_field)
        if value is None:
            null_count += 1
        else:
            min_id = min(min_id, value)
            max_id = max(max_id, value)
            unique_values.add(value)
    
    if null_count > 0:
        logging.warning(f"字段 '{id_field}' 中有 {null_count} 个空值，将被跳过")
    
    logging.info(f"城市ID统计:")
    logging.info(f"  最小值: {min_id}")
    logging.info(f"  最大值: {max_id}")
    logging.info(f"  唯一值数量: {len(unique_values)}")
    logging.info(f"  总要素数量: {feature_count}")
    
    # 检查ID值是否与NoData值冲突
    if min_id <= NODATA_VALUE <= max_id:
        logging.error(f"城市ID范围 [{min_id}, {max_id}] 与NoData值 {NODATA_VALUE} 冲突")
        vector_ds = None
        return False
    
    vector_ds = None
    return True

def optimize_raster_creation_options(width, height):
    """
    根据栅格大小优化创建选项
    
    参数:
        width (int): 栅格宽度
        height (int): 栅格高度
    
    返回:
        list: 优化的创建选项
    """
    # 计算栅格大小（MB）
    size_mb = (width * height * 2) / (1024 * 1024)  # int16 = 2 bytes
    
    # 基础选项
    options = [
        'COMPRESS=LZW',
        'PREDICTOR=2',
        'TILED=YES',
        'SPARSE_OK=YES',
        'NUM_THREADS=ALL_CPUS'
    ]
    
    # 根据大小调整选项
    if size_mb > 1000:  # 大于1GB
        options.extend([
            'BIGTIFF=YES',
            'BLOCKXSIZE=512',
            'BLOCKYSIZE=512'
        ])
        logging.info(f"大栅格 ({size_mb:.1f} MB)，使用BigTIFF和优化块大小")
    else:
        options.extend([
            'BLOCKXSIZE=256',
            'BLOCKYSIZE=256'
        ])
        logging.info(f"标准栅格 ({size_mb:.1f} MB)，使用标准配置")
    
    return options

# ==================== 主处理函数 ====================

def rasterize_city_boundaries_efficient():
    """
    主处理函数：将城市边界矢量栅格化（高效版）
    
    返回:
        bool: 处理是否成功
    """
    try:
        # 1. 读取模板栅格获取元数据
        logging.info("读取模板栅格文件...")
        template_ds = gdal.Open(str(TEMPLATE_RASTER))
        if template_ds is None:
            raise ValueError(f"无法打开模板栅格: {TEMPLATE_RASTER}")
        
        width = template_ds.RasterXSize
        height = template_ds.RasterYSize
        projection = template_ds.GetProjection()
        geotransform = template_ds.GetGeoTransform()
        
        logging.info(f"模板栅格信息:")
        logging.info(f"  尺寸: {width} x {height}")
        logging.info(f"  坐标系: {projection[:100]}...")
        logging.info(f"  地理变换: {geotransform}")
        
        template_ds = None
        
        # 2. 验证城市ID字段
        if not validate_city_id_field(str(VECTOR_FILE), CITY_ID_FIELD):
            return False
        
        # 3. 检查并处理坐标系
        processed_vector_path = check_and_reproject_vector(VECTOR_FILE, projection)
        
        # 4. 创建输出目录
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        # 5. 创建目标栅格
        logging.info("创建目标栅格...")
        
        # 删除已存在的输出文件
        if OUTPUT_FILE.exists():
            logging.info(f"删除已存在的目标栅格: {OUTPUT_FILE}")
            OUTPUT_FILE.unlink()
        
        # 获取优化的创建选项
        creation_options = optimize_raster_creation_options(width, height)
        
        # 创建目标栅格
        driver = gdal.GetDriverByName('GTiff')
        target_ds = driver.Create(
            str(OUTPUT_FILE), width, height, 1, OUTPUT_DTYPE,
            options=creation_options
        )
        
        if target_ds is None:
            raise IOError(f"无法创建目标栅格: {OUTPUT_FILE}")
        
        # 设置目标栅格的地理变换和投影
        target_ds.SetGeoTransform(geotransform)
        target_ds.SetProjection(projection)
        
        # 设置无数据值
        band = target_ds.GetRasterBand(1)
        band.SetNoDataValue(NODATA_VALUE)
        band.Fill(NODATA_VALUE)  # 用NoData值填充整个栅格
        
        # 6. 打开矢量数据
        logging.info("打开矢量数据...")
        vector_ds = ogr.Open(processed_vector_path)
        if vector_ds is None:
            raise ValueError(f"无法打开矢量数据: {processed_vector_path}")
        
        vector_layer = vector_ds.GetLayer()
        feature_count = vector_layer.GetFeatureCount()
        logging.info(f"读取到 {feature_count} 个矢量要素")
        
        # 7. 执行高效栅格化
        logging.info("开始高效栅格化处理...")
        start_time = time.time()
        
        # 设置栅格化选项
        rasterize_options = [
            f"ATTRIBUTE={CITY_ID_FIELD}",  # 使用指定字段的值
            "ALL_TOUCHED=TRUE",     # 将所有接触的像素包含进来
            "MERGE_ALG=REPLACE",    # 处理重叠区域的方法
            "NUM_THREADS=ALL_CPUS"  # 使用所有CPU加速
        ]
        
        logging.info(f"栅格化选项: {rasterize_options}")
        
        # 执行栅格化（关键：一次性完成）
        err = gdal.RasterizeLayer(
            target_ds,           # 目标栅格数据集
            [1],                # 要写入的波段列表
            vector_layer,       # 输入矢量图层
            options=rasterize_options
        )
        
        if err != 0:
            raise RuntimeError(f"栅格化失败，错误代码: {err}")
        
        rasterize_time = time.time() - start_time
        logging.info(f"栅格化完成，耗时: {rasterize_time:.2f} 秒")
        
        # 8. 确保数据写入到磁盘
        target_ds.FlushCache()
        
        # 9. 添加元数据
        logging.info("添加元数据...")
        target_ds.SetMetadataItem("DESCRIPTION", "City boundaries rasterized to match GISA template (Efficient Version)")
        target_ds.SetMetadataItem("CITY_ID_FIELD", CITY_ID_FIELD)
        target_ds.SetMetadataItem("NODATA_VALUE", str(NODATA_VALUE))
        target_ds.SetMetadataItem("PROCESSING_DATE", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        target_ds.SetMetadataItem("SOURCE_VECTOR", str(VECTOR_FILE))
        target_ds.SetMetadataItem("TEMPLATE_RASTER", str(TEMPLATE_RASTER))
        target_ds.SetMetadataItem("VERSION", "Efficient v1.0")
        target_ds.SetMetadataItem("METHOD", "GDAL RasterizeLayer - Single Pass")
        
        # 10. 关闭数据源
        target_ds = None
        vector_ds = None
        
        # 11. 验证输出文件
        logging.info("验证输出文件...")
        if not OUTPUT_FILE.exists():
            raise IOError(f"栅格化完成，但输出文件不存在: {OUTPUT_FILE}")
        
        # 尝试打开生成的栅格以验证其有效性
        verify_ds = gdal.Open(str(OUTPUT_FILE))
        if verify_ds is None:
            raise ValueError("无法打开生成的栅格文件")
        
        # 简单统计
        verify_band = verify_ds.GetRasterBand(1)
        stats = verify_band.GetStatistics(True, True)
        logging.info(f"栅格统计: 最小值={stats[0]}, 最大值={stats[1]}, 平均值={stats[2]:.2f}, 标准差={stats[3]:.2f}")
        
        verify_ds = None
        
        # 12. 清理临时文件
        if processed_vector_path != str(VECTOR_FILE):
            logging.info("清理临时重投影文件...")
            temp_path = Path(processed_vector_path)
            for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
                temp_file = temp_path.with_suffix(ext)
                if temp_file.exists():
                    temp_file.unlink()
        
        logging.info(f"输出文件已保存: {OUTPUT_FILE}")
        logging.info("高效栅格化处理完成!")
        
        return True
        
    except Exception as e:
        logging.error(f"高效栅格化处理失败: {e}")
        import traceback
        logging.error(traceback.format_exc())
        return False

# ==================== 主程序入口 ====================

if __name__ == "__main__":
    # 设置日志
    log_file = setup_logging()
    logging.info("="*80)
    logging.info("城市边界矢量栅格化处理 - 高效版")
    logging.info("="*80)
    logging.info(f"日志文件: {log_file}")
    
    # 记录开始时间
    total_start_time = time.time()
    
    try:
        # 执行主处理
        success = rasterize_city_boundaries_efficient()
        
        # 计算总耗时
        total_time = time.time() - total_start_time
        
        if success:
            logging.info(f"处理成功完成，总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
            logging.info("="*80)
        else:
            logging.error("处理失败")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logging.info("用户中断处理")
        sys.exit(1)
    except Exception as e:
        logging.error(f"未预期的错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        sys.exit(1)