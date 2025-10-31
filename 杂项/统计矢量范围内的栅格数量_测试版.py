# -*- coding: utf-8 -*-
"""
统计矢量网格范围内栅格值为1的数量 - 测试版

功能说明：
1. 仅处理前100个矢量要素进行快速测试
2. 验证处理流程和输出格式
3. 生成示例结果

作者：锐多宝 (ruiduobao)
日期：2025年
"""

import os
import sys
import time
import logging
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
from rasterstats import zonal_stats
import warnings
warnings.filterwarnings('ignore')

# 设置文件路径
vector_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\整体非洲不透水面格局\网格矢量\不透水面网格.shp"
raster_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲\GISA_Africa_2021_binary.tif"
output_dir = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\杂项\输出结果"
output_csv = os.path.join(output_dir, "网格栅格统计结果_测试版.csv")
output_shp = os.path.join(output_dir, "网格栅格统计结果_测试版.shp")
log_file = os.path.join(output_dir, "处理日志_测试版.log")

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def main():
    """主函数 - 测试版"""
    logger.info("=" * 60)
    logger.info("开始统计矢量网格范围内的栅格数量 - 测试版")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # 1. 检查文件存在性
    logger.info("检查输入文件...")
    if not os.path.exists(vector_path):
        logger.error(f"矢量文件不存在: {vector_path}")
        return
    
    if not os.path.exists(raster_path):
        logger.error(f"栅格文件不存在: {raster_path}")
        return
    
    logger.info("输入文件检查完成")
    
    # 2. 获取栅格信息
    logger.info("读取栅格文件信息...")
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        raster_bounds = src.bounds
        raster_transform = src.transform
        raster_shape = src.shape
        
    logger.info(f"栅格坐标系: {raster_crs}")
    logger.info(f"栅格范围: {raster_bounds}")
    logger.info(f"栅格尺寸: {raster_shape}")
    
    # 3. 读取矢量数据（仅前100个要素）
    logger.info("读取矢量数据（测试版：仅前100个要素）...")
    vector_gdf = gpd.read_file(vector_path)
    
    # 仅取前100个要素进行测试
    test_size = min(100, len(vector_gdf))
    vector_gdf = vector_gdf.head(test_size).copy()
    
    logger.info(f"测试要素数量: {len(vector_gdf)}")
    logger.info(f"矢量原始坐标系: {vector_gdf.crs}")
    
    # 4. 重投影矢量到栅格坐标系
    if vector_gdf.crs != raster_crs:
        logger.info(f"重投影矢量到栅格坐标系: {raster_crs}")
        vector_gdf = vector_gdf.to_crs(raster_crs)
    else:
        logger.info("矢量与栅格坐标系一致，无需重投影")
    
    # 5. 使用rasterstats进行统计
    logger.info("开始统计栅格值...")
    
    try:
        # 使用rasterstats进行高效统计
        stats = zonal_stats(
            vector_gdf.geometry, 
            raster_path, 
            stats=['sum'],
            nodata=0,
            all_touched=True
        )
        
        # 提取统计结果
        counts = [stat['sum'] if stat['sum'] is not None else 0 for stat in stats]
        vector_gdf['count'] = counts
        
        logger.info("栅格统计完成")
        
    except Exception as e:
        logger.error(f"统计过程中出错: {str(e)}")
        return
    
    # 6. 输出统计信息
    total_count = vector_gdf['count'].sum()
    max_count = vector_gdf['count'].max()
    min_count = vector_gdf['count'].min()
    mean_count = vector_gdf['count'].mean()
    
    logger.info(f"统计完成！")
    logger.info(f"处理要素数: {len(vector_gdf):,}")
    logger.info(f"总像素数: {total_count:,}")
    logger.info(f"最大值: {max_count:,}")
    logger.info(f"最小值: {min_count:,}")
    logger.info(f"平均值: {mean_count:.2f}")
    
    # 7. 显示前10个结果
    logger.info("\n前10个要素的统计结果:")
    for i in range(min(10, len(vector_gdf))):
        logger.info(f"要素 {i+1}: {vector_gdf.iloc[i]['count']} 个像素")
    
    # 8. 保存CSV结果
    logger.info(f"\n保存CSV结果到: {output_csv}")
    result_df = vector_gdf.drop('geometry', axis=1)
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    # 9. 保存更新后的矢量文件
    logger.info(f"保存更新后的矢量文件到: {output_shp}")
    vector_gdf.to_file(output_shp, encoding='utf-8')
    
    # 10. 计算总耗时
    total_time = time.time() - start_time
    logger.info(f"\n测试处理完成！总耗时: {total_time:.2f} 秒")
    logger.info("=" * 60)
    
    # 11. 输出文件信息
    logger.info("\n输出文件:")
    logger.info(f"CSV文件: {output_csv}")
    logger.info(f"矢量文件: {output_shp}")
    logger.info(f"日志文件: {log_file}")

if __name__ == "__main__":
    main()