# 目的：统计每个六边形中的点最多的的最大类型
# 面数据：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\驱动要素制图\所需数据\六边形统计驱动矢量.shp
# 点数据：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\驱动要素制图\所需数据\重要驱动要素矢量.shp
# 重新输出面数据，添加一个波段记录majordriver是哪个类型（字符串）
# 点数据中的类型是属性：most_imp_1属性,值就是类型

import geopandas as gpd
import pandas as pd
import numpy as np
from collections import Counter
import os
import time
from datetime import datetime
import logging
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')

def setup_logging(output_dir):
    """
    设置日志记录系统
    
    参数:
        output_dir: 输出目录路径
    
    返回:
        logger: 配置好的日志记录器
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志文件路径
    log_file = os.path.join(output_dir, f'hexagon_point_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    # 配置日志记录器
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"日志文件已创建: {log_file}")
    
    return logger

def process_hexagon_chunk(hexagon_chunk, points_gdf, logger):
    """
    处理六边形数据块，统计每个六边形中点的最大类型
    
    参数:
        hexagon_chunk: 六边形数据块
        points_gdf: 点数据GeoDataFrame
        logger: 日志记录器
    
    返回:
        处理后的六边形数据块
    """
    try:
        # 为每个六边形统计点的类型
        for idx, hexagon in hexagon_chunk.iterrows():
            # 获取六边形几何
            hex_geom = hexagon.geometry
            
            # 找到在该六边形内的所有点
            points_in_hex = points_gdf[points_gdf.geometry.within(hex_geom)]
            
            if len(points_in_hex) > 0:
                # 统计most_imp_1属性的类型分布
                type_counts = Counter(points_in_hex['most_imp_1'].dropna())
                
                if type_counts:
                    # 找到最多的类型
                    most_common_type = type_counts.most_common(1)[0][0]
                    hexagon_chunk.loc[idx, 'majordriver'] = str(most_common_type)
                    hexagon_chunk.loc[idx, 'point_count'] = len(points_in_hex)
                    hexagon_chunk.loc[idx, 'type_diversity'] = len(type_counts)
                else:
                    # 如果没有有效的类型数据
                    hexagon_chunk.loc[idx, 'majordriver'] = 'No_Data'
                    hexagon_chunk.loc[idx, 'point_count'] = len(points_in_hex)
                    hexagon_chunk.loc[idx, 'type_diversity'] = 0
            else:
                # 如果六边形内没有点
                hexagon_chunk.loc[idx, 'majordriver'] = 'No_Points'
                hexagon_chunk.loc[idx, 'point_count'] = 0
                hexagon_chunk.loc[idx, 'type_diversity'] = 0
        
        return hexagon_chunk
        
    except Exception as e:
        logger.error(f"处理六边形数据块时出错: {str(e)}")
        return hexagon_chunk

def analyze_hexagon_points(hexagon_path, points_path, output_path, chunk_size=100, n_processes=None):
    """
    分析每个六边形中点的最大类型
    
    参数:
        hexagon_path: 六边形矢量文件路径
        points_path: 点矢量文件路径
        output_path: 输出文件路径
        chunk_size: 数据块大小
        n_processes: 进程数量，默认为CPU核心数-1
    """
    # 设置输出目录和日志
    output_dir = os.path.dirname(output_path)
    logger = setup_logging(output_dir)
    
    start_time = time.time()
    logger.info("开始六边形点类型分析")
    
    try:
        # 读取数据
        logger.info("正在读取六边形数据...")
        hexagon_gdf = gpd.read_file(hexagon_path)
        logger.info(f"六边形数据读取完成，共 {len(hexagon_gdf)} 个六边形")
        
        logger.info("正在读取点数据...")
        points_gdf = gpd.read_file(points_path)
        logger.info(f"点数据读取完成，共 {len(points_gdf)} 个点")
        
        # 检查必要的字段
        if 'most_imp_1' not in points_gdf.columns:
            raise ValueError("点数据中缺少 'most_imp_1' 字段")
        
        # 确保坐标系一致
        if hexagon_gdf.crs != points_gdf.crs:
            logger.warning("坐标系不一致，正在转换点数据坐标系...")
            points_gdf = points_gdf.to_crs(hexagon_gdf.crs)
        
        # 添加新字段
        hexagon_gdf['majordriver'] = 'Unknown'
        hexagon_gdf['point_count'] = 0
        hexagon_gdf['type_diversity'] = 0
        
        # 统计点数据中的类型分布
        logger.info("统计点数据中的类型分布...")
        type_distribution = points_gdf['most_imp_1'].value_counts()
        logger.info(f"点数据类型分布:\n{type_distribution}")
        
        # 设置进程数
        if n_processes is None:
            n_processes = max(1, cpu_count() - 1)
        
        logger.info(f"使用 {n_processes} 个进程进行并行处理")
        
        # 将六边形数据分块
        hexagon_chunks = [hexagon_gdf.iloc[i:i+chunk_size].copy() 
                         for i in range(0, len(hexagon_gdf), chunk_size)]
        
        logger.info(f"数据已分为 {len(hexagon_chunks)} 个块，每块最多 {chunk_size} 个六边形")
        
        # 使用多进程处理
        if n_processes > 1 and len(hexagon_chunks) > 1:
            logger.info("开始多进程处理...")
            
            # 创建部分函数
            process_func = partial(process_hexagon_chunk, points_gdf=points_gdf, logger=logger)
            
            # 多进程处理
            with Pool(processes=n_processes) as pool:
                processed_chunks = pool.map(process_func, hexagon_chunks)
            
            # 合并结果
            result_gdf = pd.concat(processed_chunks, ignore_index=True)
        else:
            logger.info("使用单进程处理...")
            # 单进程处理
            processed_chunks = []
            for i, chunk in enumerate(hexagon_chunks):
                logger.info(f"处理第 {i+1}/{len(hexagon_chunks)} 个数据块")
                processed_chunk = process_hexagon_chunk(chunk, points_gdf, logger)
                processed_chunks.append(processed_chunk)
            
            result_gdf = pd.concat(processed_chunks, ignore_index=True)
        
        # 转换为GeoDataFrame
        result_gdf = gpd.GeoDataFrame(result_gdf, crs=hexagon_gdf.crs)
        
        # 统计结果
        logger.info("分析结果统计:")
        majordriver_counts = result_gdf['majordriver'].value_counts()
        logger.info(f"主要驱动类型分布:\n{majordriver_counts}")
        
        total_points = result_gdf['point_count'].sum()
        avg_points_per_hex = result_gdf['point_count'].mean()
        logger.info(f"总点数: {total_points}")
        logger.info(f"平均每个六边形点数: {avg_points_per_hex:.2f}")
        
        # 保存结果
        logger.info(f"正在保存结果到: {output_path}")
        result_gdf.to_file(output_path, driver='ESRI Shapefile', encoding='utf-8')
        
        # 计算处理时间
        end_time = time.time()
        processing_time = end_time - start_time
        logger.info(f"处理完成！总耗时: {processing_time:.2f} 秒")
        
        # 保存统计报告
        report_path = os.path.join(output_dir, f'analysis_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("六边形点类型分析报告\n")
            f.write("=" * 50 + "\n")
            f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"六边形数量: {len(result_gdf)}\n")
            f.write(f"点数据数量: {len(points_gdf)}\n")
            f.write(f"总处理时间: {processing_time:.2f} 秒\n\n")
            
            f.write("主要驱动类型分布:\n")
            for driver_type, count in majordriver_counts.items():
                f.write(f"  {driver_type}: {count} 个六边形\n")
            
            f.write(f"\n平均每个六边形点数: {avg_points_per_hex:.2f}\n")
            f.write(f"最大点数的六边形: {result_gdf['point_count'].max()} 个点\n")
            f.write(f"无点的六边形数量: {len(result_gdf[result_gdf['point_count'] == 0])}\n")
        
        logger.info(f"分析报告已保存到: {report_path}")
        
    except Exception as e:
        logger.error(f"处理过程中出现错误: {str(e)}")
        raise

def main():
    """
    主函数
    """
    # 输入文件路径
    hexagon_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\简化版代码驱动\制图代码\输出结果\六边形统计驱动矢量_带主要驱动类型_3000KM2_替代.shp"
    points_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\驱动要素制图\所需数据\重要驱动要素矢量2.shp"
    
    # 输出文件路径
    output_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\简化版代码驱动\制图代码\输出结果"
    output_path = os.path.join(output_dir, "F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\驱动要素制图\所需数据\六边形统计驱动矢量_带主要驱动类型_3000km2.shp")
    
    # 检查输入文件是否存在
    if not os.path.exists(hexagon_path):
        print(f"错误：六边形文件不存在 - {hexagon_path}")
        return
    
    if not os.path.exists(points_path):
        print(f"错误：点文件不存在 - {points_path}")
        return
    
    # 执行分析
    try:
        analyze_hexagon_points(
            hexagon_path=hexagon_path,
            points_path=points_path,
            output_path=output_path,
            chunk_size=100,  # 可以根据内存情况调整
            n_processes=None  # 自动使用CPU核心数-1
        )
        print("\n分析完成！请查看输出文件和日志。")
        
    except Exception as e:
        print(f"分析过程中出现错误: {str(e)}")

if __name__ == "__main__":
    main()

