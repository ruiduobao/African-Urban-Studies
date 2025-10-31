#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
根据重心和标准差椭圆参数生成矢量数据

功能说明：
1. 读取CSV文件中的重心坐标和椭圆参数
2. 生成点矢量：各年份的重心点
3. 生成线矢量：连接各年份重心点的轨迹线
4. 生成面矢量：各年份的标准差椭圆

作者：锐多宝 (ruiduobao)
日期：2025年
"""

import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon
from shapely.affinity import rotate, translate
import numpy as np
import math
import os
import logging
from datetime import datetime
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
import time

# 默认配置
DEFAULT_CONFIG = {
    "ellipse_precision": 200,  # 椭圆边界点数
    "coordinate_system": "EPSG:4326",  # 坐标系
    "output_encoding": "utf-8",  # 输出编码
    "progress_interval": 10,  # 进度显示间隔
    "enable_validation": True,  # 是否启用数据验证
    "backup_outputs": False  # 是否备份输出文件
}

def load_config(config_file: str = "vector_config.json") -> Dict:
    """
    加载配置文件
    
    参数:
        config_file: 配置文件路径
    
    返回:
        Dict: 配置字典
    """
    config = DEFAULT_CONFIG.copy()
    
    config_path = Path(config_file)
    if config_path.exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                user_config = json.load(f)
                config.update(user_config)
                logging.info(f"已加载配置文件: {config_file}")
        except Exception as e:
            logging.warning(f"加载配置文件失败，使用默认配置: {e}")
    else:
        logging.info("未找到配置文件，使用默认配置")
    
    return config

def save_config(config: Dict, config_file: str = "vector_config.json") -> None:
    """
    保存配置文件
    
    参数:
        config: 配置字典
        config_file: 配置文件路径
    """
    try:
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        logging.info(f"配置已保存到: {config_file}")
    except Exception as e:
        logging.error(f"保存配置文件失败: {e}")

class PerformanceMonitor:
    """
    性能监控类
    """
    
    def __init__(self):
        self.start_time = None
        self.step_times = {}
        self.memory_usage = {}
    
    def start(self):
        """开始监控"""
        self.start_time = time.time()
        logging.info("性能监控开始")
    
    def step(self, step_name: str):
        """记录步骤时间"""
        if self.start_time is None:
            self.start()
        
        current_time = time.time()
        self.step_times[step_name] = current_time - self.start_time
        logging.info(f"步骤 '{step_name}' 完成，耗时: {self.step_times[step_name]:.2f}秒")
    
    def get_summary(self) -> str:
        """获取性能摘要"""
        if not self.step_times:
            return "无性能数据"
        
        total_time = max(self.step_times.values())
        summary = f"\n性能摘要:\n"
        summary += f"总耗时: {total_time:.2f}秒\n"
        
        for step, duration in self.step_times.items():
            percentage = (duration / total_time) * 100 if total_time > 0 else 0
            summary += f"- {step}: {duration:.2f}秒 ({percentage:.1f}%)\n"
        
        return summary

def setup_logging():
    """
    设置日志配置
    """
    log_file = f"矢量生成日志_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return log_file

def validate_data(df):
    """
    验证输入数据的完整性和有效性
    
    参数:
        df: 包含椭圆参数的DataFrame
    
    返回:
        bool: 数据是否有效
    """
    required_columns = ['Year', 'Center_Longitude', 'Center_Latitude', 
                       'Rotation_Angle_Degrees', 'Semi_Major_Axis', 'Semi_Minor_Axis']
    
    # 检查必需列是否存在
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logging.error(f"缺少必需的列: {missing_columns}")
        return False
    
    # 检查数据是否有缺失值
    if df[required_columns].isnull().any().any():
        logging.warning("数据中存在缺失值")
        null_counts = df[required_columns].isnull().sum()
        for col, count in null_counts.items():
            if count > 0:
                logging.warning(f"列 '{col}' 有 {count} 个缺失值")
    
    # 检查数据范围的合理性
    if not (-180 <= df['Center_Longitude'].min() <= df['Center_Longitude'].max() <= 180):
        logging.warning("经度数据超出合理范围 [-180, 180]")
    
    if not (-90 <= df['Center_Latitude'].min() <= df['Center_Latitude'].max() <= 90):
        logging.warning("纬度数据超出合理范围 [-90, 90]")
    
    if (df['Semi_Major_Axis'] <= 0).any() or (df['Semi_Minor_Axis'] <= 0).any():
        logging.warning("半轴长度存在非正值")
    
    logging.info("数据验证完成")
    return True

def create_ellipse(center_lon: float, center_lat: float, semi_major: float, 
                  semi_minor: float, rotation_angle: float, precision: int = 200) -> Polygon:
    """
    创建标准差椭圆的几何形状
    
    参数:
        center_lon: 椭圆中心经度
        center_lat: 椭圆中心纬度
        semi_major: 长半轴长度（度）
        semi_minor: 短半轴长度（度）
        rotation_angle: 旋转角度（度）
        precision: 椭圆边界点数，默认200
    
    返回:
        Polygon: 椭圆几何形状
    
    异常:
        ValueError: 当参数无效时抛出
    """
    try:
        # 参数验证
        if semi_major <= 0 or semi_minor <= 0:
            raise ValueError(f"半轴长度必须为正值: major={semi_major}, minor={semi_minor}")
        
        if not (-180 <= center_lon <= 180):
            raise ValueError(f"经度超出有效范围: {center_lon}")
        
        if not (-90 <= center_lat <= 90):
            raise ValueError(f"纬度超出有效范围: {center_lat}")
        
        if precision < 8:
            raise ValueError(f"精度值过低: {precision}，至少需要8个点")
        
        # 创建标准椭圆（以原点为中心）
        angles = np.linspace(0, 2 * np.pi, precision)
        x = semi_major * np.cos(angles)
        y = semi_minor * np.sin(angles)
        
        # 创建椭圆多边形
        ellipse_coords = list(zip(x, y))
        ellipse = Polygon(ellipse_coords)
        
        # 验证椭圆是否有效
        if not ellipse.is_valid:
            raise ValueError("生成的椭圆几何形状无效")
        
        # 旋转椭圆
        rotated_ellipse = rotate(ellipse, rotation_angle, origin=(0, 0))
        
        # 平移到实际中心位置
        final_ellipse = translate(rotated_ellipse, xoff=center_lon, yoff=center_lat)
        
        # 最终验证
        if not final_ellipse.is_valid:
            raise ValueError("最终椭圆几何形状无效")
        
        return final_ellipse
        
    except Exception as e:
        logging.error(f"创建椭圆时发生错误: {e}")
        raise

def main():
    """主函数：生成重心点、轨迹线和标准差椭圆矢量"""
    
    # 设置日志
    log_file = setup_logging()
    logging.info("开始生成标准差椭圆矢量")
    
    # 加载配置
    config = load_config()
    
    # 初始化性能监控
    monitor = PerformanceMonitor()
    monitor.start()
    
    print("开始生成标准差椭圆矢量数据...")
    print(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"椭圆精度: {config['ellipse_precision']} 个边界点")
    print(f"坐标系: {config['coordinate_system']}")
    
    try:
        # 输入文件路径
        csv_file = "1972-2021的重心和椭圆参数.csv"
        csv_path = Path(csv_file)
        
        # 检查输入文件是否存在
        if not csv_path.exists():
            logging.error(f"找不到输入文件: {csv_file}")
            print(f"错误：找不到输入文件 {csv_file}")
            return False
        
        # 读取CSV数据
        logging.info(f"正在读取数据文件: {csv_file}")
        print(f"正在读取数据文件: {csv_file}")
        
        try:
            df = pd.read_csv(csv_file)
            logging.info(f"成功读取 {len(df)} 条记录")
            print(f"成功读取 {len(df)} 条记录")
        except Exception as e:
            logging.error(f"读取CSV文件失败: {e}")
            print(f"错误：无法读取CSV文件 - {e}")
            return False
        
        # 数据验证（如果启用）
        if config['enable_validation']:
            if not validate_data(df):
                logging.error("数据验证失败")
                print("错误：数据验证失败，请检查数据格式")
                return False
            monitor.step("数据验证")
        else:
            logging.info("跳过数据验证")
            print("跳过数据验证")
    
        # 按年份排序
        df = df.sort_values('Year')
        year_range = f"{df['Year'].min()} - {df['Year'].max()}"
        logging.info(f"年份范围: {year_range}")
        
        # 显示数据基本信息
        print("\n数据概览:")
        print(f"年份范围: {year_range}")
        print(f"重心经度范围: {df['Center_Longitude'].min():.6f} - {df['Center_Longitude'].max():.6f}")
        print(f"重心纬度范围: {df['Center_Latitude'].min():.6f} - {df['Center_Latitude'].max():.6f}")
        
        # 1. 生成重心点矢量
        logging.info("开始创建重心点矢量")
        print("\n1. 正在生成重心点矢量...")
        
        try:
            points = []
            for idx, row in df.iterrows():
                try:
                    point = Point(row['Center_Longitude'], row['Center_Latitude'])
                    points.append({
                        'geometry': point,
                        'Year': row['Year'],
                        'Longitude': row['Center_Longitude'],
                        'Latitude': row['Center_Latitude'],
                        'Rotation_Angle': row['Rotation_Angle_Degrees'],
                        'Semi_Major_Axis': row['Semi_Major_Axis'],
                        'Semi_Minor_Axis': row['Semi_Minor_Axis']
                    })
                    if (idx + 1) % config['progress_interval'] == 0:
                        print(f"  已处理 {idx + 1}/{len(df)} 个重心点")
                except Exception as e:
                    logging.warning(f"创建第{idx+1}个重心点时出错: {e}")
                    continue
            
            if not points:
                raise ValueError("没有成功创建任何重心点")
            
            # 创建重心点GeoDataFrame
            points_gdf = gpd.GeoDataFrame(points, crs=config['coordinate_system'])
            
            # 保存重心点矢量
            points_output = f"重心点矢量_{df['Year'].min()}-{df['Year'].max()}.shp"
            points_gdf.to_file(points_output, encoding=config['output_encoding'])
            logging.info(f"重心点矢量已保存: {points_output}")
            print(f"重心点矢量已保存: {points_output} (共{len(points)}个点)")
            monitor.step("重心点矢量生成")
            
        except Exception as e:
            logging.error(f"创建重心点矢量失败: {e}")
            print(f"错误：创建重心点矢量失败 - {e}")
            return False
    
        # 2. 生成重心轨迹线矢量
        logging.info("开始创建重心轨迹线矢量")
        print("\n2. 正在生成重心轨迹线矢量...")
        
        try:
            # 创建轨迹线坐标
            line_coords = [(row['Center_Longitude'], row['Center_Latitude']) for _, row in df.iterrows()]
            
            if len(line_coords) < 2:
                raise ValueError("至少需要2个点才能创建轨迹线")
            
            trajectory_line = LineString(line_coords)
            
            # 创建轨迹线GeoDataFrame
            line_gdf = gpd.GeoDataFrame({
                'geometry': [trajectory_line],
                'start_year': [df['Year'].min()],
                'end_year': [df['Year'].max()],
                'total_years': [len(df)],
                'total_length': [trajectory_line.length],
                'description': [f"重心轨迹线 {df['Year'].min()}-{df['Year'].max()}"]
            }, crs=config['coordinate_system'])
            
            # 保存轨迹线矢量
            line_output = f"重心轨迹线_{df['Year'].min()}-{df['Year'].max()}.shp"
            line_gdf.to_file(line_output, encoding=config['output_encoding'])
            logging.info(f"重心轨迹线矢量已保存: {line_output}")
            print(f"重心轨迹线矢量已保存: {line_output} (长度: {trajectory_line.length:.6f}度)")
            monitor.step("重心轨迹线生成")
            
        except Exception as e:
            logging.error(f"创建重心轨迹线矢量失败: {e}")
            print(f"错误：创建重心轨迹线矢量失败 - {e}")
            return False
    
        # 3. 生成标准差椭圆面矢量
        logging.info("开始创建标准差椭圆面矢量")
        print("\n3. 正在生成标准差椭圆面矢量...")
        
        try:
            ellipses = []
            failed_count = 0
            
            for idx, row in df.iterrows():
                print(f"  处理第 {idx+1}/{len(df)} 个椭圆 (年份: {row['Year']})")
                
                try:
                    # 创建椭圆几何形状
                    ellipse = create_ellipse(
                        center_lon=row['Center_Longitude'],
                        center_lat=row['Center_Latitude'],
                        semi_major=row['Semi_Major_Axis'],
                        semi_minor=row['Semi_Minor_Axis'],
                        rotation_angle=row['Rotation_Angle_Degrees'],
                        precision=config['ellipse_precision']
                    )
                    
                    ellipses.append({
                        'geometry': ellipse,
                        'Year': row['Year'],
                        'Center_Lon': row['Center_Longitude'],
                        'Center_Lat': row['Center_Latitude'],
                        'Rotation_Angle': row['Rotation_Angle_Degrees'],
                        'Semi_Major': row['Semi_Major_Axis'],
                        'Semi_Minor': row['Semi_Minor_Axis'],
                        'Area': ellipse.area,  # 椭圆面积
                        'Perimeter': ellipse.length  # 椭圆周长
                    })
                    
                except Exception as e:
                    failed_count += 1
                    logging.warning(f"年份 {row['Year']} 的椭圆生成失败: {e}")
                    print(f"  警告：年份 {row['Year']} 的椭圆生成失败: {e}")
                    continue
            
            if not ellipses:
                raise ValueError("没有成功创建任何椭圆")
            
            if failed_count > 0:
                logging.warning(f"共有 {failed_count} 个椭圆生成失败")
                print(f"  注意：共有 {failed_count} 个椭圆生成失败")
            
            # 创建椭圆GeoDataFrame
            ellipses_gdf = gpd.GeoDataFrame(ellipses, crs=config['coordinate_system'])
            
            # 保存椭圆矢量
            ellipses_output = f"标准差椭圆_{df['Year'].min()}-{df['Year'].max()}.shp"
            ellipses_gdf.to_file(ellipses_output, encoding=config['output_encoding'])
            logging.info(f"标准差椭圆矢量已保存: {ellipses_output}")
            print(f"标准差椭圆矢量已保存: {ellipses_output} (共{len(ellipses)}个椭圆)")
            monitor.step("标准差椭圆生成")
            
        except Exception as e:
            logging.error(f"创建标准差椭圆矢量失败: {e}")
            print(f"错误：创建标准差椭圆矢量失败 - {e}")
            return False
    
        # 4. 生成统计报告
        logging.info("开始生成统计报告")
        print("\n4. 正在生成统计报告...")
        
        try:
            # 计算重心移动距离
            total_distance = 0
            distances = []
            
            for i in range(1, len(df)):
                prev_row = df.iloc[i-1]
                curr_row = df.iloc[i]
                
                # 计算两点间距离（简化的欧几里得距离）
                distance = math.sqrt(
                    (curr_row['Center_Longitude'] - prev_row['Center_Longitude'])**2 + 
                    (curr_row['Center_Latitude'] - prev_row['Center_Latitude'])**2
                )
                distances.append(distance)
                total_distance += distance
            
            # 椭圆面积变化
            ellipse_areas = [ellipse.area for ellipse in ellipses_gdf['geometry']]
            
            # 完成所有处理
            monitor.step("全部处理完成")
            
            # 生成报告
            performance_summary = monitor.get_summary()
            
            report = f"""
标准差椭圆矢量生成报告
================================

处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
日志文件: {log_file}

配置信息:
- 椭圆精度: {config['ellipse_precision']} 个边界点
- 坐标系: {config['coordinate_system']}
- 输出编码: {config['output_encoding']}
- 进度显示间隔: {config['progress_interval']}
- 数据验证: {'启用' if config['enable_validation'] else '禁用'}

数据概况:
- 处理年份: {df['Year'].min()} - {df['Year'].max()}
- 总年份数: {len(df)}
- 成功生成重心点: {len(points_gdf)}
- 成功生成椭圆: {len(ellipses_gdf)}

重心点统计:
- 经度范围: {df['Center_Longitude'].min():.6f}° - {df['Center_Longitude'].max():.6f}°
- 纬度范围: {df['Center_Latitude'].min():.6f}° - {df['Center_Latitude'].max():.6f}°
- 总移动距离: {total_distance:.6f}°
- 平均年移动距离: {total_distance/(len(df)-1):.6f}°
- 轨迹线长度: {trajectory_line.length:.6f}°

椭圆参数统计:
- 旋转角度范围: {df['Rotation_Angle_Degrees'].min():.2f}° - {df['Rotation_Angle_Degrees'].max():.2f}°
- 长半轴范围: {df['Semi_Major_Axis'].min():.6f} - {df['Semi_Major_Axis'].max():.6f}
- 短半轴范围: {df['Semi_Minor_Axis'].min():.6f} - {df['Semi_Minor_Axis'].max():.6f}
- 椭圆面积范围: {min(ellipse_areas):.6f} - {max(ellipse_areas):.6f}

输出文件:
- 重心点矢量: {points_output}
- 重心轨迹线: {line_output}
- 标准差椭圆: {ellipses_output}

{performance_summary}

处理完成！
"""
            
            # 保存报告
            report_file = f"矢量生成报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            
            logging.info(f"统计报告已保存: {report_file}")
            print(report)
            print(f"\n详细报告已保存: {report_file}")
            
            print("\n=== 矢量生成完成 ===")
            print(f"共生成了 {len(points_gdf)} 个重心点")
            print(f"生成了 1 条轨迹线")
            print(f"生成了 {len(ellipses_gdf)} 个标准差椭圆")
            
            logging.info("矢量生成任务完成")
            return True
            
        except Exception as e:
            logging.error(f"生成统计报告失败: {e}")
            print(f"错误：生成统计报告失败 - {e}")
            return False
            
    except Exception as e:
        logging.error(f"主函数执行失败: {e}")
        print(f"错误：程序执行失败 - {e}")
        return False

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n程序执行成功！")
        else:
            print("\n程序执行失败，请检查错误信息。")
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"\n程序发生未预期的错误: {e}")
        logging.error(f"程序发生未预期的错误: {e}")