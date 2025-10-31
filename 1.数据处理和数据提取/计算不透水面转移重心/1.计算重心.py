import time
from pathlib import Path
import rasterio
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from tqdm import tqdm
from pyproj import Transformer
import re

# --- 1. 设置与准备 ---

# 定义输入和输出路径
INPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲")
OUTPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\GISA重心计算")
OUTPUT_CSV = OUTPUT_DIR / "impervious_surface_gravity_centers.csv"
LOG_FILE = OUTPUT_DIR / "gravity_center_calculation_log.txt"

def get_available_years():
    """
    自动检测输入目录中存在的年份数据文件，返回可处理的年份列表。
    文件名格式应为: GISA_Africa_{year}_binary.tif
    """
    available_years = []
    
    # 检查输入目录是否存在
    if not INPUT_DIR.exists():
        print(f"警告: 输入目录不存在: {INPUT_DIR}")
        return available_years
    
    # 遍历输入目录中的所有TIF文件
    pattern = re.compile(r'GISA_Africa_(\d{4})_binary\.tif$')
    
    for file_path in INPUT_DIR.glob('*.tif'):
        match = pattern.match(file_path.name)
        if match:
            year = int(match.group(1))
            available_years.append(year)
    
    # 按年份排序
    available_years.sort()
    
    print(f"检测到 {len(available_years)} 个年份的数据文件: {available_years}")
    return available_years

def calculate_gravity_centers():
    """
    主函数，用于计算一系列年度不透水面栅格的重心。
    每计算完一年的数据就立即保存到CSV文件中。
    自动检测输入目录中存在的年份数据文件进行处理。
    """
    print("--- 开始计算年度不透水面重心 ---")
    start_time = time.time()
    
    # 自动获取可处理的年份列表
    years_to_process = get_available_years()
    
    if not years_to_process:
        print("错误: 未找到任何可处理的年份数据文件。")
        return
    
    # 确保输出目录存在
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 初始化日志文件
    with open(LOG_FILE, 'w', encoding='utf-8') as log:
        log.write(f"重心计算开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.write(f"输入目录: {INPUT_DIR}\n")
        log.write(f"检测到的年份数据: {years_to_process}\n")
        log.write(f"共计 {len(years_to_process)} 个年份需要处理\n\n")
    
    # 用于存储所有年份的最终结果
    all_results = []

    # --- 2. 主循环 ---
    for year in tqdm(years_to_process, desc="处理年份进度"):
        try:
            # --- 3. 年度栅格处理 ---
            raster_path = INPUT_DIR / f"GISA_Africa_{year}_binary.tif"
            if not raster_path.exists():
                print(f"警告: 未找到 {year} 年的栅格文件，已跳过。")
                continue

            with rasterio.open(raster_path) as src:
                # 读取数据并获取地理变换参数
                transform = src.transform
                height, width = src.height, src.width
                crs = src.crs
                
                print(f"处理 {year} 年栅格: {width} x {height} 像素")
                print(f"栅格坐标系: {crs}")
                
                # 检查是否需要坐标转换到WGS84经纬度坐标系
                need_transform = False
                transformer = None
                if crs is not None and not crs.is_geographic:
                    # 如果是投影坐标系，需要转换为WGS84经纬度
                    need_transform = True
                    transformer = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
                    print(f"检测到投影坐标系，将转换为WGS84经纬度坐标")
                elif crs is not None and crs.is_geographic and crs.to_epsg() != 4326:
                    # 如果是地理坐标系但不是WGS84，也需要转换
                    need_transform = True
                    transformer = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
                    print(f"检测到非WGS84地理坐标系，将转换为WGS84经纬度坐标")
                else:
                    print(f"已是WGS84经纬度坐标系，无需转换")
                
                # 检查数据大小，如果太大则使用分块处理
                estimated_size_gb = (width * height * 1) / (1024**3)  # 1 byte per pixel
                
                if estimated_size_gb > 10:  # 如果超过10GB，使用分块处理
                    print(f"数据量较大 ({estimated_size_gb:.1f} GB)，使用分块处理...")
                    
                    # 分块处理大型栅格 - 直接计算所有不透水面像素的平均坐标
                    block_size = 10000  # 每个块的大小
                    total_lon = 0  # 所有不透水面像素经度之和
                    total_lat = 0  # 所有不透水面像素纬度之和
                    total_pixels = 0  # 不透水面像素总数
                    
                    for row_start in range(0, height, block_size):
                        for col_start in range(0, width, block_size):
                            # 计算当前块的边界
                            row_end = min(row_start + block_size, height)
                            col_end = min(col_start + block_size, width)
                            
                            # 读取当前块
                            window = rasterio.windows.Window(col_start, row_start, 
                                                            col_end - col_start, row_end - row_start)
                            block_array = src.read(1, window=window)
                            
                            # 跳过空块
                            if not np.any(block_array):
                                continue
                            
                            # 找到当前块中所有不透水面像素的坐标
                            impervious_rows, impervious_cols = np.where(block_array == 1)
                            
                            if len(impervious_rows) == 0:
                                continue
                            
                            # 转换为全局像素坐标
                            global_rows = impervious_rows + row_start
                            global_cols = impervious_cols + col_start
                            
                            # 批量转换为地理坐标
                            lons, lats = rasterio.transform.xy(transform, global_rows, global_cols)
                            
                            # 如果需要坐标转换，转换为WGS84经纬度
                            if need_transform and transformer is not None:
                                lons, lats = transformer.transform(lons, lats)
                            
                            # 累加所有不透水面像素的坐标
                            total_lon += np.sum(lons)
                            total_lat += np.sum(lats)
                            total_pixels += len(lons)
                    
                    # 计算最终的算术平均重心
                    if total_pixels == 0:
                        print(f"警告: {year} 年的栅格中没有不透水面像素。")
                        continue
                    
                    mean_lon = total_lon / total_pixels
                    mean_lat = total_lat / total_pixels
                    
                else:
                    # 对于较小的数据，直接计算所有不透水面像素的平均坐标
                    array = src.read(1)
                    
                    # 找到所有不透水面像素的坐标
                    impervious_rows, impervious_cols = np.where(array == 1)
                    
                    # 处理空数据情况
                    if len(impervious_rows) == 0:
                        print(f"信息: {year} 年的栅格中没有不透水面像素。")
                        continue
                    
                    # --- 4. 直接计算所有不透水面像素的重心 ---
                    
                    # 批量将像素坐标转换为地理坐标 (lon, lat)
                    lons, lats = rasterio.transform.xy(transform, impervious_rows, impervious_cols)
                    
                    # 如果需要坐标转换，转换为WGS84经纬度
                    if need_transform and transformer is not None:
                        lons, lats = transformer.transform(lons, lats)
                    
                    # --- 5. 计算算术平均重心 ---
                    
                    # 直接计算所有不透水面像素坐标的算术平均值
                    mean_lon = np.mean(lons)
                    mean_lat = np.mean(lats)
                
                # --- 7. 结果存储 ---
                result = {
                    "Year": year,
                    "Longitude": mean_lon,
                    "Latitude": mean_lat
                }
                all_results.append(result)
                
                # 立即保存当前结果到CSV文件
                temp_df = pd.DataFrame(all_results)
                temp_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
                
                # 记录成功处理的年份到日志
                coord_info = "(已转换为WGS84经纬度)" if need_transform else "(原始WGS84经纬度)"
                log_msg = f"成功处理 {year} 年: 重心坐标 ({mean_lon:.6f}, {mean_lat:.6f}) {coord_info}\n"
                print(f"✓ {year} 年处理完成: 重心 ({mean_lon:.6f}, {mean_lat:.6f}) {coord_info}")
                with open(LOG_FILE, 'a', encoding='utf-8') as log:
                    log.write(log_msg)

        except Exception as e:
            error_msg = f"处理 {year} 年时发生错误: {e}\n"
            print(f"✗ {error_msg.strip()}")
            with open(LOG_FILE, 'a', encoding='utf-8') as log:
                log.write(error_msg)

    # --- 8. 结果输出 ---
    
    if not all_results:
        print("计算完成，但没有生成任何结果。")
        return

    # 将结果列表转换为Pandas DataFrame
    results_df = pd.DataFrame(all_results)
    
    # 确保输出目录存在
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存为CSV文件
    results_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    
    end_time = time.time()
    
    print("\n--- 计算成功结束 ---")
    print(f"总耗时: {end_time - start_time:.2f} 秒")
    print(f"结果已保存至: {OUTPUT_CSV}")

if __name__ == '__main__':
    calculate_gravity_centers()