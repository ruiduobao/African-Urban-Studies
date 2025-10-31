import time
from pathlib import Path
import rasterio
import numpy as np
import pandas as pd
from tqdm import tqdm
from pyproj import Transformer
import re
import math
import gc  # 垃圾回收

# --- 1. 设置与准备 ---

# 定义输入和输出路径
INPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲\第二批")
OUTPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\GISA重心计算")
OUTPUT_CSV = OUTPUT_DIR / "impervious_surface_standard_ellipse_second.csv"
LOG_FILE = OUTPUT_DIR / "standard_ellipse_calculation_log_second.txt"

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

def calculate_standard_ellipse(lons, lats, weights=None):
    """
    计算标准差椭圆的参数
    
    参数:
    lons: 经度数组
    lats: 纬度数组  
    weights: 权重数组，如果为None则所有点权重相等
    
    返回:
    dict: 包含椭圆参数的字典
        - center_lon: 椭圆中心经度
        - center_lat: 椭圆中心纬度
        - rotation_angle: 旋转角度（度）
        - semi_major_axis: 长半轴长度
        - semi_minor_axis: 短半轴长度
    """
    
    # 转换为numpy数组
    lons = np.array(lons)
    lats = np.array(lats)
    n = len(lons)
    
    # 如果没有提供权重，则所有点权重相等
    if weights is None:
        weights = np.ones(n)
    else:
        weights = np.array(weights)
    
    # --- 1. 计算加权平均中心（重心） ---
    total_weight = np.sum(weights)
    center_lon = np.sum(weights * lons) / total_weight  # X̄
    center_lat = np.sum(weights * lats) / total_weight  # Ȳ
    
    # --- 2. 计算每个点相对于重心的坐标偏差 ---
    x_tilde = lons - center_lon  # x̃i
    y_tilde = lats - center_lat  # ỹi
    
    # --- 3. 计算椭圆的旋转角度 θ ---
    # 计算公式中的各个组成部分
    sum_wi2_xi_yi = np.sum(weights**2 * x_tilde * y_tilde)  # ∑Wi²x̃iỹi
    sum_wi2_xi2 = np.sum(weights**2 * x_tilde**2)  # ∑Wi²x̃i²
    sum_wi2_yi2 = np.sum(weights**2 * y_tilde**2)  # ∑Wi²ỹi²
    
    # 计算分子和分母
    numerator = 2 * sum_wi2_xi_yi
    denominator_part1 = sum_wi2_xi2 - sum_wi2_yi2
    denominator_part2 = math.sqrt(denominator_part1**2 + 4 * sum_wi2_xi_yi**2)
    denominator = denominator_part1 + denominator_part2
    
    # 计算旋转角度（弧度）
    if abs(denominator) < 1e-10:  # 避免除零错误
        theta_rad = 0
    else:
        theta_rad = math.atan(numerator / denominator)
    
    # 转换为度数
    theta_deg = math.degrees(theta_rad)
    
    # --- 4. 计算椭圆长短半轴的长度 ---
    cos_theta = math.cos(theta_rad)
    sin_theta = math.sin(theta_rad)
    
    # 计算沿x轴的标准差（σx）
    sum_wi2 = np.sum(weights**2)
    sigma_x_squared = np.sum((weights * x_tilde * cos_theta - weights * y_tilde * sin_theta)**2) / sum_wi2
    sigma_x = math.sqrt(sigma_x_squared)
    
    # 计算沿y轴的标准差（σy）
    sigma_y_squared = np.sum((weights * x_tilde * sin_theta + weights * y_tilde * cos_theta)**2) / sum_wi2
    sigma_y = math.sqrt(sigma_y_squared)
    
    # 确定长半轴和短半轴
    semi_major_axis = max(sigma_x, sigma_y)
    semi_minor_axis = min(sigma_x, sigma_y)
    
    return {
        'center_lon': center_lon,
        'center_lat': center_lat,
        'rotation_angle': theta_deg,
        'semi_major_axis': semi_major_axis,
        'semi_minor_axis': semi_minor_axis
    }

def calculate_standard_ellipses():
    """
    主函数，用于计算一系列年度不透水面栅格的标准差椭圆。
    每计算完一年的数据就立即保存到CSV文件中。
    自动检测输入目录中存在的年份数据文件进行处理。
    """
    print("--- 开始计算年度不透水面标准差椭圆 ---")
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
        log.write(f"标准差椭圆计算开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log.write(f"输入目录: {INPUT_DIR}\n")
        log.write(f"检测到的年份数据: {years_to_process}\n")
        log.write(f"共计 {len(years_to_process)} 个年份需要处理\n\n")
    
    # 用于存储所有年份的最终结果
    all_results = []

    # --- 2. 主循环 ---
    for i, year in enumerate(tqdm(years_to_process, desc="处理年份进度")):
        year_start_time = time.time()
        try:
            # --- 3. 年度栅格处理 ---
            raster_path = INPUT_DIR / f"GISA_Africa_{year}_binary.tif"
            if not raster_path.exists():
                print(f"警告: 未找到 {year} 年的栅格文件，已跳过。")
                continue
            
            print(f"\n[{i+1}/{len(years_to_process)}] 处理 {year} 年栅格...")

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
                
                # 存储所有不透水面像素的坐标
                all_lons = []
                all_lats = []
                
                if estimated_size_gb > 10:  # 如果超过10GB，使用分块处理
                    print(f"数据量较大 ({estimated_size_gb:.1f} GB)，使用分块处理...")
                    
                    # 分块处理大型栅格 - 优化版本，减少内存使用
                    block_size = 5000  # 减小块大小以减少内存使用
                    total_blocks = ((height + block_size - 1) // block_size) * ((width + block_size - 1) // block_size)
                    processed_blocks = 0
                    
                    # 使用累加方式计算重心，避免存储所有坐标
                    total_lon = 0.0
                    total_lat = 0.0
                    total_pixels = 0
                    
                    for row_start in range(0, height, block_size):
                        for col_start in range(0, width, block_size):
                            processed_blocks += 1
                            if processed_blocks % 100 == 0:  # 每处理100个块显示一次进度
                                progress = (processed_blocks / total_blocks) * 100
                                print(f"  分块处理进度: {progress:.1f}% ({processed_blocks}/{total_blocks})")
                            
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
                            
                            # 累加坐标用于计算重心
                            total_lon += np.sum(lons)
                            total_lat += np.sum(lats)
                            total_pixels += len(lons)
                    
                    # 计算重心坐标
                    if total_pixels == 0:
                        print(f"警告: {year} 年的栅格中没有不透水面像素。")
                        continue
                    
                    center_lon = total_lon / total_pixels
                    center_lat = total_lat / total_pixels
                    
                    # 释放内存
                    gc.collect()
                    
                    # 第二次遍历计算标准差椭圆的所有参数（优化版本：一次遍历完成所有计算）
                    print(f"  第一次遍历完成，找到 {total_pixels:,} 个不透水面像素")
                    print(f"  重心坐标: ({center_lon:.6f}, {center_lat:.6f})")
                    print(f"  开始第二次遍历计算标准差椭圆参数...")
                    
                    # 存储所有坐标偏差用于计算（优化内存使用）
                    all_x_tilde = []
                    all_y_tilde = []
                    processed_blocks = 0
                    
                    # 收集所有坐标偏差
                    for row_start in range(0, height, block_size):
                        for col_start in range(0, width, block_size):
                            processed_blocks += 1
                            if processed_blocks % 100 == 0:
                                progress = (processed_blocks / total_blocks) * 100
                                print(f"  数据收集进度: {progress:.1f}% ({processed_blocks}/{total_blocks})")
                            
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
                            
                            # 计算相对于重心的偏差并存储
                            x_tilde = np.array(lons) - center_lon
                            y_tilde = np.array(lats) - center_lat
                            
                            all_x_tilde.extend(x_tilde.tolist())
                            all_y_tilde.extend(y_tilde.tolist())
                    
                    # 转换为numpy数组进行计算
                    all_x_tilde = np.array(all_x_tilde)
                    all_y_tilde = np.array(all_y_tilde)
                    weights = np.ones(len(all_x_tilde))  # 所有点权重相等
                    
                    print(f"  数据收集完成，开始计算椭圆参数...")
                    
                    # 计算旋转角度所需的参数
                    sum_wi2_xi_yi = np.sum(weights**2 * all_x_tilde * all_y_tilde)
                    sum_wi2_xi2 = np.sum(weights**2 * all_x_tilde**2)
                    sum_wi2_yi2 = np.sum(weights**2 * all_y_tilde**2)
                    
                    # 计算椭圆的旋转角度
                    numerator = 2 * sum_wi2_xi_yi
                    denominator_part1 = sum_wi2_xi2 - sum_wi2_yi2
                    denominator_part2 = math.sqrt(denominator_part1**2 + 4 * sum_wi2_xi_yi**2)
                    denominator = denominator_part1 + denominator_part2
                    
                    if abs(denominator) < 1e-10:
                        theta_rad = 0
                    else:
                        theta_rad = math.atan(numerator / denominator)
                    
                    theta_deg = math.degrees(theta_rad)
                    print(f"  椭圆旋转角度: {theta_deg:.2f}°")
                    
                    # 计算长短半轴
                    cos_theta = math.cos(theta_rad)
                    sin_theta = math.sin(theta_rad)
                    sum_wi2 = total_pixels  # 所有权重都是1
                    
                    # 计算半轴相关的累加值
                    sigma_x_sum = np.sum((weights * all_x_tilde * cos_theta - weights * all_y_tilde * sin_theta)**2)
                    sigma_y_sum = np.sum((weights * all_x_tilde * sin_theta + weights * all_y_tilde * cos_theta)**2)
                    
                    # 计算最终的半轴长度
                    sigma_x = math.sqrt(sigma_x_sum / sum_wi2)
                    sigma_y = math.sqrt(sigma_y_sum / sum_wi2)
                    
                    # 设置椭圆参数
                    ellipse_params = {
                        'center_lon': center_lon,
                        'center_lat': center_lat,
                        'rotation_angle': theta_deg,
                        'semi_major_axis': max(sigma_x, sigma_y),
                        'semi_minor_axis': min(sigma_x, sigma_y)
                    }
                    
                    # 显示计算结果
                    print(f"  长半轴: {ellipse_params['semi_major_axis']:.6f}°")
                    print(f"  短半轴: {ellipse_params['semi_minor_axis']:.6f}°")
                    
                    # 释放内存
                    gc.collect()
                    
                    # 不需要再次调用calculate_standard_ellipse函数
                    all_lons = []  # 清空，因为我们已经直接计算了椭圆参数
                    all_lats = []
                    
                else:
                    # 对于较小的数据，直接处理整个栅格
                    print(f"数据量较小 ({estimated_size_gb:.1f} GB)，直接处理...")
                    array = src.read(1)
                    
                    # 找到所有不透水面像素的坐标
                    impervious_rows, impervious_cols = np.where(array == 1)
                    
                    # 处理空数据情况
                    if len(impervious_rows) == 0:
                        print(f"警告: {year} 年的栅格中没有不透水面像素。")
                        continue
                    
                    # 批量将像素坐标转换为地理坐标 (lon, lat)
                    lons, lats = rasterio.transform.xy(transform, impervious_rows, impervious_cols)
                    
                    # 如果需要坐标转换，转换为WGS84经纬度
                    if need_transform and transformer is not None:
                        lons, lats = transformer.transform(lons, lats)
                    
                    all_lons = list(lons)
                    all_lats = list(lats)
                    
                    print(f"找到 {len(all_lons)} 个不透水面像素")
                    
                    # --- 4. 计算标准差椭圆 ---
                    ellipse_params = calculate_standard_ellipse(all_lons, all_lats)
                
                # 检查是否成功计算了椭圆参数
                if 'ellipse_params' not in locals() or ellipse_params is None:
                    print(f"警告: {year} 年无法计算标准差椭圆参数。")
                    continue
                
                # --- 5. 结果存储 ---
                result = {
                    "Year": year,
                    "Center_Longitude": ellipse_params['center_lon'],
                    "Center_Latitude": ellipse_params['center_lat'],
                    "Rotation_Angle_Degrees": ellipse_params['rotation_angle'],
                    "Semi_Major_Axis": ellipse_params['semi_major_axis'],
                    "Semi_Minor_Axis": ellipse_params['semi_minor_axis']
                }
                all_results.append(result)
                
                # 立即保存当前结果到CSV文件
                temp_df = pd.DataFrame(all_results)
                temp_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
                
                # 记录成功处理的年份到日志
                coord_info = "(已转换为WGS84经纬度)" if need_transform else "(原始WGS84经纬度)"
                year_end_time = time.time()
                year_duration = year_end_time - year_start_time
                
                log_msg = (f"成功处理 {year} 年: 椭圆中心 ({ellipse_params['center_lon']:.6f}, {ellipse_params['center_lat']:.6f}), "
                          f"旋转角度 {ellipse_params['rotation_angle']:.2f}°, "
                          f"长半轴 {ellipse_params['semi_major_axis']:.6f}, "
                          f"短半轴 {ellipse_params['semi_minor_axis']:.6f} {coord_info}, "
                          f"耗时 {year_duration:.2f} 秒\n")
                print(f"✓ {year} 年处理完成: 椭圆中心 ({ellipse_params['center_lon']:.6f}, {ellipse_params['center_lat']:.6f}) {coord_info}, 耗时 {year_duration:.2f} 秒")
                with open(LOG_FILE, 'a', encoding='utf-8') as log:
                    log.write(log_msg)
                
                # 释放内存
                gc.collect()

        except Exception as e:
            year_end_time = time.time()
            year_duration = year_end_time - year_start_time
            error_msg = f"处理 {year} 年时发生错误: {e}, 耗时 {year_duration:.2f} 秒\n"
            print(f"✗ {error_msg.strip()}")
            with open(LOG_FILE, 'a', encoding='utf-8') as log:
                log.write(error_msg)
            
            # 释放内存
            gc.collect()

    # --- 6. 结果输出 ---
    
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
    
    print("\n--- 标准差椭圆计算成功结束 ---")
    print(f"总耗时: {end_time - start_time:.2f} 秒")
    print(f"结果已保存至: {OUTPUT_CSV}")
    print(f"日志文件: {LOG_FILE}")
    
    # 显示结果摘要
    print("\n--- 结果摘要 ---")
    print(f"成功处理了 {len(all_results)} 个年份的数据")
    if len(all_results) > 0:
        print(f"年份范围: {min(result['Year'] for result in all_results)} - {max(result['Year'] for result in all_results)}")
        print(f"输出字段: Year, Center_Longitude, Center_Latitude, Rotation_Angle_Degrees, Semi_Major_Axis, Semi_Minor_Axis")

if __name__ == '__main__':
    calculate_standard_ellipses()