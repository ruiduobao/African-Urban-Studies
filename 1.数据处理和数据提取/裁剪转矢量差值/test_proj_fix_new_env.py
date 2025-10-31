# -*- coding: utf-8 -*-
"""
目的：在新环境中测试PROJ和GDAL环境是否正常工作
功能：验证新环境中的PROJ配置是否能正常处理坐标系
作者：锐多宝 (ruiduobao)
日期：2025-07-19
"""

import os
import sys
import warnings
from pathlib import Path

# 首先设置正确的PROJ_LIB环境变量
# 获取conda环境路径
conda_env_path = Path(sys.executable).parent  # F:\anaconda\envs\gisa_processing
proj_lib_path = conda_env_path / "Library" / "share" / "proj"

print(f"当前Python路径: {sys.executable}")
print(f"Conda环境路径: {conda_env_path}")
print(f"PROJ库路径: {proj_lib_path}")
print(f"PROJ库路径是否存在: {proj_lib_path.exists()}")

# 设置正确的PROJ_LIB环境变量
if proj_lib_path.exists():
    os.environ['PROJ_LIB'] = str(proj_lib_path)
    print(f"✓ 设置PROJ_LIB为: {proj_lib_path}")
    
    # 检查proj.db文件是否存在
    proj_db_path = proj_lib_path / "proj.db"
    if proj_db_path.exists():
        print(f"✓ 找到proj.db文件: {proj_db_path}")
        print(f"  文件大小: {proj_db_path.stat().st_size / 1024 / 1024:.1f} MB")
    else:
        print(f"✗ proj.db文件不存在: {proj_db_path}")
else:
    print(f"✗ PROJ库路径不存在: {proj_lib_path}")
    # 尝试其他可能的路径
    alt_paths = [
        conda_env_path / "share" / "proj",
        conda_env_path / "Library" / "share",
    ]
    for alt_path in alt_paths:
        if alt_path.exists():
            os.environ['PROJ_LIB'] = str(alt_path)
            print(f"✓ 找到替代PROJ路径: {alt_path}")
            break
    else:
        print("✗ 未找到有效的PROJ路径")

# 应用警告过滤设置
warnings.filterwarnings('ignore', category=UserWarning, module='rasterio')
warnings.filterwarnings('ignore', message='.*PROJ.*')
warnings.filterwarnings('ignore', message='.*proj_create_from_database.*')
warnings.filterwarnings('ignore', message='.*Cannot find proj.db.*')

try:
    import rasterio
    import rasterio.crs as crs
    print("✓ rasterio导入成功")
except ImportError as e:
    print(f"✗ rasterio导入失败: {e}")
    sys.exit(1)

def test_proj_environment():
    """
    测试PROJ环境配置
    """
    print("\n=== PROJ环境测试 ===")
    
    # 检查当前PROJ_LIB环境变量
    proj_lib = os.environ.get('PROJ_LIB', '')
    print(f"当前PROJ_LIB环境变量: {proj_lib}")
    
    # 测试基本CRS创建
    try:
        wgs84 = crs.CRS.from_epsg(4326)
        print(f"✓ WGS84 CRS创建成功: {wgs84.to_string()[:50]}...")
    except Exception as e:
        print(f"✗ WGS84 CRS创建失败: {e}")
        return False
    
    # 测试非洲阿尔伯斯投影（与数据文件相同的投影）
    try:
        africa_albers_wkt = '''
        PROJCS["Africa_Albers_Equal_Area_Conic",
            GEOGCS["WGS 84",
                DATUM["World Geodetic System 1984",
                    SPHEROID["WGS 84",6378137,298.257223563]],
                PRIMEM["Greenwich",0],
                UNIT["degree",0.0174532925199433]],
            PROJECTION["Albers_Conic_Equal_Area"],
            PARAMETER["latitude_of_center",0],
            PARAMETER["longitude_of_center",25],
            PARAMETER["standard_parallel_1",20],
            PARAMETER["standard_parallel_2",-23],
            PARAMETER["false_easting",0],
            PARAMETER["false_northing",0],
            UNIT["metre",1]]
        '''
        africa_crs = crs.CRS.from_wkt(africa_albers_wkt)
        print(f"✓ 非洲阿尔伯斯投影CRS创建成功")
    except Exception as e:
        print(f"✗ 非洲阿尔伯斯投影CRS创建失败: {e}")
        return False
    
    return True

def test_sample_file():
    """
    测试读取示例GISA文件（如果存在）
    """
    print("\n=== 文件读取测试 ===")
    
    # 测试文件路径
    input_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲")
    
    if not input_dir.exists():
        print(f"✗ 输入目录不存在: {input_dir}")
        return False
    
    # 查找第一个可用的GISA文件
    gisa_files = list(input_dir.glob("GISA_Africa_*_binary.tif"))
    
    if not gisa_files:
        print(f"✗ 在 {input_dir} 中未找到GISA文件")
        return False
    
    test_file = gisa_files[0]
    print(f"测试文件: {test_file.name}")
    
    try:
        with rasterio.open(test_file) as src:
            print(f"✓ 文件打开成功")
            print(f"  文件尺寸: {src.width} x {src.height}")
            print(f"  数据类型: {src.dtypes[0]}")
            print(f"  坐标系: {str(src.crs)[:100]}...")
            
            # 测试读取小块数据
            sample_data = src.read(1, window=rasterio.windows.Window(0, 0, 100, 100))
            print(f"  样本数据形状: {sample_data.shape}")
            print(f"  样本数据范围: {sample_data.min()} - {sample_data.max()}")
            
    except Exception as e:
        print(f"✗ 文件读取失败: {e}")
        return False
    
    return True

def main():
    """
    主测试函数
    """
    print("新环境PROJ和GDAL环境测试")
    print("=" * 50)
    
    # 显示Python和库版本信息
    print(f"Python版本: {sys.version}")
    print(f"rasterio版本: {rasterio.__version__}")
    
    # 运行测试
    proj_ok = test_proj_environment()
    file_ok = test_sample_file()
    
    print("\n=== 测试总结 ===")
    if proj_ok and file_ok:
        print("✓ 所有测试通过！新环境PROJ配置正常。")
        print("  现在可以安全运行主处理脚本。")
        return True
    elif proj_ok:
        print("✓ PROJ环境正常，但文件访问有问题。")
        print("  请检查输入文件路径和文件是否存在。")
        return False
    else:
        print("✗ PROJ环境仍存在问题。")
        print("  可能需要手动设置PROJ数据路径。")
        return False

if __name__ == "__main__":
    success = main()
    print("\n测试完成。")
    if success:
        print("\n🎉 新环境配置成功！可以开始处理GISA数据了。")
    else:
        print("\n❌ 环境配置仍有问题，需要进一步调试。")