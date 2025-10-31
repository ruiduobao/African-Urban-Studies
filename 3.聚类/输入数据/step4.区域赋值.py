# step4.区域赋值.py
# 目的：将LEI统计结果与城市国家对照表和国家区域对照表进行合并，
# 为每个城市的LEI统计结果添加国家和区域信息，形成完整的分析表格

import pandas as pd
import os
from pathlib import Path
from tqdm import tqdm
import logging

def setup_logging(output_dir):
    """设置日志记录"""
    log_file = os.path.join(output_dir, 'region_assignment_log.txt')  # 创建日志文件路径
    logging.basicConfig(
        level=logging.INFO,  # 设置日志级别为INFO
        format='%(asctime)s - %(levelname)s - %(message)s',  # 设置日志格式：时间-级别-消息
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),  # 文件处理器，保存到日志文件
            logging.StreamHandler()  # 控制台处理器，同时在控制台显示
        ]
    )
    return logging.getLogger(__name__)  # 返回日志记录器对象

def load_data(data_dir):
    """加载所有需要的数据文件"""
    logger = logging.getLogger(__name__)  # 获取日志记录器
    
    # 定义文件路径
    lei_file = os.path.join(data_dir, 'LEI统计结果.csv')  # LEI统计结果文件路径
    city_country_file = os.path.join(data_dir, '城市国家对照表.csv')  # 城市国家对照表文件路径
    country_region_file = os.path.join(data_dir, '国家和区域对照表.csv')  # 国家区域对照表文件路径
    
    logger.info(f"开始加载数据文件...")  # 记录开始加载数据的信息
    
    try:
        # 加载LEI统计结果
        logger.info(f"加载LEI统计结果: {lei_file}")  # 记录正在加载LEI统计结果
        lei_df = pd.read_csv(lei_file)  # 读取LEI统计结果CSV文件
        logger.info(f"LEI统计结果加载完成，共{len(lei_df)}行数据")  # 记录LEI数据行数
        
        # 加载城市国家对照表
        logger.info(f"加载城市国家对照表: {city_country_file}")  # 记录正在加载城市国家对照表
        city_country_df = pd.read_csv(city_country_file)  # 读取城市国家对照表CSV文件
        logger.info(f"城市国家对照表加载完成，共{len(city_country_df)}行数据")  # 记录城市国家数据行数
        
        # 加载国家区域对照表
        logger.info(f"加载国家区域对照表: {country_region_file}")  # 记录正在加载国家区域对照表
        country_region_df = pd.read_csv(country_region_file, keep_default_na=False)  # 读取国家区域对照表CSV文件
        logger.info(f"国家区域对照表加载完成，共{len(country_region_df)}行数据")  # 记录国家区域数据行数
        
        return lei_df, city_country_df, country_region_df  # 返回三个DataFrame对象
        
    except FileNotFoundError as e:  # 捕获文件未找到异常
        logger.error(f"文件未找到: {e}")  # 记录错误信息
        raise  # 重新抛出异常
    except Exception as e:  # 捕获其他异常
        logger.error(f"加载数据时发生错误: {e}")  # 记录错误信息
        raise  # 重新抛出异常

def merge_data(lei_df, city_country_df, country_region_df):
    """合并数据表格"""
    logger = logging.getLogger(__name__)  # 获取日志记录器
    
    logger.info("开始数据合并过程...")  # 记录开始合并数据
    
    # 第一步：LEI统计结果与城市国家对照表合并
    # 通过city_id与old_fid进行匹配
    logger.info("第一步：LEI统计结果与城市国家对照表合并")  # 记录第一步合并信息
    merged_step1 = pd.merge(
        lei_df,  # 左表：LEI统计结果
        city_country_df[['old_fid', 'COUNTRY_ISO', 'COUNTRY']],  # 右表：城市国家对照表的指定列
        left_on='city_id',  # 左表连接键：city_id
        right_on='old_fid',  # 右表连接键：old_fid
        how='left'  # 左连接：保留LEI统计结果中的所有记录
    )
    
    # 统计匹配情况
    matched_count = merged_step1['COUNTRY_ISO'].notna().sum()  # 计算成功匹配的记录数
    total_count = len(merged_step1)  # 总记录数
    logger.info(f"第一步合并完成：{matched_count}/{total_count} 条记录成功匹配到国家信息")  # 记录匹配统计
    
    # 第二步：与国家区域对照表合并
    # 通过COUNTRY_ISO与GID_0进行匹配
    logger.info("第二步：与国家区域对照表合并")  # 记录第二步合并信息
    final_merged = pd.merge(
        merged_step1,  # 左表：第一步合并结果
        country_region_df[['GID_0', 'Region']],  # 右表：国家区域对照表的指定列
        left_on='COUNTRY_ISO',  # 左表连接键：COUNTRY_ISO
        right_on='GID_0',  # 右表连接键：GID_0
        how='left'  # 左连接：保留所有记录
    )
    
    # 统计最终匹配情况
    final_matched_count = final_merged['Region'].notna().sum()  # 计算最终成功匹配的记录数
    logger.info(f"第二步合并完成：{final_matched_count}/{total_count} 条记录成功匹配到区域信息")  # 记录最终匹配统计
    
    # 清理数据：删除不需要的列
    final_merged = final_merged.drop(['old_fid', 'GID_0'], axis=1)  # 删除中间连接用的列
    
    # 重新排列列的顺序
    column_order = ['city_id', 'period', 'growth_type', 'COUNTRY_ISO', 'COUNTRY', 'Region']  # 定义列的顺序
    final_merged = final_merged[column_order]  # 按指定顺序重新排列列
    
    logger.info(f"数据合并完成，最终结果包含{len(final_merged)}行，{len(final_merged.columns)}列")  # 记录最终结果统计
    
    return final_merged  # 返回合并后的DataFrame

def analyze_missing_data(merged_df):
    """分析缺失数据情况"""
    logger = logging.getLogger(__name__)  # 获取日志记录器
    
    logger.info("开始分析缺失数据情况...")  # 记录开始分析缺失数据
    
    # 统计各列的缺失情况
    missing_stats = merged_df.isnull().sum()  # 计算每列的缺失值数量
    total_rows = len(merged_df)  # 总行数
    
    logger.info("缺失数据统计：")  # 记录缺失数据统计标题
    for column, missing_count in missing_stats.items():  # 遍历每列的缺失统计
        if missing_count > 0:  # 如果有缺失值
            missing_pct = (missing_count / total_rows) * 100  # 计算缺失百分比
            logger.info(f"  {column}: {missing_count} 条记录缺失 ({missing_pct:.2f}%)")  # 记录缺失信息
    
    # 分析缺失国家信息的城市ID
    missing_country = merged_df[merged_df['COUNTRY_ISO'].isna()]['city_id'].unique()  # 获取缺失国家信息的城市ID
    if len(missing_country) > 0:  # 如果有缺失国家信息的城市
        logger.warning(f"以下城市ID缺失国家信息: {missing_country[:20]}...")  # 记录前20个缺失国家信息的城市ID
    
    # 分析缺失区域信息的国家
    missing_region = merged_df[merged_df['Region'].isna() & merged_df['COUNTRY_ISO'].notna()]['COUNTRY_ISO'].unique()  # 获取缺失区域信息但有国家信息的国家代码
    if len(missing_region) > 0:  # 如果有缺失区域信息的国家
        logger.warning(f"以下国家代码缺失区域信息: {missing_region}")  # 记录缺失区域信息的国家代码

def save_results(merged_df, output_dir):
    """保存结果到文件"""
    logger = logging.getLogger(__name__)  # 获取日志记录器
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)  # 创建输出目录（如果不存在）
    
    # 保存完整结果
    output_file = os.path.join(output_dir, 'LEI统计结果_含区域信息.csv')  # 定义输出文件路径
    merged_df.to_csv(output_file, index=False, encoding='utf-8-sig')  # 保存为CSV文件，使用UTF-8-BOM编码
    logger.info(f"完整结果已保存到: {output_file}")  # 记录保存信息
    
    # 保存仅包含完整信息的记录
    complete_data = merged_df.dropna()  # 删除包含缺失值的行
    if len(complete_data) > 0:  # 如果有完整数据
        complete_file = os.path.join(output_dir, 'LEI统计结果_完整信息.csv')  # 定义完整信息文件路径
        complete_data.to_csv(complete_file, index=False, encoding='utf-8-sig')  # 保存完整信息
        logger.info(f"完整信息记录已保存到: {complete_file} (共{len(complete_data)}条记录)")  # 记录完整信息保存情况
    
    # 生成统计摘要
    summary_file = os.path.join(output_dir, '数据统计摘要.txt')  # 定义统计摘要文件路径
    with open(summary_file, 'w', encoding='utf-8') as f:  # 打开摘要文件进行写入
        f.write("LEI统计结果区域赋值 - 数据统计摘要\n")  # 写入标题
        f.write("=" * 50 + "\n\n")  # 写入分隔线
        
        f.write(f"总记录数: {len(merged_df)}\n")  # 写入总记录数
        f.write(f"完整记录数: {len(complete_data)}\n")  # 写入完整记录数
        f.write(f"完整率: {len(complete_data)/len(merged_df)*100:.2f}%\n\n")  # 写入完整率
        
        # 按区域统计
        f.write("按区域统计:\n")  # 写入区域统计标题
        region_stats = merged_df['Region'].value_counts()  # 计算各区域的记录数
        for region, count in region_stats.items():  # 遍历区域统计
            f.write(f"  {region}: {count} 条记录\n")  # 写入各区域记录数
        
        # 按增长类型统计
        f.write("\n按增长类型统计:\n")  # 写入增长类型统计标题
        growth_stats = merged_df['growth_type'].value_counts()  # 计算各增长类型的记录数
        for growth_type, count in growth_stats.items():  # 遍历增长类型统计
            f.write(f"  {growth_type}: {count} 条记录\n")  # 写入各增长类型记录数
    
    logger.info(f"统计摘要已保存到: {summary_file}")  # 记录统计摘要保存信息

def main():
    """主函数"""
    # 定义路径
    data_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\给各个城市汇总所在区域"  # 数据目录路径
    output_dir = data_dir  # 输出目录与数据目录相同
    
    # 设置日志
    logger = setup_logging(output_dir)  # 设置日志记录
    logger.info("开始执行LEI统计结果区域赋值程序")  # 记录程序开始执行
    
    try:
        # 加载数据
        lei_df, city_country_df, country_region_df = load_data(data_dir)  # 加载所有数据文件
        
        # 合并数据
        merged_df = merge_data(lei_df, city_country_df, country_region_df)  # 合并数据表格
        
        # 分析缺失数据
        analyze_missing_data(merged_df)  # 分析缺失数据情况
        
        # 保存结果
        save_results(merged_df, output_dir)  # 保存结果到文件
        
        logger.info("LEI统计结果区域赋值程序执行完成！")  # 记录程序执行完成
        
    except Exception as e:  # 捕获所有异常
        logger.error(f"程序执行过程中发生错误: {e}")  # 记录错误信息
        raise  # 重新抛出异常

if __name__ == "__main__":
    main()  # 执行主函数