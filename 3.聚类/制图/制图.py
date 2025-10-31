import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

def generate_cluster_plots(csv_path: str, cluster_column: str, output_dir: str = 'cluster_plots'):
    """
    读取CSV文件，并为每个特征列生成一个组合了箱线图、散点图和密度图的图表。

    Args:
        csv_path (str): CSV数据文件的路径。
        cluster_column (str): 指定聚类标签所在的列名。
        output_dir (str): 保存生成图表的目录。
    """
    # --- 1. 加载数据 ---
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"错误：找不到文件 '{csv_path}'。请确保文件路径正确。")
        return

    # --- 2. 创建输出目录 ---
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建目录：'{output_dir}'")

    # --- 3. 识别特征列 ---
    # 假设第一列是ID列，最后一列是聚类标签列，需要从绘图范围中排除
    # 您可以根据需要修改这里的逻辑
    feature_columns = df.columns[1:-1] 
    
    # 确保聚类列的数据是字符串类型，以便seaborn将其作为分类处理
    df[cluster_column] = df[cluster_column].astype(str)
    
    # 获取排序后的聚类名称
    cluster_order = sorted(df[cluster_column].unique())

    print(f"找到 {len(feature_columns)} 个特征列，将为每个特征生成图表...")

    # --- 4. 为每个特征生成并保存图表 ---
    for feature in feature_columns:
        print(f"正在为特征 '{feature}' 生成图表...")
        
        # 创建一个新的图表
        plt.figure(figsize=(12, 8))
        
        # 设置绘图风格
        sns.set(style="whitegrid")

        # --- 核心绘图部分 ---
        # 使用 seaborn 创建一个“雨云图”(Raincloud plot) 的变体
        
        # a. 绘制小提琴图作为背景的密度曲线
        ax = sns.violinplot(
            data=df, 
            x=cluster_column, 
            y=feature, 
            order=cluster_order,
            inner=None, # 不显示小提琴内部的线条
            color="lightgray" # 设置为中性色
        )

        # b. 在小提琴图上叠加散点图，显示数据点的分布
        sns.stripplot(
            data=df, 
            x=cluster_column, 
            y=feature, 
            order=cluster_order,
            jitter=True, # 添加一些抖动以避免点重叠
            alpha=0.5,   # 设置透明度
            size=3       # 设置点的大小
        )

        # c. 在最上层叠加箱线图，清晰地显示中位数和四分位数
        # 为了不与散点图完全重叠，可以设置较小的宽度并调整透明度
        sns.boxplot(
            data=df, 
            x=cluster_column, 
            y=feature, 
            order=cluster_order,
            width=0.15,
            showfliers=False, # 不显示异常值，因为散点图已显示所有点
            boxprops={'facecolor':'None', "zorder":10}, # 设置箱体样式
            whiskerprops={'color':'black', "zorder":10},
            capprops={'color':'black', "zorder":10},
            medianprops={'color':'red', "zorder":10} # 突出中位数
        )
        
        # --- 5. 美化图表 ---
        plt.title(f'Distribution of "{feature}" across Clusters', fontsize=16)
        plt.xlabel("Cluster Label", fontsize=12)
        plt.ylabel(feature, fontsize=12)
        
        # 调整布局以确保所有元素都可见
        plt.tight_layout()

        # --- 6. 保存图表 ---
        # 清理特征名称中的特殊字符，使其适合作为文件名
        safe_feature_name = "".join([c if c.isalnum() else "_" for c in feature])
        output_filename = os.path.join(output_dir, f"{safe_feature_name}_distribution.png")
        plt.savefig(output_filename, dpi=300)
        
        # 关闭当前图表，以免在下一次循环中重叠
        plt.close()

    print(f"\n处理完成！所有图表已保存到 '{output_dir}' 目录中。")


# --- 如何使用这个函数 ---
if __name__ == '__main__':
    # 假设您的CSV文件名为 "your_data.csv"
    # 假设您的聚类标签列名为 "Cluster_Label"
    # 将会创建一个名为 "cluster_plots" 的文件夹来存放图片
    
    CSV_PATH=r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\results\results_20250810_201942\表格数据\聚类特征数据表.csv"
    
    # 运行主函数
    generate_cluster_plots(csv_path=CSV_PATH, cluster_column='Cluster_Label')