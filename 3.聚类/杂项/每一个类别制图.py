import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

def create_professional_boxplot():
    """
    根据预先计算的统计数据，生成符合学术期刊标准的专业箱线图。
    该函数会读取 'cluster_characteristics_statistics.csv' 文件，
    并保存一张名为 'professional_indicators_boxplot.png' 的图片。
    """
    # --- 1. 样式与数据加载 ---
    
    # 设置一个专业的绘图风格
    mpl.style.use('seaborn-v0_8-whitegrid')
    mpl.rcParams['font.family'] = 'sans-serif' # 使用通用的无衬线字体

    # 加载您上传的CSV数据
    try:
        df = pd.read_csv('cluster_characteristics_statistics.csv')
    except FileNotFoundError:
        print("错误：未在当前目录下找到 'cluster_characteristics_statistics.csv' 文件。")
        print("请确保代码文件和CSV文件在同一个文件夹中。")
        return

    # --- 2. 指标与颜色定义 ---

    # 定义我们选定的6个核心指标（英文用于图表标题，中文用于匹配CSV中的列）
    indicators = {
        'Spatial Compactness Index': '空间紧凑度指数',
        'Impervious Surface Ratio': '不透水面比例',
        'Edge Expansion Ratio': 'Lei Edge Expansion Dominant Ratio',
        'Infilling Ratio': 'Lei Infilling Dominant Ratio',
        'Expansion Years': '扩张年数',
        'Total Expansion (Log)': '总扩张量(对数)'
    }

    # 定义与您地图图例一致的颜色
    # 聚类3 (数据中ID为0) = 紫色
    # 聚类1 (数据中ID为1) = 绿色
    # 聚类2 (数据中ID为2) = 蓝色
    colors = ['#9400D3', '#32CD32', '#1E90FF'] # 紫色, 亮绿, 道奇蓝

    # --- 3. 绘图准备 ---

    # 创建一个2x3的图纸
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=150)
    axes = axes.flatten()

    # --- 4. 循环绘图 ---

    # 遍历每个指标，绘制一个子图
    for i, (title_en, title_cn) in enumerate(indicators.items()):
        ax = axes[i]
        stats_to_plot = []
        
        # 定义绘图顺序：聚类3, 1, 2 (对应数据中的ID 0, 1, 2)
        cluster_ids_to_plot = [0, 1, 2]
        
        for cluster_id in cluster_ids_to_plot:
            # 筛选出当前指标和当前聚类的数据
            subset = df[(df['Feature_Name'] == title_cn) & (df['Cluster_ID'] == cluster_id)]
            
            if not subset.empty:
                stats = subset.iloc[0]
                
                # --- 核心逻辑：计算1.5倍IQR晶须位置 ---
                q1 = stats['Q25']
                q3 = stats['Q75']
                iqr = q3 - q1
                
                # 根据1.5*IQR规则计算晶须的理论边界
                lower_whisker_limit = q1 - 1.5 * iqr
                upper_whisker_limit = q3 + 1.5 * iqr
                
                # 最终的晶须位置不能超过数据的实际最小值和最大值
                whislo = max(stats['Min'], lower_whisker_limit)
                whishi = min(stats['Max'], upper_whisker_limit)

                # 准备好传递给绘图函数的数据结构
                stats_to_plot.append({
                    'label': f'Cluster {cluster_id}',
                    'med': stats['Median'],
                    'q1': q1,
                    'q3': q3,
                    'whislo': whislo,
                    'whishi': whishi,
                    'fliers': [] # 我们没有离群点的具体数据，所以留空
                })
        
        # 使用准备好的统计数据绘制箱线图
        if stats_to_plot:
            bp = ax.bxp(stats_to_plot, patch_artist=True, showfliers=False)
            
            # --- 5. 图表美化 ---
            
            # 为箱体、中位数、晶须等元素设置样式
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.8)
                patch.set_edgecolor('black')
                patch.set_linewidth(1)

            for median in bp['medians']:
                median.set_color('white')
                median.set_linewidth(2)
                
            for whisker in bp['whiskers']:
                whisker.set(color='black', linewidth=1.5, linestyle='-')
                
            for cap in bp['caps']:
                cap.set(color='black', linewidth=1.5)

        # 设置子图的标题和标签
        ax.set_title(title_en, fontsize=16, fontweight='bold', pad=15)
        ax.set_xticklabels(['Cluster 3\n(Infill)', 'Cluster 1\n(Compact)', 'Cluster 2\n(Sprawl)'], fontsize=12)
        ax.tick_params(axis='y', labelsize=11)
        ax.grid(True, which='major', linestyle='--', linewidth='0.5', color='gray')

    # --- 6. 整体布局与保存 ---

    # 调整整体布局，防止标题重叠
    plt.tight_layout(pad=3.0)
    fig.suptitle('Statistical Characteristics of Urban Expansion Clusters', fontsize=20, fontweight='bold')
    plt.subplots_adjust(top=0.90) # 为总标题留出空间

    # 保存图表到文件
    output_filename = 'professional_indicators_boxplot.png'
    plt.savefig(output_filename)
    print(f"图表已成功保存为 '{output_filename}'")

# --- 运行主函数 ---
if __name__ == '__main__':
    create_professional_boxplot()
