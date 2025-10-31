# streamgraph_from_csv.py - 非洲不透水面面积时空变化流图
# 目的：绘制1972-2021年非洲各区域不透水面面积变化的流图
# 作者：锐多宝 (ruiduobao)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ------------ 用户配置 ------------
csv_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\6.制图\非洲各区域面积增长图.csv"   # CSV文件路径
year_col = "year"          # CSV 中表示年份的列名
smooth = False             # 是否对数据进行平滑处理
smooth_window = 3          # 平滑窗口大小
reorder_by_mean = True     # 是否按均值重新排序图层
use_wiggle = True          # 使用wiggle基线，从中心延伸
output_file = "streamgraph_centered_labels.png"  # 输出文件名
dpi = 300                  # 图片分辨率
# -----------------------------------

# 设置Times New Roman字体和更大的字体大小
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 17  # 增大基础字体大小

# 1. 读取CSV数据文件
print("正在读取CSV数据文件...")
try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"错误：找不到文件 '{csv_path}'。请检查文件路径是否正确。")
    exit()
    
print(f"数据形状: {df.shape}")
print(f"列名: {list(df.columns)}")

# 2. 数据清洗：确保年份列存在，转换为整数，设置为索引并按年排序
if year_col not in df.columns:
    raise ValueError(f"CSV文件中未找到名为'{year_col}'的列")
df[year_col] = pd.to_numeric(df[year_col], errors="coerce")  # 转换年份为数值
df = df.dropna(subset=[year_col])  # 删除年份缺失的行
df[year_col] = df[year_col].astype(int)  # 转换为整数
df = df.sort_values(year_col)  # 按年份排序
df = df.set_index(year_col)  # 设置年份为索引
print(f"年份范围: {df.index.min()} - {df.index.max()}")

# 3. 提取数值列（各区域面积数据）
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) == 0:
    raise ValueError("CSV文件中未找到数值列用于绘图")
df_num = df[numeric_cols].fillna(0.0)  # 缺失值填充为0
print(f"区域列: {numeric_cols}")

# 4. 确保所有数值为非负值（面积不能为负）
df_num = df_num.abs()  # 取绝对值确保非负
print("已确保所有面积数据为非负值")

# 5. 可选：对数据进行平滑处理（移动平均）
if smooth:
    print(f"正在进行{smooth_window}年窗口平滑处理...")
    df_num = df_num.rolling(window=smooth_window, center=True, min_periods=1).mean()

# 6. 按用户指定的图例顺序排列：CA, SA, EA, NA, WA
# 用户指定顺序：CA（Central Africa）、SA（Southern Africa）、EA（Eastern Africa）、NA（Northern Africa）、WA（Western Africa）
user_specified_order = ['Central Africa', 'Southern Africa', 'Eastern Africa', 'Northern Africa', 'Western Africa']

# 检查所有指定的列是否存在于数据中
available_cols = [col for col in user_specified_order if col in df_num.columns]
missing_cols = [col for col in user_specified_order if col not in df_num.columns]

if missing_cols:
    print(f"警告：以下列不存在于数据中: {missing_cols}")
    
# 使用用户指定的顺序重新排列数据
df_num = df_num[available_cols]
print(f"用户指定的图例顺序（从上到下）: {available_cols}")
print(f"对应缩写: CA, SA, EA, NA, WA")

# 7. 绘制流图
print("正在绘制流图...")
x = df_num.index.values  # 年份数据
ys = [df_num[col].values for col in df_num.columns]  # 各区域面积数据

# 创建图形
fig, ax = plt.subplots(figsize=(14, 8))

# 绘制堆叠面积图（使用wiggle基线从中心延伸）
print("使用wiggle基线从中心延伸绘制流图...")
stack_plot = ax.stackplot(x, *ys, labels=df_num.columns, baseline='wiggle', alpha=0.85)

# 设置标题和坐标轴标签
ax.set_title('Impervious Surface Area from 1972-2021', fontsize=20, fontweight='bold', pad=20)
ax.set_xlabel('Year', fontsize=16)
ax.set_ylabel('Area (km²)', fontsize=16)

# 设置图例位置在图片内的左上角
legend = ax.legend(loc='upper left', fontsize=14, frameon=True, fancybox=True, shadow=True)

# 添加网格
ax.grid(True, alpha=0.3, linestyle='--')

# 设置坐标轴刻度和X轴范围
ax.tick_params(axis='x', which='major', labelsize=13)
ax.set_xlim(df_num.index.min(), df_num.index.max())

# 移除Y轴刻度标签（数字）
ax.set_yticks([])
ax.yaxis.set_ticks_position('none')

# 8. 【修改】在每个图层的中央标注区域的最终面积
print("正在添加中央面积标注...")
final_year = df_num.index.max()
final_values = df_num.loc[final_year]
num_years = len(x)
middle_year_index = num_years // 2
middle_year = x[middle_year_index]

# 检查 stack_plot 是否为 PolyCollection 列表
if not isinstance(stack_plot, list) or not stack_plot:
    print("警告：stackplot 未返回有效的图层，无法添加标注。")
else:
    # 从绘制的图层中直接获取Y坐标，以确保与wiggle基线对齐
    print("从图层中提取中间位置用于标注...")
    
    # 添加面积标注
    for i, poly in enumerate(stack_plot):
        vertices = poly.get_paths()[0].vertices
        
        # --- 计算水平中间位置的垂直中心 ---
        # 中间年份的下边界Y坐标
        y_bottom_middle = vertices[middle_year_index, 1]
        
        # 中间年份的上边界Y坐标
        # 顶点数组的后半部分(N..2N-1)是上边界，但X轴是反向的
        # 所以对应 middle_year_index 的上边界点索引是 (2*num_years - 1) - middle_year_index
        upper_vertex_index = (2 * num_years - 1) - middle_year_index
        y_top_middle = vertices[upper_vertex_index, 1]
        
        # 计算该图层在中间年份的垂直中心位置
        y_center_middle = (y_bottom_middle + y_top_middle) / 2
        
        # 检查图层在该点的高度是否足够容纳文本
        layer_height = abs(y_top_middle - y_bottom_middle)
        
        # 这是一个启发式阈值，如果图层高度小于Y轴总范围的5%，则可能太小，不加标注以避免混乱
        y_min, y_max = ax.get_ylim()
        min_height_threshold = (y_max - y_min) * 0.05
        
        if layer_height > min_height_threshold:
            col = df_num.columns[i]
            area_text = f"{final_values[col]:.0f} km²"

            # 在图表区域的中央添加面积标注
            ax.annotate(area_text,  
                        xy=(middle_year, y_center_middle),
                        ha='center',
                        va='center',
                        color='white',
                        fontsize=11,
                        fontweight='bold',
                        # 添加描边效果以提高可读性
                        )

print("中央标注完成")

# 调整布局
plt.tight_layout()

# 9. 保存和显示图形
if output_file:
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"图形已保存至: {output_file}")
    
print("正在显示图形...")
plt.show()
print("流图绘制完成！")


# --- 2. 设置绘图风格和参数 ---
plt.style.use('seaborn-v0_8-whitegrid') # 使用seaborn的风格，网格线更柔和
plt.rcParams['font.family'] = 'Times New Roman' # 使用Times New Roman字体，确保系统支持
plt.rcParams['axes.labelweight'] = 'bold' # 坐标轴标签加粗
plt.rcParams['axes.titleweight'] = 'bold' # 标题加粗

# --- 3. 创建图表 ---
fig, ax = plt.subplots(figsize=(12, 8))

# --- 4. 视觉优化：使用专业色板 ---
# 使用Seaborn的'viridis'色板，它对色弱友好且美观
import seaborn as sns
colors = sns.color_palette("viridis", n_colors=len(df_num.columns))
region_colors = dict(zip(df_num.columns, colors))

# 突出显示最重要的区域，其他区域调淡
highlight_region = 'Western Africa'

# --- 5. 绘制线条 ---
for i, region in enumerate(df_num.columns):
    if region == highlight_region:
        # 突出显示的线条更粗、颜色更实
        ax.plot(df_num.index, df_num[region], color=region_colors[region], linewidth=3, alpha=1.0, zorder=5)
    else:
        # 其他线条变灰、变细
        ax.plot(df_num.index, df_num[region], color='lightgray', linewidth=1.5, alpha=0.8, zorder=4)

# --- 6. 视觉优化：使用直接标注，抛弃图例 ---
last_year = df_num.index.max()
for region in df_num.columns:
    y_pos = df_num.loc[last_year, region]
    if region == highlight_region:
         ax.text(last_year + 0.5, y_pos, f"{region}\n{y_pos:,.0f} km²", 
                 fontsize=12, weight='bold', color=region_colors[region], va='center')
    else:
        # 其他标签使用灰色
        ax.text(last_year + 0.5, y_pos, region, 
                 fontsize=10, color='gray', va='center')

# --- 7. 增加上下文：添加有意义的标题和副标题 ---
plt.suptitle("Western Africa Leads Continental Urban Expansion Over 50 Years", 
             fontsize=20, weight='bold', ha='left', x=0.1)
plt.title("Impervious surface area growth across African regions from 1972 to 2021", 
          fontsize=14, loc='left', style='italic', color='gray')


# --- 8. 简化：清理坐标轴 ---
ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("Impervious Surface Area (km²)", fontsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.6)
ax.grid(axis='x', linestyle=':', alpha=0.4)
ax.spines[['top', 'right']].set_visible(False) # 移除顶部和右侧的边框
ax.tick_params(axis='both', which='major', labelsize=11)
# Y轴标签格式化，加入千位分隔符
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, p: format(int(x), ',')))


# 调整布局，为右侧的直接标注留出空间
plt.tight_layout(rect=[0, 0, 0.85, 0.9]) # rect参数控制整体布局区域
plt.show()



# 计算总面积和年增长率
df_total = pd.DataFrame()
df_total['Total Area'] = df_num.sum(axis=1)  # 使用df_num而不是df_regions
# pct_change() 计算百分比变化
df_total['Increase %'] = df_total['Total Area'].pct_change() * 100

# --- 2. 设置绘图风格 ---
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'Lato' # 推荐使用清晰的无衬线字体
plt.rcParams['axes.labelweight'] = 'normal'
plt.rcParams['axes.titleweight'] = 'bold'

# --- 3. 准备颜色和绘图顺序 ---
highlight_region = 'Western Africa'
# 将要高亮的区域放在最后，这样它会绘制在最顶层
plot_order = [col for col in df_num.columns if col != highlight_region] + [highlight_region]
df_plot = df_num[plot_order]

# 准备颜色: 突出一个，其他用灰色系
colors = ['#d9d9d9', '#bdbdbd', '#969696', '#737373', '#84d94e'] # 灰度由浅到深，最后是亮绿色
color_map = dict(zip(plot_order, colors))

# --- 4. 核心绘图：绘制堆叠面积图 ---
fig, ax = plt.subplots(figsize=(14, 8))
ax.stackplot(df_plot.index, df_plot.values.T, labels=df_plot.columns, colors=[color_map[col] for col in df_plot.columns], alpha=0.9)

# --- 5. 添加标题和标签 ---
plt.suptitle("Africa's Urban Footprint: Western Region Drives Continental Growth", fontsize=22)
plt.title("Total impervious surface area reached ~100,000 km² by 2021, with peak expansion rates in the late 1980s", 
          fontsize=14, style='italic', color='gray')
ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("Impervious Surface Area (km²)", fontsize=12)

# --- 6. 关键信息注解：在高增长点添加标注 ---
# 找到增长率最高的年份
peak_year = df_total['Increase %'].idxmax()
peak_value = df_total.loc[peak_year, 'Increase %']
total_area_at_peak = df_total.loc[peak_year, 'Total Area']

# 在图上标注这个点
ax.annotate(f'Peak annual growth:\n{peak_value:.1f}% in {peak_year}', 
            xy=(peak_year, total_area_at_peak), 
            xytext=(peak_year - 20, total_area_at_peak + 5000),
            arrowprops=dict(facecolor='black', arrowstyle='->', connectionstyle="arc3,rad=0.3"),
            fontsize=12, 
            fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black", lw=1, alpha=0.8))

# --- 7. 清理和美化 ---
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=11)
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}')) # Y轴格式
ax.set_xlim(df_plot.index.min(), df_plot.index.max())
ax.set_ylim(0, df_total['Total Area'].max() * 1.1) # 留出顶部空间

plt.tight_layout(rect=[0, 0, 1, 0.93]) # 为大标题留出空间
plt.show()