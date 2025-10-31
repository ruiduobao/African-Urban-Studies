import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
import warnings

# 最可靠的Times New Roman字体设置方法
# 作者：锐多宝 (ruiduobao)

# 方法1: 强制刷新字体缓存（解决缓存问题）
try:
    fm._rebuild()
except:
    pass

# 方法2: 多重字体设置（确保覆盖所有可能的设置）
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['font.sans-serif'] = ['Times New Roman', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.monospace'] = ['Times New Roman', 'DejaVu Sans Mono', 'monospace']
plt.rcParams['axes.unicode_minus'] = False

# 方法3: 创建专用字体属性对象（备用方案）
try:
    times_font = FontProperties(family='Times New Roman', size=24)
except:
    times_font = FontProperties(family='serif', size=24)

# 方法4: 验证字体设置
def verify_font_setting():
    """验证字体设置是否生效"""
    fig, ax = plt.subplots(figsize=(1, 1))
    text = ax.text(0.5, 0.5, 'Test', fontsize=24)
    try:
        actual_font = text.get_fontname()
        print(f"实际使用字体: {actual_font}")
        if 'Times New Roman' not in actual_font:
            print("警告: Times New Roman字体可能未正确应用")
    except:
        print("无法验证字体设置")
    plt.close(fig)

# 验证字体设置
verify_font_setting()

"""
代码目的：绘制年份图例，显示1972-2021年的时间序列颜色映射
主要改进：
1. 标签放在每个颜色块的中间位置
2. 每个年份颜色块之间有明显的空隙分割
3. 降低图例高度，使其更加紧凑
"""

# 1. 准备数据
# 定义年份列表：1972, 1978, 以及 1985-2021
years = [1972, 1978] + list(range(1985, 2022))

# 定义与每一年对应的十六进制颜色代码
colors = [
    "#7a0403", "#8d0a01", "#a21201", "#b51b01", "#c52603", "#d33205", 
    "#e04008", "#ea4e0d", "#f26014", "#f9741d", "#fc8825", "#fe9b2d", 
    "#fdae35", "#f8bd39", "#f0cc3a", "#e5d938", "#d7e535", "#c7f034", 
    "#b6f735", "#a4fc3c", "#90ff48", "#77fe5a", "#5cfc70", "#43f787", 
    "#2df09d", "#1ee8b0", "#18dec0", "#1ad2d2", "#23c4e3", "#2eb3f3", 
    "#3aa3fc", "#4391fe", "#4681f7", "#4770e8", "#455ed3", "#424cb6", 
    "#3e3994", "#38266b", "#30123b"
]

# 2. 定义需要显示标签的年份
# 1985年之后，每隔5年生成一个标签，并包含最后的2021年
tick_years = [1972, 1978] + list(range(1985, 2022, 5))
# if 2021 not in tick_years:
#     tick_years.append(2021)  # 确保最后一个年份也被标记

# 3. 创建图形和轴
# 降低图例高度，从2.5改为1.5
fig, ax = plt.subplots(figsize=(15, 1.5))
fig.subplots_adjust(bottom=0.3)  # 调整底部边距

# 4. 手动绘制带间隙的颜色块
# 设置颜色块的宽度和间隙
block_width = 0.9  # 每个颜色块的宽度（小于1以产生间隙）
gap_width = 0.1    # 颜色块之间的间隙宽度

# 清除默认的轴内容
ax.clear()
ax.set_xlim(0, len(years))
ax.set_ylim(0, 1)

# 逐个绘制颜色块
for i, (year, color) in enumerate(zip(years, colors)):
    # 计算颜色块的位置
    x_start = i + gap_width/2
    x_width = block_width
    
    # 绘制颜色块
    rect = Rectangle((x_start, 0.2), x_width, 0.6, 
                    facecolor=color, edgecolor='white', linewidth=0.5)
    ax.add_patch(rect)

# 5. 设置标签位置（放在颜色块中间）
# 计算每个需要标签的年份在颜色块中间的位置
tick_positions = []
tick_labels = []

for year in tick_years:
    if year in years:
        year_index = years.index(year)
        # 标签位置设在颜色块的中间
        center_position = year_index + 0.5
        tick_positions.append(center_position)
        tick_labels.append(str(year))

# 6. 设置x轴标签
ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=24)

# 7. 隐藏y轴和设置样式
ax.set_yticks([])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)

# 8. 设置标题（可选）
# ax.set_title('Impervious Year from 1972 to 2021 ', fontsize=14, pad=20)

# 9. 调整布局并显示
plt.tight_layout()
plt.show()

# 10. 保存图片（可选）
# plt.savefig('年份图例_改进版.png', dpi=300, bbox_inches='tight')
print("年份图例绘制完成！")
print(f"总共包含 {len(years)} 个年份，显示 {len(tick_labels)} 个标签")