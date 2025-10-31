
# 最可靠的Times New Roman字体设置方法
# 作者：锐多宝 (ruiduobao)

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties
import warnings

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
    times_font = FontProperties(family='Times New Roman', size=12)
except:
    times_font = FontProperties(family='serif', size=12)

# 方法4: 验证字体设置
def verify_font_setting():
    """验证字体设置是否生效"""
    fig, ax = plt.subplots(figsize=(1, 1))
    text = ax.text(0.5, 0.5, 'Test', fontsize=12)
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


# 在这里添加您的图例绘制代码
