#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
字体验证脚本
目的：验证Times New Roman字体是否正确应用到图表中
作者：锐多宝 (ruiduobao)
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# 设置字体为Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# 创建测试图表
fig, ax = plt.subplots(figsize=(10, 6))

# 测试数据
x = np.arange(1972, 2022, 5)
y = np.random.rand(len(x))

# 绘制简单的线图
ax.plot(x, y, 'b-', linewidth=2, label='Test Data')

# 设置标题和标签
ax.set_title('Font Test: Times New Roman', fontsize=16, fontweight='bold')
ax.set_xlabel('Year', fontsize=14)
ax.set_ylabel('Value', fontsize=14)

# 设置刻度标签
ax.tick_params(axis='both', which='major', labelsize=12)

# 添加图例
ax.legend(fontsize=12)

# 添加网格
ax.grid(True, alpha=0.3)

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('字体验证结果.png', dpi=300, bbox_inches='tight')
print("字体验证图表已保存为: 字体验证结果.png")

# 显示当前使用的字体信息
current_font = plt.rcParams['font.family']
print(f"当前设置的字体族: {current_font}")

# 检查Times New Roman是否可用
times_fonts = [f.name for f in fm.fontManager.ttflist if 'Times' in f.name]
print(f"系统中可用的Times字体: {times_fonts}")

# 显示图表
plt.show()

print("字体验证完成！")