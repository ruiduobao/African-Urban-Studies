#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
字体问题诊断和解决方案
目的：全面诊断和解决matplotlib中Times New Roman字体显示问题
作者：锐多宝 (ruiduobao)
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from datetime import datetime

def diagnose_font_issue():
    """
    诊断字体问题并提供解决方案
    """
    print("=" * 60)
    print("字体问题诊断报告")
    print(f"诊断时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 1. 检查当前matplotlib字体设置
    print("\n1. 当前matplotlib字体设置:")
    print(f"   font.family: {plt.rcParams['font.family']}")
    print(f"   font.serif: {plt.rcParams['font.serif']}")
    print(f"   font.sans-serif: {plt.rcParams['font.sans-serif']}")
    
    # 2. 检查Times New Roman字体可用性
    print("\n2. Times New Roman字体检测:")
    times_fonts = [f for f in fm.fontManager.ttflist if 'Times New Roman' in f.name]
    if times_fonts:
        print(f"   ✓ 找到 {len(times_fonts)} 个Times New Roman字体文件")
        for font in times_fonts[:3]:  # 显示前3个
            print(f"     - {font.name} ({font.fname})")
    else:
        print("   ✗ 未找到Times New Roman字体")
    
    # 3. 检查字体缓存
    print("\n3. 字体缓存状态:")
    try:
        cache_dir = fm.get_cachedir()
        print(f"   缓存目录: {cache_dir}")
    except AttributeError:
        print("   缓存目录信息不可用（matplotlib版本差异）")
    
    # 4. 提供多种字体设置方法
    print("\n4. 推荐的字体设置方法:")
    
    methods = [
        {
            'name': '方法1: 使用font.family设置',
            'code': "plt.rcParams['font.family'] = 'Times New Roman'"
        },
        {
            'name': '方法2: 使用font.serif设置',
            'code': "plt.rcParams['font.serif'] = ['Times New Roman']\nplt.rcParams['font.family'] = 'serif'"
        },
        {
            'name': '方法3: 直接指定字体属性',
            'code': "fontdict = {'family': 'Times New Roman', 'size': 12}\nax.set_title('Title', fontdict=fontdict)"
        },
        {
            'name': '方法4: 使用FontProperties',
            'code': "from matplotlib.font_manager import FontProperties\nfont = FontProperties(family='Times New Roman')\nax.set_title('Title', fontproperties=font)"
        }
    ]
    
    for i, method in enumerate(methods, 1):
        print(f"   {method['name']}:")
        print(f"   {method['code']}")
        print()
    
    return times_fonts

def test_font_methods():
    """
    测试不同的字体设置方法
    """
    print("\n5. 测试不同字体设置方法:")
    
    # 创建测试图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Times New Roman字体测试对比', fontsize=16)
    
    # 测试数据
    x = np.arange(1972, 2022, 5)
    y = np.random.rand(len(x))
    
    # 方法1: 使用font.family
    plt.rcParams['font.family'] = 'Times New Roman'
    axes[0,0].plot(x, y, 'b-')
    axes[0,0].set_title('Method 1: font.family', fontsize=12)
    axes[0,0].set_xlabel('Year')
    axes[0,0].set_ylabel('Value')
    
    # 方法2: 使用font.serif
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.family'] = 'serif'
    axes[0,1].plot(x, y, 'r-')
    axes[0,1].set_title('Method 2: font.serif', fontsize=12)
    axes[0,1].set_xlabel('Year')
    axes[0,1].set_ylabel('Value')
    
    # 方法3: 直接指定字体属性
    fontdict = {'family': 'Times New Roman', 'size': 12}
    axes[1,0].plot(x, y, 'g-')
    axes[1,0].set_title('Method 3: fontdict', fontdict=fontdict)
    axes[1,0].set_xlabel('Year', fontdict=fontdict)
    axes[1,0].set_ylabel('Value', fontdict=fontdict)
    
    # 方法4: 使用FontProperties
    from matplotlib.font_manager import FontProperties
    font_prop = FontProperties(family='Times New Roman', size=12)
    axes[1,1].plot(x, y, 'm-')
    axes[1,1].set_title('Method 4: FontProperties', fontproperties=font_prop)
    axes[1,1].set_xlabel('Year', fontproperties=font_prop)
    axes[1,1].set_ylabel('Value', fontproperties=font_prop)
    
    plt.tight_layout()
    plt.savefig('字体方法测试对比.png', dpi=300, bbox_inches='tight')
    print("   测试图表已保存为: 字体方法测试对比.png")
    plt.show()

def fix_legend_script():
    """
    修复年份图例脚本的字体问题
    """
    print("\n6. 修复年份图例脚本:")
    
    # 推荐的字体设置代码
    recommended_code = '''
# 推荐的字体设置方法
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.font_manager import FontProperties

# 方法1: 全局设置（推荐）
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# 方法2: 创建字体属性对象（备选）
times_font = FontProperties(family='Times New Roman')

# 在设置标题和标签时使用:
# ax.set_title('标题', fontproperties=times_font)
# ax.set_xlabel('X轴标签', fontproperties=times_font)
'''
    
    print("   推荐在脚本开头添加以下代码:")
    print(recommended_code)
    
    # 保存推荐代码到文件
    with open('推荐字体设置代码.txt', 'w', encoding='utf-8') as f:
        f.write(recommended_code)
    print("   推荐代码已保存到: 推荐字体设置代码.txt")

def clear_font_cache():
    """
    清理字体缓存（如果需要）
    """
    print("\n7. 字体缓存清理建议:")
    print("   如果字体仍然显示不正确，可以尝试清理matplotlib字体缓存:")
    print("   1. 关闭所有Python程序")
    print("   2. 删除matplotlib缓存目录中的字体缓存文件")
    try:
        cache_dir = fm.get_cachedir()
        print(f"   3. 缓存目录位置: {cache_dir}")
    except AttributeError:
        print("   3. 缓存目录位置: 请查看matplotlib文档")
    print("   4. 重新启动Python程序")
    print("\n   或者在Python中执行:")
    print("   import matplotlib.font_manager as fm")
    print("   fm._rebuild()")

def main():
    """
    主函数：执行完整的字体诊断和测试
    """
    # 诊断字体问题
    times_fonts = diagnose_font_issue()
    
    # 测试字体方法
    test_font_methods()
    
    # 提供修复建议
    fix_legend_script()
    
    # 缓存清理建议
    clear_font_cache()
    
    print("\n" + "=" * 60)
    print("诊断完成！")
    print("=" * 60)
    
    if times_fonts:
        print("✓ 您的系统中有Times New Roman字体")
        print("✓ 请使用推荐的字体设置方法")
        print("✓ 如果问题仍然存在，请尝试清理字体缓存")
    else:
        print("✗ 您的系统中缺少Times New Roman字体")
        print("建议安装Times New Roman字体或使用替代字体")

if __name__ == "__main__":
    main()