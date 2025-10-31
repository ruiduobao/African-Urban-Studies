import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from datetime import datetime

"""
代码目的：检测系统中可用的字体，特别是Times New Roman字体
功能：
1. 列出系统中所有可用的字体
2. 检查Times New Roman是否存在
3. 如果不存在，推荐类似的serif字体作为替代
4. 生成字体检测报告
"""

def check_fonts():
    """
    检查系统中可用的字体
    """
    print("正在检测系统字体...")
    
    # 获取所有可用字体
    font_list = [f.name for f in fm.fontManager.ttflist]
    font_set = sorted(set(font_list))  # 去重并排序
    
    print(f"系统中共找到 {len(font_set)} 种字体")
    
    # 检查Times New Roman是否存在
    times_variants = [
        'Times New Roman',
        'Times',
        'Times-Roman',
        'TimesNewRoman'
    ]
    
    found_times = []
    for variant in times_variants:
        if variant in font_set:
            found_times.append(variant)
    
    # 查找serif字体作为替代
    serif_fonts = []
    serif_keywords = ['serif', 'times', 'georgia', 'palatino', 'book', 'century']
    
    for font in font_set:
        font_lower = font.lower()
        for keyword in serif_keywords:
            if keyword in font_lower:
                serif_fonts.append(font)
                break
    
    # 常见的serif字体
    common_serif = [
        'Georgia',
        'Palatino',
        'Book Antiqua',
        'Century',
        'Cambria',
        'Garamond',
        'Minion Pro',
        'Adobe Garamond Pro'
    ]
    
    available_common_serif = [font for font in common_serif if font in font_set]
    
    return {
        'all_fonts': font_set,
        'times_found': found_times,
        'serif_fonts': serif_fonts,
        'common_serif': available_common_serif
    }

def generate_font_report(font_data):
    """
    生成字体检测报告
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = f"字体检测报告_{timestamp}.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("字体检测报告\n")
        f.write(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        
        # Times New Roman检测结果
        f.write("1. Times New Roman 字体检测结果:\n")
        if font_data['times_found']:
            f.write(f"   ✓ 找到以下Times字体变体: {', '.join(font_data['times_found'])}\n")
        else:
            f.write("   ✗ 未找到Times New Roman字体\n")
        f.write("\n")
        
        # 推荐的serif字体
        f.write("2. 推荐的Serif字体替代方案:\n")
        if font_data['common_serif']:
            for i, font in enumerate(font_data['common_serif'][:5], 1):
                f.write(f"   {i}. {font}\n")
        else:
            f.write("   未找到常见的serif字体\n")
        f.write("\n")
        
        # 所有serif字体
        f.write("3. 系统中所有包含serif特征的字体:\n")
        for font in font_data['serif_fonts'][:20]:  # 只显示前20个
            f.write(f"   - {font}\n")
        if len(font_data['serif_fonts']) > 20:
            f.write(f"   ... 还有 {len(font_data['serif_fonts']) - 20} 个字体\n")
        f.write("\n")
        
        # 所有字体列表（可选）
        f.write("4. 系统中所有可用字体列表:\n")
        for i, font in enumerate(font_data['all_fonts'], 1):
            f.write(f"   {i:3d}. {font}\n")
    
    print(f"字体检测报告已保存到: {report_file}")
    return report_file

def test_font_display():
    """
    测试字体显示效果
    """
    print("正在测试字体显示效果...")
    
    # 测试文本
    test_text = "1972 1985 1990 1995 2000 2005 2010 2015 2021"
    
    # 候选字体列表
    candidate_fonts = [
        'Times New Roman',
        'Times',
        'Georgia',
        'Palatino',
        'Book Antiqua',
        'Cambria',
        'serif',  # 通用serif字体
        'DejaVu Serif'
    ]
    
    # 创建测试图
    fig, axes = plt.subplots(len(candidate_fonts), 1, figsize=(12, 2*len(candidate_fonts)))
    if len(candidate_fonts) == 1:
        axes = [axes]
    
    working_fonts = []
    
    for i, font_name in enumerate(candidate_fonts):
        try:
            # 设置字体
            plt.rcParams['font.family'] = font_name
            
            # 绘制测试文本
            axes[i].text(0.5, 0.5, test_text, fontsize=14, ha='center', va='center')
            axes[i].set_title(f"字体: {font_name}", fontsize=12)
            axes[i].set_xlim(0, 1)
            axes[i].set_ylim(0, 1)
            axes[i].axis('off')
            
            working_fonts.append(font_name)
            print(f"✓ {font_name} - 可用")
            
        except Exception as e:
            axes[i].text(0.5, 0.5, f"字体 {font_name} 不可用", fontsize=12, ha='center', va='center', color='red')
            axes[i].set_title(f"字体: {font_name} (不可用)", fontsize=12, color='red')
            axes[i].set_xlim(0, 1)
            axes[i].set_ylim(0, 1)
            axes[i].axis('off')
            print(f"✗ {font_name} - 不可用: {str(e)}")
    
    plt.tight_layout()
    plt.savefig('字体测试结果.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return working_fonts

def main():
    """
    主函数
    """
    print("开始字体检测程序...")
    print("=" * 50)
    
    # 检测字体
    font_data = check_fonts()
    
    # 生成报告
    report_file = generate_font_report(font_data)
    
    # 测试字体显示
    working_fonts = test_font_display()
    
    # 输出结果摘要
    print("\n" + "=" * 50)
    print("检测结果摘要:")
    print(f"总字体数量: {len(font_data['all_fonts'])}")
    
    if font_data['times_found']:
        print(f"Times字体: ✓ 找到 {len(font_data['times_found'])} 个变体")
        recommended_font = font_data['times_found'][0]
    else:
        print("Times字体: ✗ 未找到")
        if font_data['common_serif']:
            recommended_font = font_data['common_serif'][0]
            print(f"推荐替代字体: {recommended_font}")
        else:
            recommended_font = 'serif'
            print("推荐使用通用serif字体")
    
    print(f"\n建议在代码中使用的字体设置:")
    print(f"plt.rcParams['font.family'] = '{recommended_font}'")
    
    return recommended_font

if __name__ == "__main__":
    recommended_font = main()
    print(f"\n推荐字体: {recommended_font}")
    print("字体检测完成！")