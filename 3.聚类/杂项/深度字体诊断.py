#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度字体问题诊断脚本
目的：专门解决Times New Roman字体存在但显示不正确的问题
作者：锐多宝 (ruiduobao)
创建时间：2025年
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.backends.backend_agg
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path
import warnings

def check_matplotlib_backend():
    """
    检查matplotlib后端设置
    后端设置可能影响字体渲染
    """
    print("\n1. Matplotlib后端检查:")
    print(f"   当前后端: {plt.get_backend()}")
    
    # 获取可用后端列表
    try:
        import matplotlib.backends
        available_backends = []
        for name in dir(matplotlib.backends):
            if name.startswith('backend_'):
                available_backends.append(name.replace('backend_', ''))
        print(f"   可用后端数量: {len(available_backends)}")
    except:
        print("   无法获取可用后端列表")
    
    # 检查是否为交互式后端
    backend = plt.get_backend()
    interactive_backends = ['Qt5Agg', 'TkAgg', 'GTK3Agg', 'Qt4Agg', 'QtAgg']
    if backend in interactive_backends:
        print(f"   ✓ 使用交互式后端: {backend}")
    else:
        print(f"   ⚠ 使用非交互式后端: {backend}")
        print("   建议尝试切换到交互式后端")
    
    return backend

def test_font_cache_integrity():
    """
    测试字体缓存是否损坏
    损坏的缓存可能导致字体无法正确加载
    """
    print("\n2. 字体缓存完整性检查:")
    
    try:
        # 获取缓存目录
        cache_dir = fm.get_cachedir()
        print(f"   缓存目录: {cache_dir}")
        
        # 检查缓存文件
        cache_files = list(Path(cache_dir).glob('*.cache'))
        print(f"   缓存文件数量: {len(cache_files)}")
        
        # 检查字体列表长度
        font_count = len(fm.fontManager.ttflist)
        print(f"   已缓存字体数量: {font_count}")
        
        if font_count < 10:
            print("   ⚠ 字体缓存可能不完整")
            return False
        else:
            print("   ✓ 字体缓存看起来正常")
            return True
            
    except Exception as e:
        print(f"   ✗ 缓存检查失败: {e}")
        return False

def verify_font_file_integrity():
    """
    验证Times New Roman字体文件完整性
    检查字体文件是否可以正常读取
    """
    print("\n3. Times New Roman字体文件完整性验证:")
    
    # 查找所有Times New Roman字体
    times_fonts = []
    for font in fm.fontManager.ttflist:
        if 'Times New Roman' in font.name:
            times_fonts.append(font)
    
    print(f"   找到 {len(times_fonts)} 个Times New Roman字体文件:")
    
    valid_fonts = []
    for i, font in enumerate(times_fonts):
        try:
            # 尝试读取字体文件
            font_path = Path(font.fname)
            if font_path.exists():
                file_size = font_path.stat().st_size
                print(f"   [{i+1}] {font.name}")
                print(f"       路径: {font.fname}")
                print(f"       大小: {file_size:,} bytes")
                print(f"       样式: {font.style}")
                print(f"       权重: {font.weight}")
                
                # 检查文件大小是否合理（字体文件通常>100KB）
                if file_size > 100000:
                    print(f"       ✓ 文件大小正常")
                    valid_fonts.append(font)
                else:
                    print(f"       ⚠ 文件大小异常")
            else:
                print(f"   [{i+1}] {font.name} - ✗ 文件不存在")
                
        except Exception as e:
            print(f"   [{i+1}] {font.name} - ✗ 读取失败: {e}")
    
    print(f"   有效字体文件: {len(valid_fonts)} 个")
    return valid_fonts

def test_font_priority_settings():
    """
    测试不同的字体设置优先级
    某些设置可能被其他设置覆盖
    """
    print("\n4. 字体设置优先级测试:")
    
    # 保存原始设置
    original_family = plt.rcParams['font.family'].copy()
    original_serif = plt.rcParams['font.serif'].copy()
    original_sans_serif = plt.rcParams['font.sans-serif'].copy()
    
    print(f"   原始设置:")
    print(f"     font.family: {original_family}")
    print(f"     font.serif: {original_serif}")
    print(f"     font.sans-serif: {original_sans_serif}")
    
    # 测试不同的设置方法
    test_methods = [
        {
            'name': '方法1: 设置font.family为Times New Roman',
            'settings': {'font.family': 'Times New Roman'}
        },
        {
            'name': '方法2: 设置font.serif并使用serif family',
            'settings': {
                'font.serif': ['Times New Roman'],
                'font.family': 'serif'
            }
        },
        {
            'name': '方法3: 设置font.sans-serif并使用sans-serif family',
            'settings': {
                'font.sans-serif': ['Times New Roman'],
                'font.family': 'sans-serif'
            }
        },
        {
            'name': '方法4: 强制设置所有字体类型',
            'settings': {
                'font.family': 'Times New Roman',
                'font.serif': ['Times New Roman'],
                'font.sans-serif': ['Times New Roman'],
                'font.monospace': ['Times New Roman']
            }
        }
    ]
    
    results = []
    for method in test_methods:
        print(f"\n   测试 {method['name']}:")
        
        # 应用设置
        for key, value in method['settings'].items():
            plt.rcParams[key] = value
            print(f"     设置 {key} = {value}")
        
        # 检查实际使用的字体
        fig, ax = plt.subplots(figsize=(1, 1))
        text = ax.text(0.5, 0.5, 'Test', fontsize=12)
        
        # 获取实际渲染的字体
        try:
            # 这个方法可能在某些matplotlib版本中不可用
            actual_font = text.get_fontname()
            print(f"     实际字体: {actual_font}")
            results.append({
                'method': method['name'],
                'actual_font': actual_font,
                'success': 'Times New Roman' in actual_font
            })
        except:
            print(f"     无法获取实际字体名称")
            results.append({
                'method': method['name'],
                'actual_font': 'Unknown',
                'success': False
            })
        
        plt.close(fig)
    
    # 恢复原始设置
    plt.rcParams['font.family'] = original_family
    plt.rcParams['font.serif'] = original_serif
    plt.rcParams['font.sans-serif'] = original_sans_serif
    
    return results

def check_font_fallback_mechanism():
    """
    检查字体fallback机制
    当指定字体不可用时，系统会使用备用字体
    """
    print("\n5. 字体Fallback机制检查:")
    
    # 测试不存在的字体
    test_fonts = [
        'NonExistentFont123',
        'Times New Roman',
        'Arial',
        'DejaVu Sans'
    ]
    
    for font_name in test_fonts:
        print(f"\n   测试字体: {font_name}")
        
        # 设置字体
        plt.rcParams['font.family'] = font_name
        
        # 创建测试图
        fig, ax = plt.subplots(figsize=(2, 1))
        text = ax.text(0.5, 0.5, f'Test {font_name}', fontsize=12)
        
        # 检查警告
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fig.canvas.draw()
            
            if w:
                for warning in w:
                    if 'font' in str(warning.message).lower():
                        print(f"     ⚠ 字体警告: {warning.message}")
            else:
                print(f"     ✓ 无字体警告")
        
        plt.close(fig)

def force_refresh_font_cache():
    """
    强制刷新字体缓存
    这可能解决缓存损坏导致的字体问题
    """
    print("\n6. 强制刷新字体缓存:")
    
    try:
        # 方法1: 使用matplotlib内置方法
        print("   尝试方法1: fm._rebuild()")
        fm._rebuild()
        print("   ✓ 缓存重建成功")
        
        # 方法2: 清理并重新加载字体管理器
        print("   尝试方法2: 重新创建FontManager")
        fm.fontManager = fm.FontManager()
        print("   ✓ FontManager重新创建成功")
        
        return True
        
    except Exception as e:
        print(f"   ✗ 缓存刷新失败: {e}")
        
        # 手动清理建议
        print("   手动清理建议:")
        try:
            cache_dir = fm.get_cachedir()
            print(f"   1. 关闭所有Python程序")
            print(f"   2. 删除缓存目录: {cache_dir}")
            print(f"   3. 重新启动Python")
        except:
            print(f"   1. 关闭所有Python程序")
            print(f"   2. 查找并删除matplotlib缓存目录")
            print(f"   3. 重新启动Python")
        
        return False

def create_font_display_test():
    """
    创建实际的字体显示测试图
    直观显示不同字体设置的效果
    """
    print("\n7. 创建字体显示测试图:")
    
    # 创建测试图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Times New Roman字体显示测试', fontsize=16)
    
    # 测试文本
    test_texts = [
        'Times New Roman Test',
        '1972 1977 1982 1987 1992',
        'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
        'abcdefghijklmnopqrstuvwxyz',
        '0123456789',
        '年份时间序列图例 (1972-2021)'
    ]
    
    # 不同的字体设置方法
    font_methods = [
        {
            'title': '默认设置',
            'setup': lambda: None
        },
        {
            'title': 'font.family = Times New Roman',
            'setup': lambda: plt.rcParams.update({'font.family': 'Times New Roman'})
        },
        {
            'title': 'font.serif + serif family',
            'setup': lambda: plt.rcParams.update({
                'font.serif': ['Times New Roman'],
                'font.family': 'serif'
            })
        },
        {
            'title': 'FontProperties',
            'setup': lambda: None,
            'font_prop': fm.FontProperties(family='Times New Roman')
        },
        {
            'title': '强制所有字体类型',
            'setup': lambda: plt.rcParams.update({
                'font.family': 'Times New Roman',
                'font.serif': ['Times New Roman'],
                'font.sans-serif': ['Times New Roman']
            })
        },
        {
            'title': '系统默认serif',
            'setup': lambda: plt.rcParams.update({'font.family': 'serif'})
        }
    ]
    
    for i, method in enumerate(font_methods):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        
        # 应用字体设置
        method['setup']()
        
        # 绘制测试文本
        y_pos = 0.9
        for text in test_texts:
            if 'font_prop' in method:
                ax.text(0.05, y_pos, text, fontproperties=method['font_prop'], 
                       fontsize=10, transform=ax.transAxes)
            else:
                ax.text(0.05, y_pos, text, fontsize=10, transform=ax.transAxes)
            y_pos -= 0.15
        
        ax.set_title(method['title'], fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    plt.tight_layout()
    
    # 保存测试图
    output_file = '字体显示测试结果.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   测试图已保存: {output_file}")
    
    plt.show()
    return output_file

def fix_legend_script_with_reliable_method():
    """
    修复绘制年份图例.py文件，使用最可靠的字体设置方法
    基于测试结果选择最有效的字体设置
    """
    print("\n8. 修复年份图例脚本:")
    
    # 最可靠的字体设置代码
    reliable_font_code = '''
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
'''
    
    # 读取原始脚本
    script_path = '绘制年份图例.py'
    try:
        with open(script_path, 'r', encoding='utf-8') as f:
            original_content = f.read()
        
        # 查找字体设置部分并替换
        lines = original_content.split('\n')
        new_lines = []
        
        # 添加可靠的字体设置代码
        new_lines.extend(reliable_font_code.strip().split('\n'))
        new_lines.append('')
        
        # 跳过原有的字体设置，保留其他代码
        skip_font_lines = False
        for line in lines:
            if 'font' in line.lower() and ('rcParams' in line or 'FontProperties' in line):
                skip_font_lines = True
                continue
            elif skip_font_lines and (line.strip() == '' or line.startswith('#')):
                continue
            elif skip_font_lines and not ('font' in line.lower()):
                skip_font_lines = False
                new_lines.append(line)
            elif not skip_font_lines:
                new_lines.append(line)
        
        # 保存修复后的脚本
        fixed_script_path = '绘制年份图例_修复版.py'
        with open(fixed_script_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        
        print(f"   ✓ 已创建修复版脚本: {fixed_script_path}")
        print(f"   原始脚本保持不变: {script_path}")
        
        return fixed_script_path
        
    except FileNotFoundError:
        print(f"   ✗ 未找到原始脚本: {script_path}")
        
        # 创建新的脚本模板
        template_path = '年份图例_Times_New_Roman模板.py'
        with open(template_path, 'w', encoding='utf-8') as f:
            f.write(reliable_font_code)
            f.write('\n\n# 在这里添加您的图例绘制代码\n')
        
        print(f"   ✓ 已创建字体设置模板: {template_path}")
        return template_path
    
    except Exception as e:
        print(f"   ✗ 脚本修复失败: {e}")
        return None

def generate_diagnostic_report():
    """
    生成完整的诊断报告
    """
    print("\n" + "=" * 80)
    print("深度字体问题诊断报告")
    print(f"诊断时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # 执行所有诊断步骤
    backend = check_matplotlib_backend()
    cache_ok = test_font_cache_integrity()
    valid_fonts = verify_font_file_integrity()
    priority_results = test_font_priority_settings()
    check_font_fallback_mechanism()
    cache_refreshed = force_refresh_font_cache()
    test_image = create_font_display_test()
    fixed_script = fix_legend_script_with_reliable_method()
    
    # 生成总结报告
    report = f"""
诊断总结报告
{'='*50}

1. 后端检查: {backend}
2. 字体缓存: {'正常' if cache_ok else '异常'}
3. 有效字体文件: {len(valid_fonts) if valid_fonts else 0} 个
4. 缓存刷新: {'成功' if cache_refreshed else '失败'}
5. 测试图像: {test_image if test_image else '生成失败'}
6. 修复脚本: {fixed_script if fixed_script else '修复失败'}

字体优先级测试结果:
{'-'*30}
"""
    
    for result in priority_results:
        status = '✓' if result['success'] else '✗'
        report += f"{status} {result['method']}: {result['actual_font']}\n"
    
    report += f"""

推荐解决方案:
{'-'*30}
1. 使用修复后的脚本: {fixed_script}
2. 如果问题仍然存在，尝试重启Python环境
3. 检查系统中Times New Roman字体的安装状态
4. 考虑使用替代字体（如DejaVu Serif）

技术细节:
{'-'*30}
- Matplotlib版本: {plt.matplotlib.__version__}
- Python版本: {sys.version}
- 操作系统: {os.name}

诊断完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # 保存报告
    report_file = f'字体诊断报告_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(report)
    print(f"\n完整报告已保存: {report_file}")
    
    return report_file

def main():
    """
    主函数：执行完整的深度字体诊断
    """
    print("Times New Roman字体问题深度诊断")
    print("=" * 50)
    
    # 生成完整诊断报告
    report_file = generate_diagnostic_report()
    
    print("\n" + "=" * 80)
    print("诊断完成！")
    print("=" * 80)
    print(f"详细报告: {report_file}")
    print("\n可能的解决方案:")
    print("1. 使用生成的修复版脚本")
    print("2. 重启Python环境后重新运行")
    print("3. 检查生成的字体显示测试图")
    print("4. 如果问题仍然存在，考虑重新安装Times New Roman字体")

if __name__ == "__main__":
    main()