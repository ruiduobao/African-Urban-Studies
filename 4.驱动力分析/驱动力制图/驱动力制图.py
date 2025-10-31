# -*- coding: utf-8 -*-
"""
驱动力分析结果可视化制图脚本
目的：基于XGBoost-SHAP分析结果，创建驱动因子重要性的多种可视化图表
作者：锐多宝 (ruiduobao)
日期：2025年1月
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import rcParams
import os
from datetime import datetime

# 设置中文字体和图表样式
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']  # 设置中文字体
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
except:
    # 如果中文字体不可用，使用英文
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    print("Warning: Chinese fonts not available, using English fonts")
sns.set_style("whitegrid")  # 设置图表风格

class DriverAnalysisVisualizer:
    """
    驱动力分析可视化类
    用于创建各种驱动因子重要性图表
    """
    
    def __init__(self, output_dir=None):
        """
        初始化可视化器
        
        参数:
        output_dir: 输出目录路径，如果为None则使用当前目录
        """
        if output_dir is None:
            self.output_dir = os.path.dirname(os.path.abspath(__file__))
        else:
            self.output_dir = output_dir
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 定义数据
        self.individual_data = {
            '排名': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            '驱动因子': ['累积扩张量', '人口总数', '年度趋势', '夜间灯光强度', '纬度', 
                      '平均温度', '经度', '年度趋势平方', '平均降水', '地形标准差'],
            '重要性': [1.000, 0.184, 0.068, 0.048, 0.048, 0.041, 0.037, 0.036, 0.032, 0.030],
            '类别': ['时间效应', '人口因子', '时间效应', '夜光因子', '区位因子', 
                   '气候因子', '区位因子', '时间效应', '气候因子', '地形因子']
        }
        
        self.category_data = {
            '类别': ['时间效应', '人口因子', '区位因子', '夜光因子', '气候因子', '地形因子'],
            '综合重要性': [1.104, 0.207, 0.122, 0.065, 0.088, 0.063],
            '占比(%)': [73.6, 13.8, 8.1, 4.3, 5.9, 4.2],
            '变量数': [3, 2, 4, 2, 3, 4],
            '平均重要性': [0.368, 0.104, 0.031, 0.033, 0.029, 0.016]
        }
        
        # 定义颜色方案
        self.colors = {
            '时间效应': '#FF6B6B',
            '人口因子': '#4ECDC4', 
            '区位因子': '#45B7D1',
            '夜光因子': '#96CEB4',
            '气候因子': '#FFEAA7',
            '地形因子': '#DDA0DD'
        }
        
        print(f"驱动力分析可视化器初始化完成，输出目录：{self.output_dir}")
    
    def create_individual_importance_chart(self):
        """
        创建个体驱动因子重要性排序条形图
        """
        print("正在创建个体驱动因子重要性排序图...")
        
        # 创建DataFrame
        df = pd.DataFrame(self.individual_data)
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 为每个类别分配颜色
        bar_colors = [self.colors[cat] for cat in df['类别']]
        
        # 创建水平条形图
        bars = ax.barh(range(len(df)), df['重要性'], color=bar_colors, alpha=0.8)
        
        # 设置y轴标签
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df['驱动因子'])
        
        # 设置标题和标签
        ax.set_title('驱动因子重要性排序（标准化扩张量模型）', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('SHAP重要性值', fontsize=12)
        ax.set_ylabel('驱动因子', fontsize=12)
        
        # 在条形图上添加数值标签
        for i, (bar, value) in enumerate(zip(bars, df['重要性'])):
            ax.text(value + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{value:.3f}', va='center', fontsize=10)
        
        # 创建图例
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.8) 
                          for color in self.colors.values()]
        ax.legend(legend_elements, self.colors.keys(), 
                 loc='lower right', fontsize=10)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图片
        output_path = os.path.join(self.output_dir, '驱动因子重要性排序.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"个体驱动因子重要性图已保存：{output_path}")
        
        plt.close()
    
    def create_category_pie_chart(self):
        """
        创建分类别驱动力重要性饼图
        """
        print("正在创建分类别驱动力重要性饼图...")
        
        # 创建DataFrame
        df = pd.DataFrame(self.category_data)
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 获取颜色
        pie_colors = [self.colors[cat] for cat in df['类别']]
        
        # 创建饼图
        wedges, texts, autotexts = ax.pie(df['占比(%)'], 
                                         labels=df['类别'],
                                         colors=pie_colors,
                                         autopct='%1.1f%%',
                                         startangle=90,
                                         explode=[0.05 if x == max(df['占比(%)']) else 0 for x in df['占比(%)']])
        
        # 设置标题
        ax.set_title('分类别驱动力重要性占比（标准化扩张量模型）', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # 美化文本
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(10)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图片
        output_path = os.path.join(self.output_dir, '分类别驱动力重要性饼图.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"分类别驱动力重要性饼图已保存：{output_path}")
        
        plt.close()
    
    def create_category_comparison_chart(self):
        """
        创建分类别驱动力对比条形图
        """
        print("正在创建分类别驱动力对比图...")
        
        # 创建DataFrame
        df = pd.DataFrame(self.category_data)
        
        # 创建子图
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 获取颜色
        bar_colors = [self.colors[cat] for cat in df['类别']]
        
        # 1. 综合重要性
        bars1 = ax1.bar(df['类别'], df['综合重要性'], color=bar_colors, alpha=0.8)
        ax1.set_title('综合重要性对比', fontsize=14, fontweight='bold')
        ax1.set_ylabel('综合重要性值')
        ax1.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, value in zip(bars1, df['综合重要性']):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        # 2. 占比百分比
        bars2 = ax2.bar(df['类别'], df['占比(%)'], color=bar_colors, alpha=0.8)
        ax2.set_title('重要性占比对比', fontsize=14, fontweight='bold')
        ax2.set_ylabel('占比 (%)')
        ax2.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, value in zip(bars2, df['占比(%)']):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{value:.1f}%', ha='center', va='bottom', fontsize=10)
        
        # 3. 变量数量
        bars3 = ax3.bar(df['类别'], df['变量数'], color=bar_colors, alpha=0.8)
        ax3.set_title('各类别变量数量', fontsize=14, fontweight='bold')
        ax3.set_ylabel('变量数量')
        ax3.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, value in zip(bars3, df['变量数']):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    f'{value}', ha='center', va='bottom', fontsize=10)
        
        # 4. 平均重要性
        bars4 = ax4.bar(df['类别'], df['平均重要性'], color=bar_colors, alpha=0.8)
        ax4.set_title('平均重要性对比', fontsize=14, fontweight='bold')
        ax4.set_ylabel('平均重要性值')
        ax4.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, value in zip(bars4, df['平均重要性']):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        # 设置总标题
        fig.suptitle('分类别驱动力全面对比分析', fontsize=16, fontweight='bold')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图片
        output_path = os.path.join(self.output_dir, '分类别驱动力对比分析.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"分类别驱动力对比图已保存：{output_path}")
        
        plt.close()
    
    def create_comprehensive_dashboard(self):
        """
        创建综合仪表板
        """
        print("正在创建综合分析仪表板...")
        
        # 创建大图
        fig = plt.figure(figsize=(20, 12))
        
        # 创建网格布局
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        
        # 1. 个体重要性（左上，占两列）
        ax1 = fig.add_subplot(gs[0, :2])
        df_individual = pd.DataFrame(self.individual_data)
        bar_colors = [self.colors[cat] for cat in df_individual['类别']]
        
        bars = ax1.barh(range(len(df_individual)), df_individual['重要性'], 
                       color=bar_colors, alpha=0.8)
        ax1.set_yticks(range(len(df_individual)))
        ax1.set_yticklabels(df_individual['驱动因子'])
        ax1.set_title('驱动因子重要性排序', fontsize=14, fontweight='bold')
        ax1.set_xlabel('SHAP重要性值')
        
        # 添加数值标签
        for i, (bar, value) in enumerate(zip(bars, df_individual['重要性'])):
            ax1.text(value + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', va='center', fontsize=9)
        
        # 2. 类别饼图（右上）
        ax2 = fig.add_subplot(gs[0, 2])
        df_category = pd.DataFrame(self.category_data)
        pie_colors = [self.colors[cat] for cat in df_category['类别']]
        
        wedges, texts, autotexts = ax2.pie(df_category['占比(%)'], 
                                          labels=df_category['类别'],
                                          colors=pie_colors,
                                          autopct='%1.1f%%',
                                          startangle=90)
        ax2.set_title('类别重要性占比', fontsize=14, fontweight='bold')
        
        # 3. 综合重要性对比（左下）
        ax3 = fig.add_subplot(gs[1, 0])
        bars3 = ax3.bar(df_category['类别'], df_category['综合重要性'], 
                       color=pie_colors, alpha=0.8)
        ax3.set_title('综合重要性', fontsize=12, fontweight='bold')
        ax3.set_ylabel('重要性值')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. 平均重要性对比（中下）
        ax4 = fig.add_subplot(gs[1, 1])
        bars4 = ax4.bar(df_category['类别'], df_category['平均重要性'], 
                       color=pie_colors, alpha=0.8)
        ax4.set_title('平均重要性', fontsize=12, fontweight='bold')
        ax4.set_ylabel('平均重要性值')
        ax4.tick_params(axis='x', rotation=45)
        
        # 5. 变量数量（右下）
        ax5 = fig.add_subplot(gs[1, 2])
        bars5 = ax5.bar(df_category['类别'], df_category['变量数'], 
                       color=pie_colors, alpha=0.8)
        ax5.set_title('变量数量', fontsize=12, fontweight='bold')
        ax5.set_ylabel('变量数')
        ax5.tick_params(axis='x', rotation=45)
        
        # 设置总标题
        fig.suptitle('非洲城市扩张驱动力分析综合仪表板', fontsize=18, fontweight='bold')
        
        # 保存图片
        output_path = os.path.join(self.output_dir, '驱动力分析综合仪表板.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"综合仪表板已保存：{output_path}")
        
        plt.close()
    
    def generate_all_charts(self):
        """
        生成所有图表
        """
        print("="*50)
        print("开始生成驱动力分析可视化图表")
        print(f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*50)
        
        try:
            # 生成各种图表
            self.create_individual_importance_chart()
            self.create_category_pie_chart()
            self.create_category_comparison_chart()
            self.create_comprehensive_dashboard()
            
            print("\n" + "="*50)
            print("所有图表生成完成！")
            print(f"输出目录：{self.output_dir}")
            print("="*50)
            
        except Exception as e:
            print(f"生成图表时出现错误：{str(e)}")
            raise

def main():
    """
    主函数
    """
    # 设置输出目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(current_dir, '输出图表')
    
    # 创建可视化器
    visualizer = DriverAnalysisVisualizer(output_dir)
    
    # 生成所有图表
    visualizer.generate_all_charts()

if __name__ == "__main__":
    main()