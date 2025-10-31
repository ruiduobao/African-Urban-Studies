#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
优化版完整数据集缺失值处理策略对比分析

目的：
1. 对比0填充和保留缺失值两种策略
2. 运行完整的DriverAnalysisSystem分析流程
3. 生成详细的对比报告
4. 优化输出，减少冗余信息

作者：锐多宝 (ruiduobao)
日期：2025-01-16
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入必要的模块
from config import Config
from data_processor import DataProcessor
from panel_data_builder import PanelDataBuilder
from model_analyzer import ModelAnalyzer
from utils import (
    setup_logging, handle_missing_values, validate_data_quality,
    calculate_statistics, safe_divide
)

class OptimizedCompleteComparison:
    """优化版完整数据集缺失值处理策略对比分析类"""
    
    def __init__(self, output_dir: str = "outputs/optimized_complete_comparison"):
        """初始化对比分析器
        
        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.output_dir / "comparison.log", encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # 存储结果
        self.results = {
            'zero_fill': {},
            'keep_nan': {},
            'comparison': {}
        }
        
        # 策略配置
        self.strategies = {
            'zero_fill': {
                'name': '0填充策略',
                'description': '将所有缺失值填充为0'
            },
            'keep_nan': {
                'name': '保留缺失值策略', 
                'description': '保留缺失值，不进行填充'
            }
        }
    
    def run_strategy_analysis(self, strategy: str) -> dict:
        """运行单个策略的完整分析流程
        
        Args:
            strategy: 策略名称 ('zero_fill' 或 'keep_nan')
            
        Returns:
            分析结果字典
        """
        self.logger.info(f"\n开始 {self.strategies[strategy]['name']} 分析")
        self.logger.info("=" * 80)
        
        try:
            # 创建策略输出目录
            strategy_output_dir = self.output_dir / strategy
            strategy_output_dir.mkdir(exist_ok=True)
            
            # 初始化配置和数据处理器
            config = Config()
            data_processor = DataProcessor(config_obj=config)
            
            # 加载原始数据
            self.logger.info("步骤1: 加载数据")
            raw_data = data_processor.load_data()
            
            # 数据质量验证
            self.logger.info("步骤2: 数据质量验证")
            quality_report = data_processor.validate_data()
            
            # 应用缺失值处理策略
            self.logger.info(f"步骤3: 应用{self.strategies[strategy]['name']}")
            if strategy == 'zero_fill':
                # 0填充策略：将所有数值型缺失值填充为0
                processed_data = raw_data.copy()
                numeric_columns = processed_data.select_dtypes(include=[np.number]).columns
                processed_data[numeric_columns] = processed_data[numeric_columns].fillna(0)
                self.logger.info(f"已对 {len(numeric_columns)} 个数值列进行0填充")
            else:
                # 保留缺失值策略：不进行填充
                processed_data = raw_data.copy()
                self.logger.info("保留原始缺失值，不进行填充")
            
            # 数据预处理
            self.logger.info("步骤4: 数据预处理")
            processor = DataProcessor()
            processed_data = processor.process_data(processed_data)
            
            # 面板数据构建
            self.logger.info("步骤5: 面板数据构建")
            panel_builder = PanelDataBuilder(config_obj=config)
            panel_data = panel_builder.build_panel_data(processed_data)
            
            # XGBoost分析
            self.logger.info("步骤6: XGBoost分析")
            model_analyzer = ModelAnalyzer(config_obj=config)
            xgb_results = model_analyzer.run_xgboost_analysis(
                panel_data, 
                output_dir=strategy_output_dir
            )
            
            # 面板回归分析
            self.logger.info("步骤7: 面板回归分析")
            panel_results = panel_builder.run_panel_regression(
                panel_data,
                target_vars=['expansion', 'log_expansion'],
                model_types=['pooled', 'fixed', 'random']
            )
            
            # 汇总结果
            strategy_results = {
                'strategy_name': self.strategies[strategy]['name'],
                'data_quality': {
                    'total_samples': len(processed_data),
                    'missing_ratio': processed_data.isnull().sum().sum() / (len(processed_data) * len(processed_data.columns)),
                    'complete_samples': len(processed_data.dropna()),
                    'complete_ratio': len(processed_data.dropna()) / len(processed_data)
                },
                'xgboost_results': xgb_results if xgb_results else {},
                'panel_results': panel_results if panel_results else {},
                'processing_time': datetime.now().isoformat()
            }
            
            self.logger.info(f"{self.strategies[strategy]['name']} 分析完成")
            return strategy_results
            
        except Exception as e:
            self.logger.error(f"{self.strategies[strategy]['name']} 分析失败: {str(e)}")
            return {
                'strategy_name': self.strategies[strategy]['name'],
                'error': str(e),
                'processing_time': datetime.now().isoformat()
            }
    
    def compare_strategies(self) -> dict:
        """对比两种策略的结果
        
        Returns:
            对比结果字典
        """
        self.logger.info("\n开始策略对比分析")
        self.logger.info("=" * 80)
        
        comparison = {
            'data_quality_comparison': {},
            'model_performance_comparison': {},
            'feature_importance_comparison': {},
            'recommendations': []
        }
        
        # 数据质量对比
        if 'data_quality' in self.results['zero_fill'] and 'data_quality' in self.results['keep_nan']:
            zero_quality = self.results['zero_fill']['data_quality']
            nan_quality = self.results['keep_nan']['data_quality']
            
            comparison['data_quality_comparison'] = {
                'zero_fill': {
                    'total_samples': zero_quality.get('total_samples', 0),
                    'complete_samples': zero_quality.get('complete_samples', 0),
                    'complete_ratio': zero_quality.get('complete_ratio', 0),
                    'missing_ratio': zero_quality.get('missing_ratio', 0)
                },
                'keep_nan': {
                    'total_samples': nan_quality.get('total_samples', 0),
                    'complete_samples': nan_quality.get('complete_samples', 0),
                    'complete_ratio': nan_quality.get('complete_ratio', 0),
                    'missing_ratio': nan_quality.get('missing_ratio', 0)
                }
            }
        
        # 模型性能对比
        zero_xgb = self.results['zero_fill'].get('xgboost_results', {})
        nan_xgb = self.results['keep_nan'].get('xgboost_results', {})
        
        if zero_xgb and nan_xgb:
            comparison['model_performance_comparison'] = {
                'zero_fill_performance': zero_xgb.get('model_performance', {}),
                'keep_nan_performance': nan_xgb.get('model_performance', {})
            }
        
        # 生成建议
        recommendations = [
            "基于完整数据集的缺失值处理策略对比分析",
            "两种策略各有优劣，建议根据具体分析目标选择：",
            "- 0填充策略：适用于需要完整数据集的分析",
            "- 保留缺失值策略：适用于需要保持数据原始性的分析",
            "详细的性能指标请参考生成的报告文件"
        ]
        
        comparison['recommendations'] = recommendations
        
        return comparison
    
    def generate_reports(self):
        """生成对比报告"""
        self.logger.info("\n生成对比报告")
        self.logger.info("-" * 50)
        
        # 生成文本报告
        report_content = self._generate_text_report()
        report_file = self.output_dir / "optimized_complete_comparison_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        self.logger.info(f"文本报告已保存: {report_file}")
        
        # 生成JSON报告
        json_file = self.output_dir / "optimized_complete_comparison_results.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        self.logger.info(f"JSON报告已保存: {json_file}")
        
        # 生成CSV对比表
        self._generate_csv_reports()
    
    def _generate_text_report(self) -> str:
        """生成文本格式的对比报告"""
        report = []
        report.append("优化版完整数据集缺失值处理策略对比分析报告")
        report.append("=" * 60)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # 策略概述
        report.append("策略概述:")
        for strategy, info in self.strategies.items():
            report.append(f"- {info['name']}: {info['description']}")
        report.append("")
        
        # 数据质量对比
        if 'data_quality_comparison' in self.results['comparison']:
            report.append("数据质量对比:")
            comparison = self.results['comparison']['data_quality_comparison']
            
            for strategy in ['zero_fill', 'keep_nan']:
                if strategy in comparison:
                    data = comparison[strategy]
                    strategy_name = self.strategies[strategy]['name']
                    report.append(f"\n{strategy_name}:")
                    report.append(f"  - 总样本数: {data.get('total_samples', 'N/A')}")
                    report.append(f"  - 完整样本数: {data.get('complete_samples', 'N/A')}")
                    report.append(f"  - 完整样本比例: {data.get('complete_ratio', 0):.2%}")
                    report.append(f"  - 缺失值比例: {data.get('missing_ratio', 0):.2%}")
        
        # 建议
        if 'recommendations' in self.results['comparison']:
            report.append("\n分析建议:")
            for rec in self.results['comparison']['recommendations']:
                report.append(f"- {rec}")
        
        report.append("\n注意事项:")
        report.append("- 本次分析使用了完整数据集")
        report.append("- 详细的模型性能指标请查看JSON报告")
        report.append("- 建议结合具体业务需求选择合适的策略")
        
        return "\n".join(report)
    
    def _generate_csv_reports(self):
        """生成CSV格式的对比表"""
        # 数据质量对比表
        if 'data_quality_comparison' in self.results['comparison']:
            comparison = self.results['comparison']['data_quality_comparison']
            
            quality_data = []
            for strategy in ['zero_fill', 'keep_nan']:
                if strategy in comparison:
                    data = comparison[strategy]
                    quality_data.append({
                        'strategy': self.strategies[strategy]['name'],
                        'total_samples': data.get('total_samples', 0),
                        'complete_samples': data.get('complete_samples', 0),
                        'complete_ratio': data.get('complete_ratio', 0),
                        'missing_ratio': data.get('missing_ratio', 0)
                    })
            
            if quality_data:
                quality_df = pd.DataFrame(quality_data)
                quality_file = self.output_dir / "optimized_data_quality_comparison.csv"
                quality_df.to_csv(quality_file, index=False, encoding='utf-8-sig')
                self.logger.info(f"数据质量对比表已保存: {quality_file}")
    
    def run_complete_comparison(self):
        """运行完整的对比分析"""
        self.logger.info("开始优化版完整数据集缺失值处理策略对比分析")
        self.logger.info("=" * 80)
        
        # 运行两种策略的分析
        for strategy in ['zero_fill', 'keep_nan']:
            self.results[strategy] = self.run_strategy_analysis(strategy)
        
        # 对比分析
        self.results['comparison'] = self.compare_strategies()
        
        # 生成报告
        self.generate_reports()
        
        self.logger.info("\n优化版完整数据集缺失值处理策略对比分析完成")
        self.logger.info("=" * 80)
        
        # 输出主要发现
        print("\n对比分析完成！")
        print(f"详细结果已保存在: {self.output_dir}")
        
        # 显示主要发现
        if 'data_quality_comparison' in self.results['comparison']:
            comparison = self.results['comparison']['data_quality_comparison']
            print("\n主要发现:")
            
            for strategy in ['zero_fill', 'keep_nan']:
                if strategy in comparison:
                    data = comparison[strategy]
                    strategy_name = self.strategies[strategy]['name']
                    total = data.get('total_samples', 0)
                    complete_ratio = data.get('complete_ratio', 0)
                    print(f"- {strategy_name}: 总样本 {total:,}, 完整样本比例 {complete_ratio:.2%}")
        
        print("\n建议:")
        print("- 详细的性能对比请查看生成的报告文件")
        print("- 根据具体分析目标选择合适的缺失值处理策略")

def main():
    """主函数"""
    try:
        # 创建对比分析器
        comparator = OptimizedCompleteComparison()
        
        # 运行完整对比分析
        comparator.run_complete_comparison()
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()