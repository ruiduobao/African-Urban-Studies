#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整数据集缺失值处理策略对比分析脚本

目的：
1. 使用完整数据集（不采样）进行缺失值处理策略对比
2. 运行完整的DriverAnalysisSystem分析流程
3. 对比0填充和保留缺失值两种策略的所有分析结果
4. 生成详细的对比报告

作者: 锐多宝 (ruiduobao)
日期: 2025-08-06
"""

import os
import sys
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入必要的模块
from utils import handle_missing_values
from data_processor import DataProcessor
from panel_data_builder import PanelDataBuilder
from model_analyzer import ModelAnalyzer
from config import Config

class CompleteDatasetComparison:
    """
    完整数据集缺失值处理策略对比分析类
    """
    
    def __init__(self, output_dir="outputs/complete_dataset_comparison"):
        """
        初始化对比分析器
        
        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = output_dir
        self.setup_logging()
        self.create_output_directory()
        
        # 存储两种策略的分析结果
        self.results = {
            'zero_fill': {},
            'keep_nan': {}
        }
        
    def setup_logging(self):
        """
        设置日志记录
        """
        # 创建输出目录（如果不存在）
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 设置日志格式
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        # 配置日志记录器
        self.logger = logging.getLogger('CompleteDatasetComparison')
        self.logger.setLevel(logging.INFO)
        
        # 清除现有的处理器
        self.logger.handlers.clear()
        
        # 创建文件处理器
        log_file = os.path.join(self.output_dir, 'complete_comparison.log')
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(log_format))
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter(log_format))
        
        # 添加处理器到日志记录器
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
    def create_output_directory(self):
        """
        创建输出目录结构
        """
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'zero_fill'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, 'keep_nan'), exist_ok=True)
        
    def run_complete_analysis(self, strategy_name, missing_strategy):
        """
        运行完整的DriverAnalysisSystem分析流程
        
        Args:
            strategy_name: 策略名称 ('zero_fill' 或 'keep_nan')
            missing_strategy: 缺失值处理策略
            
        Returns:
            dict: 分析结果字典
        """
        self.logger.info(f"\n开始 {strategy_name} 策略的完整分析流程")
        self.logger.info("=" * 80)
        
        results = {}
        strategy_output_dir = os.path.join(self.output_dir, strategy_name)
        
        try:
            # 步骤1: 数据加载和预处理
            self.logger.info("\n步骤1: 数据加载和预处理")
            self.logger.info("-" * 50)
            
            # 初始化配置和数据处理器
            config = Config()
            data_processor = DataProcessor(config_obj=config)
            
            # 加载原始数据
            self.logger.info("加载原始数据...")
            data = data_processor.load_data()
            self.logger.info(f"原始数据形状: {data.shape}")
            
            # 处理缺失值
            self.logger.info(f"使用 {missing_strategy} 策略处理缺失值...")
            if missing_strategy == 'zero':
                # 对于0填充策略，使用mean策略但手动设置为0
                processed_data = handle_missing_values(data, strategy='mean')
                # 将所有数值列的缺失值填充为0
                numeric_cols = processed_data.select_dtypes(include=[np.number]).columns
                for col in numeric_cols:
                    processed_data[col] = processed_data[col].fillna(0)
            else:
                processed_data = handle_missing_values(data, strategy=missing_strategy)
            self.logger.info(f"处理后数据形状: {processed_data.shape}")
            
            # 数据质量统计
            total_cells = processed_data.shape[0] * processed_data.shape[1]
            missing_cells = processed_data.isnull().sum().sum()
            missing_percentage = (missing_cells / total_cells) * 100
            
            results['data_quality'] = {
                'total_samples': len(processed_data),
                'total_features': processed_data.shape[1],
                'missing_cells': int(missing_cells),
                'missing_percentage': missing_percentage,
                'complete_samples': len(processed_data.dropna()),
                'complete_sample_percentage': (len(processed_data.dropna()) / len(processed_data)) * 100
            }
            
            self.logger.info(f"数据质量统计:")
            self.logger.info(f"  - 总样本数: {results['data_quality']['total_samples']}")
            self.logger.info(f"  - 总特征数: {results['data_quality']['total_features']}")
            self.logger.info(f"  - 缺失值比例: {missing_percentage:.2f}%")
            self.logger.info(f"  - 完整样本比例: {results['data_quality']['complete_sample_percentage']:.2f}%")
            
            # 步骤2: 数据处理和特征工程
            self.logger.info("\n步骤2: 数据处理和特征工程")
            self.logger.info("-" * 50)
            
            processor = DataProcessor()
            processed_data = processor.process_data(processed_data)
            
            # 步骤3: 面板数据构建
            self.logger.info("\n步骤3: 面板数据构建")
            self.logger.info("-" * 50)
            
            panel_builder = PanelDataBuilder(output_dir=strategy_output_dir)
            panel_data = panel_builder.build_panel_data(processed_data)
            
            results['panel_data_info'] = {
                'panel_shape': panel_data.shape,
                'time_periods': len(panel_data['year'].unique()),
                'cities': len(panel_data['city_id'].unique())
            }
            
            self.logger.info(f"面板数据信息:")
            self.logger.info(f"  - 面板数据形状: {results['panel_data_info']['panel_shape']}")
            self.logger.info(f"  - 时间期数: {results['panel_data_info']['time_periods']}")
            self.logger.info(f"  - 城市数量: {results['panel_data_info']['cities']}")
            
            # 步骤4: XGBoost模型分析
            self.logger.info("\n步骤4: XGBoost模型分析")
            self.logger.info("-" * 50)
            
            model_analyzer = ModelAnalyzer(output_dir=strategy_output_dir)
            
            # 分析expansion目标变量
            self.logger.info("分析expansion目标变量...")
            expansion_results = model_analyzer.run_xgboost_analysis(
                panel_data, 'expansion', f'{strategy_name}_expansion'
            )
            results['xgboost_expansion'] = expansion_results
            
            # 分析log_expansion目标变量
            self.logger.info("分析log_expansion目标变量...")
            log_expansion_results = model_analyzer.run_xgboost_analysis(
                panel_data, 'log_expansion', f'{strategy_name}_log_expansion'
            )
            results['xgboost_log_expansion'] = log_expansion_results
            
            # 步骤5: 面板回归分析
            self.logger.info("\n步骤5: 面板回归分析")
            self.logger.info("-" * 50)
            
            # 使用PanelDataBuilder进行面板回归分析
            # 准备自变量列表（排除目标变量和ID列）
            exclude_cols = ['expansion', 'log_expansion', 'old_fid', 'city_id', 'year', 'City_ID']
            independent_vars = [col for col in panel_data.columns if col not in exclude_cols and panel_data[col].dtype in ['int64', 'float64']]
            
            # 限制变量数量以避免过拟合
            if len(independent_vars) > 20:
                # 选择前20个变量
                independent_vars = independent_vars[:20]
            
            try:
                # expansion面板回归
                self.logger.info("进行expansion面板回归分析...")
                panel_expansion_results = panel_builder.run_panel_regression(
                    dependent_var='expansion',
                    independent_vars=independent_vars,
                    model_type='fixed'
                )
                results['panel_expansion'] = panel_expansion_results
            except Exception as e:
                self.logger.error(f"expansion面板回归分析失败: {str(e)}")
                results['panel_expansion'] = {'error': str(e)}
            
            try:
                # log_expansion面板回归
                self.logger.info("进行log_expansion面板回归分析...")
                panel_log_expansion_results = panel_builder.run_panel_regression(
                    dependent_var='log_expansion',
                    independent_vars=independent_vars,
                    model_type='fixed'
                )
                results['panel_log_expansion'] = panel_log_expansion_results
            except Exception as e:
                self.logger.error(f"log_expansion面板回归分析失败: {str(e)}")
                results['panel_log_expansion'] = {'error': str(e)}
            
            self.logger.info(f"\n{strategy_name} 策略分析完成")
            
        except Exception as e:
            self.logger.error(f"{strategy_name} 策略分析失败: {str(e)}")
            results['error'] = str(e)
            
        return results
    
    def compare_strategies(self):
        """
        对比两种策略的分析结果
        """
        self.logger.info("\n步骤6: 策略对比分析")
        self.logger.info("=" * 80)
        
        comparison = {}
        
        # 数据质量对比
        if 'data_quality' in self.results['zero_fill'] and 'data_quality' in self.results['keep_nan']:
            comparison['data_quality'] = {
                'zero_fill': self.results['zero_fill']['data_quality'],
                'keep_nan': self.results['keep_nan']['data_quality']
            }
        
        # XGBoost模型性能对比
        comparison['model_performance'] = {}
        
        for target in ['expansion', 'log_expansion']:
            xgb_key = f'xgboost_{target}'
            if xgb_key in self.results['zero_fill'] and xgb_key in self.results['keep_nan']:
                comparison['model_performance'][target] = {
                    'zero_fill': self.results['zero_fill'][xgb_key],
                    'keep_nan': self.results['keep_nan'][xgb_key]
                }
        
        # 面板回归结果对比
        comparison['panel_regression'] = {}
        
        for target in ['expansion', 'log_expansion']:
            panel_key = f'panel_{target}'
            if panel_key in self.results['zero_fill'] and panel_key in self.results['keep_nan']:
                comparison['panel_regression'][target] = {
                    'zero_fill': self.results['zero_fill'][panel_key],
                    'keep_nan': self.results['keep_nan'][panel_key]
                }
        
        return comparison
    
    def generate_reports(self, comparison):
        """
        生成对比报告
        
        Args:
            comparison: 对比结果字典
        """
        self.logger.info("\n步骤7: 生成报告")
        self.logger.info("-" * 50)
        
        # 生成文本报告
        self.generate_text_report(comparison)
        
        # 生成JSON报告
        self.generate_json_report(comparison)
        
        # 生成CSV对比表
        self.generate_csv_reports(comparison)
        
        self.logger.info("报告生成完成")
    
    def generate_text_report(self, comparison):
        """
        生成文本格式的对比报告
        """
        report_path = os.path.join(self.output_dir, 'complete_comparison_report.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("非洲城市发展驱动力分析 - 完整数据集缺失值处理策略对比报告\n")
            f.write("=" * 80 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("使用完整数据集进行分析\n\n")
            
            f.write("1. 对比概述\n")
            f.write("-" * 40 + "\n")
            f.write("本次对比测试了两种缺失值处理策略：\n")
            f.write("  - 策略1: 0填充 (zero_fill) - 将缺失值填充为0\n")
            f.write("  - 策略2: 保留缺失值 (keep_nan) - 保留缺失值\n\n")
            
            # 数据质量对比
            if 'data_quality' in comparison:
                f.write("2. 数据质量对比\n")
                f.write("-" * 40 + "\n")
                
                for strategy in ['zero_fill', 'keep_nan']:
                    if strategy in comparison['data_quality']:
                        dq = comparison['data_quality'][strategy]
                        strategy_name = "0填充策略" if strategy == 'zero_fill' else "保留缺失值策略"
                        f.write(f"{strategy_name}:\n")
                        f.write(f"  - 总样本数: {dq['total_samples']:,}\n")
                        f.write(f"  - 总特征数: {dq['total_features']}\n")
                        f.write(f"  - 缺失值比例: {dq['missing_percentage']:.2f}%\n")
                        f.write(f"  - 完整样本数: {dq['complete_samples']:,}\n")
                        f.write(f"  - 完整样本比例: {dq['complete_sample_percentage']:.2f}%\n\n")
            
            # XGBoost模型性能对比
            if 'model_performance' in comparison:
                f.write("3. XGBoost模型性能对比\n")
                f.write("-" * 40 + "\n")
                
                for target in comparison['model_performance']:
                    f.write(f"目标变量: {target}\n")
                    
                    for strategy in ['zero_fill', 'keep_nan']:
                        if strategy in comparison['model_performance'][target]:
                            perf = comparison['model_performance'][target][strategy]
                            strategy_name = "0填充策略" if strategy == 'zero_fill' else "保留缺失值策略"
                            f.write(f"  {strategy_name}:\n")
                            
                            if 'test_r2' in perf:
                                f.write(f"    - 测试集R²: {perf['test_r2']:.4f}\n")
                            if 'test_rmse' in perf:
                                f.write(f"    - 测试集RMSE: {perf['test_rmse']:.4f}\n")
                            if 'cv_r2_mean' in perf:
                                f.write(f"    - 交叉验证R²均值: {perf['cv_r2_mean']:.4f}\n")
                            if 'cv_r2_std' in perf:
                                f.write(f"    - 交叉验证R²标准差: {perf['cv_r2_std']:.4f}\n")
                    f.write("\n")
            
            # 面板回归结果对比
            if 'panel_regression' in comparison:
                f.write("4. 面板回归结果对比\n")
                f.write("-" * 40 + "\n")
                
                for target in comparison['panel_regression']:
                    f.write(f"目标变量: {target}\n")
                    
                    for strategy in ['zero_fill', 'keep_nan']:
                        if strategy in comparison['panel_regression'][target]:
                            panel = comparison['panel_regression'][target][strategy]
                            strategy_name = "0填充策略" if strategy == 'zero_fill' else "保留缺失值策略"
                            f.write(f"  {strategy_name}:\n")
                            
                            if 'r_squared' in panel:
                                f.write(f"    - R²: {panel['r_squared']:.4f}\n")
                            if 'f_statistic' in panel:
                                f.write(f"    - F统计量: {panel['f_statistic']:.4f}\n")
                            if 'observations' in panel:
                                f.write(f"    - 观测数: {panel['observations']}\n")
                    f.write("\n")
            
            f.write("5. 主要发现和建议\n")
            f.write("-" * 40 + "\n")
            f.write("基于完整数据集的分析结果，两种缺失值处理策略各有优劣。\n")
            f.write("建议根据具体的分析目标和数据特征选择合适的策略。\n\n")
            f.write("注意: 本次分析使用了完整数据集。\n")
        
        self.logger.info(f"文本报告已保存: {report_path}")
    
    def generate_json_report(self, comparison):
        """
        生成JSON格式的对比报告
        """
        report_path = os.path.join(self.output_dir, 'complete_comparison_results.json')
        
        report_data = {
            'metadata': {
                'generation_time': datetime.now().isoformat(),
                'analysis_type': 'complete_dataset_missing_value_comparison',
                'strategies': ['zero_fill', 'keep_nan']
            },
            'comparison_results': comparison,
            'full_results': self.results
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)
        
        self.logger.info(f"JSON报告已保存: {report_path}")
    
    def generate_csv_reports(self, comparison):
        """
        生成CSV格式的对比表
        """
        # 数据质量对比表
        if 'data_quality' in comparison:
            dq_data = []
            for strategy, data in comparison['data_quality'].items():
                dq_data.append({
                    'strategy': strategy,
                    'total_samples': data['total_samples'],
                    'total_features': data['total_features'],
                    'missing_percentage': data['missing_percentage'],
                    'complete_samples': data['complete_samples'],
                    'complete_sample_percentage': data['complete_sample_percentage']
                })
            
            dq_df = pd.DataFrame(dq_data)
            dq_path = os.path.join(self.output_dir, 'complete_data_quality_comparison.csv')
            dq_df.to_csv(dq_path, index=False, encoding='utf-8')
            self.logger.info(f"数据质量对比表已保存: {dq_path}")
        
        # 模型性能对比表
        if 'model_performance' in comparison:
            perf_data = []
            for target, strategies in comparison['model_performance'].items():
                for strategy, metrics in strategies.items():
                    row = {
                        'target_variable': target,
                        'strategy': strategy
                    }
                    row.update(metrics)
                    perf_data.append(row)
            
            if perf_data:
                perf_df = pd.DataFrame(perf_data)
                perf_path = os.path.join(self.output_dir, 'complete_model_performance_comparison.csv')
                perf_df.to_csv(perf_path, index=False, encoding='utf-8')
                self.logger.info(f"模型性能对比表已保存: {perf_path}")
    
    def run_comparison(self):
        """
        运行完整的对比分析
        """
        self.logger.info("\n开始完整数据集缺失值处理策略对比分析")
        self.logger.info("=" * 80)
        
        # 运行0填充策略分析
        self.results['zero_fill'] = self.run_complete_analysis('zero_fill', 'zero')
        
        # 运行保留缺失值策略分析
        self.results['keep_nan'] = self.run_complete_analysis('keep_nan', 'keep_nan')
        
        # 对比分析
        comparison = self.compare_strategies()
        
        # 生成报告
        self.generate_reports(comparison)
        
        self.logger.info("\n完整数据集缺失值处理策略对比分析完成")
        self.logger.info("=" * 80)
        
        return comparison

def main():
    """
    主函数
    """
    try:
        # 创建对比分析器
        comparator = CompleteDatasetComparison()
        
        # 运行对比分析
        results = comparator.run_comparison()
        
        print("\n对比分析完成！")
        print(f"详细结果已保存在: {comparator.output_dir}")
        
        # 输出主要发现
        if 'data_quality' in results:
            print("\n主要发现:")
            zero_fill_dq = results['data_quality']['zero_fill']
            keep_nan_dq = results['data_quality']['keep_nan']
            
            print(f"- 0填充策略: 总样本 {zero_fill_dq['total_samples']:,}, 完整样本比例 {zero_fill_dq['complete_sample_percentage']:.2f}%")
            print(f"- 保留缺失值策略: 总样本 {keep_nan_dq['total_samples']:,}, 完整样本比例 {keep_nan_dq['complete_sample_percentage']:.2f}%")
        
        print("\n建议:")
        print("- 详细的性能对比请查看生成的报告文件")
        print("- 根据具体分析目标选择合适的缺失值处理策略")
        
    except Exception as e:
        print(f"分析过程中出现错误: {str(e)}")
        raise

if __name__ == "__main__":
    main()