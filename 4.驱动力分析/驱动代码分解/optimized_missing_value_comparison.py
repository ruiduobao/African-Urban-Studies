# -*- coding: utf-8 -*-
"""
优化的缺失值处理策略对比脚本

本脚本的目的：
1. 使用较小的数据集进行快速对比测试
2. 对比两种缺失值处理策略：0填充 vs 保留缺失值
3. 运行完整的DriverAnalysisSystem分析流程
4. 生成详细的对比报告

作者: 锐多宝 (ruiduobao)
创建时间: 2025年
"""

import sys
import logging
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from datetime import datetime
import json
import copy

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入自定义模块
from config import Config
from utils import setup_logging, load_data_safely, memory_usage_check
from data_processor import DataProcessor
from panel_data_builder import PanelDataBuilder
from model_analyzer import ModelAnalyzer
from visualization import Visualizer
from main import DriverAnalysisSystem

# 忽略警告
warnings.filterwarnings('ignore')

class OptimizedMissingValueComparison:
    """优化的缺失值处理策略对比类"""
    
    def __init__(self, sample_size: int = 1000):
        """初始化对比系统
        
        Args:
            sample_size: 采样城市数量，用于快速测试
        """
        self.logger = self._setup_logger()
        self.sample_size = sample_size
        self.results = {
            'zero_fill': {},  # 0填充策略结果
            'keep_nan': {},   # 保留缺失值策略结果
            'comparison': {}  # 对比结果
        }
        
        # 创建输出目录
        self.output_dir = Path('outputs/optimized_missing_value_comparison')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"优化缺失值处理策略对比系统初始化完成，采样大小: {sample_size}")
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger('OptimizedMissingValueComparison')
        logger.setLevel(logging.INFO)
        
        # 创建文件处理器
        log_file = Path('outputs/optimized_missing_value_comparison/comparison.log')
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # 创建格式器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加处理器
        if not logger.handlers:
            logger.addHandler(file_handler)
            logger.addHandler(console_handler)
        
        return logger
    
    def run_optimized_comparison(self, data_file: Optional[str] = None) -> Dict:
        """运行优化的对比分析
        
        Args:
            data_file: 数据文件路径
        
        Returns:
            完整的对比结果字典
        """
        try:
            self.logger.info("开始优化的缺失值处理策略对比分析")
            self.logger.info("=" * 80)
            
            # 1. 预处理数据，创建采样数据集
            self.logger.info("\n步骤1: 创建采样数据集")
            self.logger.info("-" * 50)
            sampled_data = self._create_sample_dataset(data_file)
            
            # 2. 运行0填充策略的分析
            self.logger.info("\n步骤2: 运行0填充策略的分析")
            self.logger.info("-" * 50)
            self.results['zero_fill'] = self._run_strategy_analysis(
                strategy='zero_fill', 
                data=sampled_data
            )
            
            # 3. 运行保留缺失值策略的分析
            self.logger.info("\n步骤3: 运行保留缺失值策略的分析")
            self.logger.info("-" * 50)
            self.results['keep_nan'] = self._run_strategy_analysis(
                strategy='keep_nan', 
                data=sampled_data
            )
            
            # 4. 对比分析结果
            self.logger.info("\n步骤4: 对比分析结果")
            self.logger.info("-" * 50)
            self.results['comparison'] = self._compare_results()
            
            # 5. 生成详细报告
            self.logger.info("\n步骤5: 生成详细报告")
            self.logger.info("-" * 50)
            self._generate_comprehensive_report()
            
            self.logger.info("\n优化的缺失值处理策略对比分析完成")
            self.logger.info("=" * 80)
            
            return self.results
            
        except Exception as e:
            self.logger.error(f"对比分析失败: {e}")
            self.logger.error(f"错误详情: {traceback.format_exc()}")
            raise
    
    def _create_sample_dataset(self, data_file: Optional[str] = None) -> pd.DataFrame:
        """创建采样数据集
        
        Args:
            data_file: 数据文件路径
        
        Returns:
            采样后的数据集
        """
        try:
            self.logger.info(f"创建采样数据集，目标大小: {self.sample_size} 个城市")
            
            # 创建临时配置
            config = Config()
            
            # 创建数据处理器
            processor = DataProcessor(config)
            
            # 加载原始数据
            raw_data = processor.load_data(data_file)
            self.logger.info(f"原始数据形状: {raw_data.shape}")
            
            # 随机采样城市
            unique_cities = raw_data['old_fid'].unique()
            self.logger.info(f"总城市数: {len(unique_cities)}")
            
            if len(unique_cities) > self.sample_size:
                np.random.seed(42)  # 确保可重复性
                sampled_cities = np.random.choice(
                    unique_cities, 
                    size=self.sample_size, 
                    replace=False
                )
                sampled_data = raw_data[raw_data['old_fid'].isin(sampled_cities)].copy()
                self.logger.info(f"采样后数据形状: {sampled_data.shape}")
            else:
                sampled_data = raw_data.copy()
                self.logger.info("城市数量小于采样大小，使用全部数据")
            
            # 保存采样数据
            sample_path = self.output_dir / 'sampled_data.csv'
            sampled_data.to_csv(sample_path, index=False, encoding='utf-8-sig')
            self.logger.info(f"采样数据已保存: {sample_path}")
            
            return sampled_data
            
        except Exception as e:
            self.logger.error(f"创建采样数据集失败: {e}")
            raise
    
    def _run_strategy_analysis(self, strategy: str, data: pd.DataFrame) -> Dict:
        """使用指定策略运行分析
        
        Args:
            strategy: 缺失值处理策略 ('zero_fill' 或 'keep_nan')
            data: 输入数据
        
        Returns:
            分析结果字典
        """
        try:
            self.logger.info(f"开始使用 {strategy} 策略进行分析")
            
            # 创建策略特定的配置
            config = self._create_strategy_config(strategy)
            
            # 创建策略特定的输出目录
            strategy_output_dir = self.output_dir / strategy
            strategy_output_dir.mkdir(parents=True, exist_ok=True)
            config.output_dir = strategy_output_dir
            
            # 创建数据处理器
            processor = DataProcessor(config)
            
            # 设置原始数据
            processor.raw_data = data.copy()
            
            # 数据预处理
            self.logger.info("开始数据预处理")
            
            # 数据清洗
            cleaned_data = processor.clean_data()
            self.logger.info(f"清洗后数据形状: {cleaned_data.shape}")
            
            # 特征工程
            feature_data = processor.create_features()
            self.logger.info(f"特征工程后数据形状: {feature_data.shape}")
            
            # 特征分类
            feature_categories = processor.categorize_features_by_type()
            
            # 运行XGBoost分析
            results = self._run_xgboost_analysis(processor, config)
            
            # 添加策略信息
            results['strategy'] = strategy
            results['config'] = {
                'missing_value_strategy': config.missing_value_strategy,
                'sample_size': len(data['old_fid'].unique()),
                'total_records': len(feature_data)
            }
            results['feature_categories'] = feature_categories
            results['processed_data'] = feature_data
            
            self.logger.info(f"{strategy} 策略分析完成")
            
            return results
            
        except Exception as e:
            self.logger.error(f"{strategy} 策略分析失败: {e}")
            self.logger.error(f"错误详情: {traceback.format_exc()}")
            return {'error': str(e), 'strategy': strategy}
    
    def _create_strategy_config(self, strategy: str) -> Config:
        """创建策略特定的配置
        
        Args:
            strategy: 缺失值处理策略
        
        Returns:
            配置对象
        """
        # 创建配置副本
        config = Config()
        
        # 设置缺失值处理策略
        if strategy == 'zero_fill':
            config.missing_value_strategy = 'zero_fill'
        elif strategy == 'keep_nan':
            config.missing_value_strategy = 'keep_nan'
        else:
            raise ValueError(f"不支持的策略: {strategy}")
        
        return config
    
    def _run_xgboost_analysis(self, processor: DataProcessor, config: Config) -> Dict:
        """运行XGBoost分析
        
        Args:
            processor: 数据处理器
            config: 配置对象
        
        Returns:
            分析结果
        """
        try:
            self.logger.info("开始XGBoost模型分析")
            
            # 创建模型分析器
            analyzer = ModelAnalyzer(config)
            
            # 分析结果
            model_results = {}
            
            # 分析每个目标变量
            target_variables = ['expansion', 'log_expansion']
            
            for target in target_variables:
                if target in processor.processed_data.columns:
                    self.logger.info(f"分析目标变量: {target}")
                    
                    # 准备建模数据
                    X, y = processor.prepare_model_data(
                        target_column=target,
                        exclude_columns=['city_id', 'year', 'time_id'],
                        standardize=True
                    )
                    
                    # 过滤有效数据
                    valid_mask = ~(y.isnull() | np.isinf(y))
                    X_valid = X[valid_mask]
                    y_valid = y[valid_mask]
                    
                    if len(y_valid) < 50:
                        self.logger.warning(f"目标变量 {target} 有效样本太少: {len(y_valid)}")
                        continue
                    
                    self.logger.info(f"有效样本数: {len(y_valid)}")
                    
                    # 运行XGBoost分析
                    result = analyzer.run_xgboost_analysis(
                        data=processor.processed_data,
                        target_variable=target,
                        exclude_columns=['city_id', 'year', 'time_id']
                    )
                    
                    model_results[target] = result
                    
                    self.logger.info(f"目标变量 {target} 分析完成")
                else:
                    self.logger.warning(f"目标变量 {target} 不存在于数据中")
            
            return {'model_results': model_results}
            
        except Exception as e:
            self.logger.error(f"XGBoost分析失败: {e}")
            return {'error': str(e)}
    
    def _compare_results(self) -> Dict:
        """对比两种策略的分析结果
        
        Returns:
            对比结果字典
        """
        try:
            comparison = {
                'model_performance': {},
                'data_quality': {},
                'summary': {}
            }
            
            # 1. 对比模型性能
            self.logger.info("对比模型性能...")
            comparison['model_performance'] = self._compare_model_performance()
            
            # 2. 对比数据质量
            self.logger.info("对比数据质量...")
            comparison['data_quality'] = self._compare_data_quality()
            
            # 3. 生成总结
            self.logger.info("生成对比总结...")
            comparison['summary'] = self._generate_comparison_summary(comparison)
            
            return comparison
            
        except Exception as e:
            self.logger.error(f"结果对比失败: {e}")
            return {'error': str(e)}
    
    def _compare_model_performance(self) -> Dict:
        """对比模型性能"""
        performance_comparison = {}
        
        try:
            zero_fill_results = self.results['zero_fill'].get('model_results', {})
            keep_nan_results = self.results['keep_nan'].get('model_results', {})
            
            # 对比每个目标变量的性能
            for target in zero_fill_results.keys():
                if target in keep_nan_results:
                    zero_perf = zero_fill_results[target].get('performance', {})
                    nan_perf = keep_nan_results[target].get('performance', {})
                    
                    performance_comparison[target] = {
                        'zero_fill': zero_perf,
                        'keep_nan': nan_perf,
                        'improvement': {}
                    }
                    
                    # 计算改进程度
                    for metric in ['test_r2', 'test_rmse', 'cv_r2_mean', 'cv_r2_std']:
                        if metric in zero_perf and metric in nan_perf:
                            zero_val = zero_perf[metric]
                            nan_val = nan_perf[metric]
                            
                            if metric == 'test_rmse' or metric == 'cv_r2_std':
                                # 对于RMSE和标准差，越小越好
                                improvement = (nan_val - zero_val) / zero_val if zero_val != 0 else 0
                            else:
                                # 对于R²，越大越好
                                improvement = (zero_val - nan_val) / nan_val if nan_val != 0 else 0
                            
                            performance_comparison[target]['improvement'][metric] = improvement
            
            return performance_comparison
            
        except Exception as e:
            self.logger.error(f"模型性能对比失败: {e}")
            return {'error': str(e)}
    
    def _compare_data_quality(self) -> Dict:
        """对比数据质量"""
        quality_comparison = {}
        
        try:
            zero_fill_data = self.results['zero_fill'].get('processed_data')
            keep_nan_data = self.results['keep_nan'].get('processed_data')
            
            if zero_fill_data is not None and keep_nan_data is not None:
                quality_comparison = {
                    'zero_fill': {
                        'total_samples': len(zero_fill_data),
                        'missing_values': zero_fill_data.isnull().sum().sum(),
                        'missing_percentage': (zero_fill_data.isnull().sum().sum() / 
                                             (len(zero_fill_data) * len(zero_fill_data.columns))) * 100
                    },
                    'keep_nan': {
                        'total_samples': len(keep_nan_data),
                        'missing_values': keep_nan_data.isnull().sum().sum(),
                        'missing_percentage': (keep_nan_data.isnull().sum().sum() / 
                                             (len(keep_nan_data) * len(keep_nan_data.columns))) * 100
                    }
                }
            
            return quality_comparison
            
        except Exception as e:
            self.logger.error(f"数据质量对比失败: {e}")
            return {'error': str(e)}
    
    def _generate_comparison_summary(self, comparison: Dict) -> Dict:
        """生成对比总结"""
        summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'strategies_compared': ['zero_fill', 'keep_nan'],
            'sample_size': self.sample_size,
            'performance_summary': {},
            'recommendations': []
        }
        
        try:
            # 分析性能对比结果
            model_perf = comparison.get('model_performance', {})
            
            better_strategy_count = {'zero_fill': 0, 'keep_nan': 0}
            total_comparisons = 0
            
            for target, perf_data in model_perf.items():
                if 'improvement' in perf_data:
                    improvements = perf_data['improvement']
                    
                    # 计算平均改进程度（0填充相对于保留缺失值）
                    if improvements:
                        avg_improvement = np.mean(list(improvements.values()))
                        
                        if avg_improvement > 0:
                            better_strategy_count['zero_fill'] += 1
                        else:
                            better_strategy_count['keep_nan'] += 1
                        
                        total_comparisons += 1
            
            summary['performance_summary'] = {
                'total_targets_compared': total_comparisons,
                'zero_fill_better_count': better_strategy_count['zero_fill'],
                'keep_nan_better_count': better_strategy_count['keep_nan']
            }
            
            # 生成建议
            if better_strategy_count['zero_fill'] > better_strategy_count['keep_nan']:
                summary['recommendations'].append(
                    "基于模型性能对比，建议使用0填充策略处理缺失值"
                )
            elif better_strategy_count['keep_nan'] > better_strategy_count['zero_fill']:
                summary['recommendations'].append(
                    "基于模型性能对比，建议保留缺失值让XGBoost自然处理"
                )
            else:
                summary['recommendations'].append(
                    "两种策略性能相近，可根据具体需求选择"
                )
            
            return summary
            
        except Exception as e:
            self.logger.error(f"生成对比总结失败: {e}")
            return {'error': str(e)}
    
    def _generate_comprehensive_report(self):
        """生成详细的对比报告"""
        try:
            self.logger.info("生成详细对比报告...")
            
            # 1. 生成文本报告
            self._generate_text_report()
            
            # 2. 生成JSON报告
            self._generate_json_report()
            
            # 3. 生成性能对比表格
            self._generate_performance_table()
            
            self.logger.info("详细对比报告生成完成")
            
        except Exception as e:
            self.logger.error(f"生成详细报告失败: {e}")
    
    def _generate_text_report(self):
        """生成文本格式的报告"""
        try:
            report_lines = []
            report_lines.append("非洲城市发展驱动力分析 - 缺失值处理策略优化对比报告")
            report_lines.append("=" * 80)
            report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_lines.append(f"采样大小: {self.sample_size} 个城市")
            report_lines.append("")
            
            # 1. 对比概述
            report_lines.append("1. 对比概述")
            report_lines.append("-" * 40)
            report_lines.append("本次对比测试了两种缺失值处理策略：")
            report_lines.append("  - 策略1: 0填充 (zero_fill) - 将缺失值填充为0")
            report_lines.append("  - 策略2: 保留缺失值 (keep_nan) - 保留缺失值让XGBoost自然处理")
            report_lines.append("")
            
            # 2. 数据质量对比
            report_lines.append("2. 数据质量对比")
            report_lines.append("-" * 40)
            
            quality_comp = self.results['comparison'].get('data_quality', {})
            if 'zero_fill' in quality_comp and 'keep_nan' in quality_comp:
                zero_quality = quality_comp['zero_fill']
                nan_quality = quality_comp['keep_nan']
                
                report_lines.append(f"0填充策略:")
                report_lines.append(f"  - 总样本数: {zero_quality.get('total_samples', 'N/A'):,}")
                report_lines.append(f"  - 缺失值数量: {zero_quality.get('missing_values', 'N/A'):,}")
                report_lines.append(f"  - 缺失值比例: {zero_quality.get('missing_percentage', 'N/A'):.2f}%")
                report_lines.append("")
                
                report_lines.append(f"保留缺失值策略:")
                report_lines.append(f"  - 总样本数: {nan_quality.get('total_samples', 'N/A'):,}")
                report_lines.append(f"  - 缺失值数量: {nan_quality.get('missing_values', 'N/A'):,}")
                report_lines.append(f"  - 缺失值比例: {nan_quality.get('missing_percentage', 'N/A'):.2f}%")
                report_lines.append("")
            
            # 3. 模型性能对比
            report_lines.append("3. 模型性能对比")
            report_lines.append("-" * 40)
            
            perf_comp = self.results['comparison'].get('model_performance', {})
            for target, perf_data in perf_comp.items():
                if 'zero_fill' in perf_data and 'keep_nan' in perf_data:
                    zero_perf = perf_data['zero_fill']
                    nan_perf = perf_data['keep_nan']
                    improvements = perf_data.get('improvement', {})
                    
                    report_lines.append(f"目标变量: {target}")
                    report_lines.append(f"  0填充策略:")
                    report_lines.append(f"    - 测试集R²: {zero_perf.get('test_r2', 'N/A'):.4f}")
                    report_lines.append(f"    - 测试集RMSE: {zero_perf.get('test_rmse', 'N/A'):.4f}")
                    report_lines.append(f"    - 交叉验证R²: {zero_perf.get('cv_r2_mean', 'N/A'):.4f} ± {zero_perf.get('cv_r2_std', 'N/A'):.4f}")
                    
                    report_lines.append(f"  保留缺失值策略:")
                    report_lines.append(f"    - 测试集R²: {nan_perf.get('test_r2', 'N/A'):.4f}")
                    report_lines.append(f"    - 测试集RMSE: {nan_perf.get('test_rmse', 'N/A'):.4f}")
                    report_lines.append(f"    - 交叉验证R²: {nan_perf.get('cv_r2_mean', 'N/A'):.4f} ± {nan_perf.get('cv_r2_std', 'N/A'):.4f}")
                    
                    if improvements:
                        report_lines.append(f"  改进程度 (0填充相对于保留缺失值):")
                        for metric, improvement in improvements.items():
                            report_lines.append(f"    - {metric}: {improvement:.4f}")
                    
                    report_lines.append("")
            
            # 4. 总结和建议
            report_lines.append("4. 总结和建议")
            report_lines.append("-" * 40)
            
            summary = self.results['comparison'].get('summary', {})
            if 'recommendations' in summary:
                for rec in summary['recommendations']:
                    report_lines.append(f"- {rec}")
            
            report_lines.append("")
            report_lines.append("注意: 本次分析使用了采样数据进行快速测试，")
            report_lines.append("完整的分析需要使用全部数据集。")
            
            # 保存报告
            report_path = self.output_dir / 'optimized_comparison_report.txt'
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_lines))
            
            self.logger.info(f"文本报告已保存: {report_path}")
            
        except Exception as e:
            self.logger.error(f"生成文本报告失败: {e}")
    
    def _generate_json_report(self):
        """生成JSON格式的报告"""
        try:
            # 保存完整的结果数据
            json_path = self.output_dir / 'optimized_comparison_results.json'
            
            # 创建可序列化的结果副本
            serializable_results = self._make_serializable(self.results)
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"JSON报告已保存: {json_path}")
            
        except Exception as e:
            self.logger.error(f"生成JSON报告失败: {e}")
    
    def _generate_performance_table(self):
        """生成性能对比表格"""
        try:
            perf_data = []
            
            perf_comp = self.results['comparison'].get('model_performance', {})
            for target, perf_data_dict in perf_comp.items():
                if 'zero_fill' in perf_data_dict and 'keep_nan' in perf_data_dict:
                    zero_perf = perf_data_dict['zero_fill']
                    nan_perf = perf_data_dict['keep_nan']
                    
                    row = {
                        'target_variable': target,
                        'zero_fill_test_r2': zero_perf.get('test_r2', np.nan),
                        'zero_fill_test_rmse': zero_perf.get('test_rmse', np.nan),
                        'zero_fill_cv_r2_mean': zero_perf.get('cv_r2_mean', np.nan),
                        'keep_nan_test_r2': nan_perf.get('test_r2', np.nan),
                        'keep_nan_test_rmse': nan_perf.get('test_rmse', np.nan),
                        'keep_nan_cv_r2_mean': nan_perf.get('cv_r2_mean', np.nan)
                    }
                    
                    # 计算改进程度
                    if not np.isnan(row['zero_fill_test_r2']) and not np.isnan(row['keep_nan_test_r2']):
                        row['test_r2_improvement'] = row['zero_fill_test_r2'] - row['keep_nan_test_r2']
                    
                    perf_data.append(row)
            
            if perf_data:
                perf_df = pd.DataFrame(perf_data)
                
                # 保存表格
                table_path = self.output_dir / 'optimized_performance_comparison_table.csv'
                perf_df.to_csv(table_path, index=False, encoding='utf-8-sig')
                
                self.logger.info(f"性能对比表格已保存: {table_path}")
            
        except Exception as e:
            self.logger.error(f"生成性能对比表格失败: {e}")
    
    def _make_serializable(self, obj):
        """将对象转换为可序列化的格式"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        elif isinstance(obj, pd.Series):
            return obj.to_dict()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif pd.isna(obj):
            return None
        else:
            return obj

def main():
    """主函数"""
    try:
        print("开始优化的缺失值处理策略对比分析...")
        print("=" * 80)
        
        # 创建对比系统（使用1000个城市进行快速测试）
        comparison_system = OptimizedMissingValueComparison(sample_size=1000)
        
        # 运行优化对比
        results = comparison_system.run_optimized_comparison()
        
        print("\n对比分析完成！")
        print(f"详细结果已保存在: {comparison_system.output_dir}")
        
        # 打印简要总结
        summary = results.get('comparison', {}).get('summary', {})
        if 'recommendations' in summary:
            print("\n主要建议:")
            for rec in summary['recommendations']:
                print(f"- {rec}")
        
        print("\n注意: 本次分析使用了采样数据进行快速测试。")
        print("如需完整分析，请使用全部数据集。")
        
    except Exception as e:
        print(f"分析失败: {e}")
        print(f"错误详情: {traceback.format_exc()}")

if __name__ == "__main__":
    main()