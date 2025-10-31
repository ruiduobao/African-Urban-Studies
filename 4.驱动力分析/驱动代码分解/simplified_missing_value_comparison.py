# -*- coding: utf-8 -*-
"""
简化的缺失值处理策略对比脚本

本脚本的目的：
1. 对比两种缺失值处理策略的数据质量影响
2. 分析数据分布变化
3. 提供基础统计对比
4. 生成简洁的对比报告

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

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入自定义模块
from config import Config
from utils import setup_logging, load_data_safely
from data_processor import DataProcessor

# 忽略警告
warnings.filterwarnings('ignore')

class SimplifiedMissingValueComparison:
    """简化的缺失值处理策略对比类"""
    
    def __init__(self, sample_size: int = 500):
        """初始化对比系统
        
        Args:
            sample_size: 采样城市数量
        """
        self.logger = self._setup_logger()
        self.sample_size = sample_size
        self.results = {
            'zero_fill': {},
            'keep_nan': {},
            'comparison': {}
        }
        
        # 创建输出目录
        self.output_dir = Path('outputs/simplified_missing_value_comparison')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"简化缺失值处理策略对比系统初始化完成，采样大小: {sample_size}")
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger('SimplifiedMissingValueComparison')
        logger.setLevel(logging.INFO)
        
        # 创建文件处理器
        log_file = Path('outputs/simplified_missing_value_comparison/comparison.log')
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
    
    def run_simplified_comparison(self, data_file: Optional[str] = None) -> Dict:
        """运行简化的对比分析
        
        Args:
            data_file: 数据文件路径
        
        Returns:
            对比结果字典
        """
        try:
            self.logger.info("开始简化的缺失值处理策略对比分析")
            self.logger.info("=" * 80)
            
            # 1. 创建采样数据集
            self.logger.info("\n步骤1: 创建采样数据集")
            self.logger.info("-" * 50)
            sampled_data = self._create_sample_dataset(data_file)
            
            # 2. 分析0填充策略
            self.logger.info("\n步骤2: 分析0填充策略")
            self.logger.info("-" * 50)
            self.results['zero_fill'] = self._analyze_strategy(
                strategy='zero_fill', 
                data=sampled_data
            )
            
            # 3. 分析保留缺失值策略
            self.logger.info("\n步骤3: 分析保留缺失值策略")
            self.logger.info("-" * 50)
            self.results['keep_nan'] = self._analyze_strategy(
                strategy='keep_nan', 
                data=sampled_data
            )
            
            # 4. 对比分析
            self.logger.info("\n步骤4: 对比分析")
            self.logger.info("-" * 50)
            self.results['comparison'] = self._compare_strategies()
            
            # 5. 生成报告
            self.logger.info("\n步骤5: 生成报告")
            self.logger.info("-" * 50)
            self._generate_reports()
            
            self.logger.info("\n简化的缺失值处理策略对比分析完成")
            self.logger.info("=" * 80)
            
            return self.results
            
        except Exception as e:
            self.logger.error(f"对比分析失败: {e}")
            self.logger.error(f"错误详情: {traceback.format_exc()}")
            raise
    
    def _create_sample_dataset(self, data_file: Optional[str] = None) -> pd.DataFrame:
        """创建采样数据集"""
        try:
            self.logger.info(f"创建采样数据集，目标大小: {self.sample_size} 个城市")
            
            # 创建配置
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
                np.random.seed(42)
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
    
    def _analyze_strategy(self, strategy: str, data: pd.DataFrame) -> Dict:
        """分析指定策略
        
        Args:
            strategy: 缺失值处理策略
            data: 输入数据
        
        Returns:
            分析结果字典
        """
        try:
            self.logger.info(f"开始分析 {strategy} 策略")
            
            # 创建策略特定的配置
            config = self._create_strategy_config(strategy)
            
            # 创建数据处理器
            processor = DataProcessor(config)
            processor.raw_data = data.copy()
            
            # 数据清洗
            self.logger.info("执行数据清洗")
            cleaned_data = processor.clean_data()
            
            # 特征工程
            self.logger.info("执行特征工程")
            feature_data = processor.create_features()
            
            # 分析结果
            analysis_result = {
                'strategy': strategy,
                'data_quality': self._analyze_data_quality(feature_data),
                'missing_value_stats': self._analyze_missing_values(feature_data),
                'target_variable_stats': self._analyze_target_variables(feature_data),
                'feature_distribution': self._analyze_feature_distribution(feature_data),
                'processed_data': feature_data
            }
            
            self.logger.info(f"{strategy} 策略分析完成")
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"{strategy} 策略分析失败: {e}")
            return {'error': str(e), 'strategy': strategy}
    
    def _create_strategy_config(self, strategy: str) -> Config:
        """创建策略特定的配置"""
        config = Config()
        
        if strategy == 'zero_fill':
            config.missing_value_strategy = 'zero_fill'
        elif strategy == 'keep_nan':
            config.missing_value_strategy = 'keep_nan'
        else:
            raise ValueError(f"不支持的策略: {strategy}")
        
        return config
    
    def _analyze_data_quality(self, data: pd.DataFrame) -> Dict:
        """分析数据质量"""
        try:
            total_cells = len(data) * len(data.columns)
            missing_cells = data.isnull().sum().sum()
            
            quality_stats = {
                'total_samples': len(data),
                'total_features': len(data.columns),
                'total_cells': total_cells,
                'missing_cells': missing_cells,
                'missing_percentage': (missing_cells / total_cells) * 100 if total_cells > 0 else 0,
                'complete_samples': len(data.dropna()),
                'complete_sample_percentage': (len(data.dropna()) / len(data)) * 100 if len(data) > 0 else 0
            }
            
            return quality_stats
            
        except Exception as e:
            self.logger.error(f"数据质量分析失败: {e}")
            return {'error': str(e)}
    
    def _analyze_missing_values(self, data: pd.DataFrame) -> Dict:
        """分析缺失值统计"""
        try:
            missing_stats = {}
            
            # 按列统计缺失值
            missing_by_column = data.isnull().sum()
            missing_percentage_by_column = (missing_by_column / len(data)) * 100
            
            # 找出缺失值最多的列
            top_missing_columns = missing_by_column.nlargest(10)
            
            missing_stats = {
                'missing_by_column': missing_by_column.to_dict(),
                'missing_percentage_by_column': missing_percentage_by_column.to_dict(),
                'top_missing_columns': top_missing_columns.to_dict(),
                'columns_with_no_missing': list(missing_by_column[missing_by_column == 0].index),
                'columns_with_all_missing': list(missing_by_column[missing_by_column == len(data)].index)
            }
            
            return missing_stats
            
        except Exception as e:
            self.logger.error(f"缺失值统计分析失败: {e}")
            return {'error': str(e)}
    
    def _analyze_target_variables(self, data: pd.DataFrame) -> Dict:
        """分析目标变量统计"""
        try:
            target_stats = {}
            
            target_variables = ['expansion', 'log_expansion']
            
            for target in target_variables:
                if target in data.columns:
                    target_data = data[target].dropna()
                    
                    if len(target_data) > 0:
                        target_stats[target] = {
                            'count': len(target_data),
                            'missing_count': data[target].isnull().sum(),
                            'missing_percentage': (data[target].isnull().sum() / len(data)) * 100,
                            'mean': target_data.mean(),
                            'std': target_data.std(),
                            'min': target_data.min(),
                            'max': target_data.max(),
                            'median': target_data.median(),
                            'q25': target_data.quantile(0.25),
                            'q75': target_data.quantile(0.75)
                        }
                    else:
                        target_stats[target] = {'error': '无有效数据'}
                else:
                    target_stats[target] = {'error': '目标变量不存在'}
            
            return target_stats
            
        except Exception as e:
            self.logger.error(f"目标变量统计分析失败: {e}")
            return {'error': str(e)}
    
    def _analyze_feature_distribution(self, data: pd.DataFrame) -> Dict:
        """分析特征分布"""
        try:
            distribution_stats = {}
            
            # 选择数值特征
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            
            # 分析前20个特征的分布
            for col in numeric_columns[:20]:
                col_data = data[col].dropna()
                
                if len(col_data) > 0:
                    distribution_stats[col] = {
                        'count': len(col_data),
                        'mean': col_data.mean(),
                        'std': col_data.std(),
                        'skewness': col_data.skew(),
                        'kurtosis': col_data.kurtosis(),
                        'zero_count': (col_data == 0).sum(),
                        'zero_percentage': ((col_data == 0).sum() / len(col_data)) * 100
                    }
            
            return distribution_stats
            
        except Exception as e:
            self.logger.error(f"特征分布分析失败: {e}")
            return {'error': str(e)}
    
    def _compare_strategies(self) -> Dict:
        """对比两种策略"""
        try:
            comparison = {
                'data_quality_comparison': {},
                'target_variable_comparison': {},
                'missing_value_comparison': {},
                'summary': {}
            }
            
            # 1. 数据质量对比
            zero_quality = self.results['zero_fill'].get('data_quality', {})
            nan_quality = self.results['keep_nan'].get('data_quality', {})
            
            comparison['data_quality_comparison'] = {
                'zero_fill': zero_quality,
                'keep_nan': nan_quality,
                'differences': {
                    'missing_percentage_diff': nan_quality.get('missing_percentage', 0) - zero_quality.get('missing_percentage', 0),
                    'complete_sample_diff': nan_quality.get('complete_sample_percentage', 0) - zero_quality.get('complete_sample_percentage', 0)
                }
            }
            
            # 2. 目标变量对比
            zero_targets = self.results['zero_fill'].get('target_variable_stats', {})
            nan_targets = self.results['keep_nan'].get('target_variable_stats', {})
            
            target_comparison = {}
            for target in ['expansion', 'log_expansion']:
                if target in zero_targets and target in nan_targets:
                    zero_stats = zero_targets[target]
                    nan_stats = nan_targets[target]
                    
                    if 'error' not in zero_stats and 'error' not in nan_stats:
                        target_comparison[target] = {
                            'zero_fill': zero_stats,
                            'keep_nan': nan_stats,
                            'differences': {
                                'mean_diff': zero_stats.get('mean', 0) - nan_stats.get('mean', 0),
                                'std_diff': zero_stats.get('std', 0) - nan_stats.get('std', 0),
                                'missing_percentage_diff': zero_stats.get('missing_percentage', 0) - nan_stats.get('missing_percentage', 0)
                            }
                        }
            
            comparison['target_variable_comparison'] = target_comparison
            
            # 3. 生成总结
            comparison['summary'] = self._generate_comparison_summary(comparison)
            
            return comparison
            
        except Exception as e:
            self.logger.error(f"策略对比失败: {e}")
            return {'error': str(e)}
    
    def _generate_comparison_summary(self, comparison: Dict) -> Dict:
        """生成对比总结"""
        summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'sample_size': self.sample_size,
            'key_findings': [],
            'recommendations': []
        }
        
        try:
            # 分析数据质量差异
            quality_comp = comparison.get('data_quality_comparison', {})
            if 'differences' in quality_comp:
                missing_diff = quality_comp['differences'].get('missing_percentage_diff', 0)
                
                if abs(missing_diff) > 1:  # 如果缺失值比例差异超过1%
                    if missing_diff > 0:
                        summary['key_findings'].append("保留缺失值策略比0填充策略有更多缺失值")
                    else:
                        summary['key_findings'].append("0填充策略比保留缺失值策略有更多缺失值")
                else:
                    summary['key_findings'].append("两种策略的缺失值比例相近")
            
            # 分析目标变量差异
            target_comp = comparison.get('target_variable_comparison', {})
            significant_differences = 0
            
            for target, target_data in target_comp.items():
                if 'differences' in target_data:
                    mean_diff = abs(target_data['differences'].get('mean_diff', 0))
                    if mean_diff > 0.1:  # 如果均值差异显著
                        significant_differences += 1
            
            if significant_differences > 0:
                summary['key_findings'].append(f"发现{significant_differences}个目标变量在两种策略下有显著差异")
            else:
                summary['key_findings'].append("目标变量在两种策略下表现相似")
            
            # 生成建议
            if len(summary['key_findings']) == 0:
                summary['recommendations'].append("两种策略效果相近，可根据具体需求选择")
            else:
                summary['recommendations'].append("建议根据具体分析目标选择合适的缺失值处理策略")
                summary['recommendations'].append("如果需要保持数据原始性，建议使用保留缺失值策略")
                summary['recommendations'].append("如果需要完整数据集，建议使用0填充策略")
            
            return summary
            
        except Exception as e:
            self.logger.error(f"生成对比总结失败: {e}")
            return {'error': str(e)}
    
    def _generate_reports(self):
        """生成报告"""
        try:
            self.logger.info("生成详细报告...")
            
            # 1. 生成文本报告
            self._generate_text_report()
            
            # 2. 生成JSON报告
            self._generate_json_report()
            
            # 3. 生成CSV统计表
            self._generate_csv_reports()
            
            self.logger.info("报告生成完成")
            
        except Exception as e:
            self.logger.error(f"生成报告失败: {e}")
    
    def _generate_text_report(self):
        """生成文本报告"""
        try:
            report_lines = []
            report_lines.append("非洲城市发展驱动力分析 - 简化缺失值处理策略对比报告")
            report_lines.append("=" * 80)
            report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_lines.append(f"采样大小: {self.sample_size} 个城市")
            report_lines.append("")
            
            # 1. 对比概述
            report_lines.append("1. 对比概述")
            report_lines.append("-" * 40)
            report_lines.append("本次对比测试了两种缺失值处理策略：")
            report_lines.append("  - 策略1: 0填充 (zero_fill) - 将缺失值填充为0")
            report_lines.append("  - 策略2: 保留缺失值 (keep_nan) - 保留缺失值")
            report_lines.append("")
            
            # 2. 数据质量对比
            report_lines.append("2. 数据质量对比")
            report_lines.append("-" * 40)
            
            quality_comp = self.results['comparison'].get('data_quality_comparison', {})
            if 'zero_fill' in quality_comp and 'keep_nan' in quality_comp:
                zero_quality = quality_comp['zero_fill']
                nan_quality = quality_comp['keep_nan']
                
                report_lines.append("0填充策略:")
                report_lines.append(f"  - 总样本数: {zero_quality.get('total_samples', 'N/A'):,}")
                report_lines.append(f"  - 缺失值比例: {zero_quality.get('missing_percentage', 'N/A'):.2f}%")
                report_lines.append(f"  - 完整样本比例: {zero_quality.get('complete_sample_percentage', 'N/A'):.2f}%")
                report_lines.append("")
                
                report_lines.append("保留缺失值策略:")
                report_lines.append(f"  - 总样本数: {nan_quality.get('total_samples', 'N/A'):,}")
                report_lines.append(f"  - 缺失值比例: {nan_quality.get('missing_percentage', 'N/A'):.2f}%")
                report_lines.append(f"  - 完整样本比例: {nan_quality.get('complete_sample_percentage', 'N/A'):.2f}%")
                report_lines.append("")
            
            # 3. 目标变量对比
            report_lines.append("3. 目标变量对比")
            report_lines.append("-" * 40)
            
            target_comp = self.results['comparison'].get('target_variable_comparison', {})
            for target, target_data in target_comp.items():
                if 'zero_fill' in target_data and 'keep_nan' in target_data:
                    zero_stats = target_data['zero_fill']
                    nan_stats = target_data['keep_nan']
                    
                    report_lines.append(f"目标变量: {target}")
                    report_lines.append(f"  0填充策略:")
                    report_lines.append(f"    - 有效样本数: {zero_stats.get('count', 'N/A'):,}")
                    report_lines.append(f"    - 均值: {zero_stats.get('mean', 'N/A'):.4f}")
                    report_lines.append(f"    - 标准差: {zero_stats.get('std', 'N/A'):.4f}")
                    
                    report_lines.append(f"  保留缺失值策略:")
                    report_lines.append(f"    - 有效样本数: {nan_stats.get('count', 'N/A'):,}")
                    report_lines.append(f"    - 均值: {nan_stats.get('mean', 'N/A'):.4f}")
                    report_lines.append(f"    - 标准差: {nan_stats.get('std', 'N/A'):.4f}")
                    report_lines.append("")
            
            # 4. 主要发现和建议
            report_lines.append("4. 主要发现和建议")
            report_lines.append("-" * 40)
            
            summary = self.results['comparison'].get('summary', {})
            
            if 'key_findings' in summary:
                report_lines.append("主要发现:")
                for finding in summary['key_findings']:
                    report_lines.append(f"- {finding}")
                report_lines.append("")
            
            if 'recommendations' in summary:
                report_lines.append("建议:")
                for rec in summary['recommendations']:
                    report_lines.append(f"- {rec}")
            
            report_lines.append("")
            report_lines.append("注意: 本次分析使用了采样数据进行快速测试。")
            
            # 保存报告
            report_path = self.output_dir / 'simplified_comparison_report.txt'
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_lines))
            
            self.logger.info(f"文本报告已保存: {report_path}")
            
        except Exception as e:
            self.logger.error(f"生成文本报告失败: {e}")
    
    def _generate_json_report(self):
        """生成JSON报告"""
        try:
            # 创建可序列化的结果副本
            serializable_results = self._make_serializable(self.results)
            
            json_path = self.output_dir / 'simplified_comparison_results.json'
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"JSON报告已保存: {json_path}")
            
        except Exception as e:
            self.logger.error(f"生成JSON报告失败: {e}")
    
    def _generate_csv_reports(self):
        """生成CSV统计表"""
        try:
            # 1. 数据质量对比表
            quality_data = []
            quality_comp = self.results['comparison'].get('data_quality_comparison', {})
            
            if 'zero_fill' in quality_comp and 'keep_nan' in quality_comp:
                zero_quality = quality_comp['zero_fill']
                nan_quality = quality_comp['keep_nan']
                
                quality_data.append({
                    'strategy': 'zero_fill',
                    'total_samples': zero_quality.get('total_samples', 0),
                    'missing_percentage': zero_quality.get('missing_percentage', 0),
                    'complete_sample_percentage': zero_quality.get('complete_sample_percentage', 0)
                })
                
                quality_data.append({
                    'strategy': 'keep_nan',
                    'total_samples': nan_quality.get('total_samples', 0),
                    'missing_percentage': nan_quality.get('missing_percentage', 0),
                    'complete_sample_percentage': nan_quality.get('complete_sample_percentage', 0)
                })
            
            if quality_data:
                quality_df = pd.DataFrame(quality_data)
                quality_path = self.output_dir / 'data_quality_comparison.csv'
                quality_df.to_csv(quality_path, index=False, encoding='utf-8-sig')
                self.logger.info(f"数据质量对比表已保存: {quality_path}")
            
            # 2. 目标变量对比表
            target_data = []
            target_comp = self.results['comparison'].get('target_variable_comparison', {})
            
            for target, target_info in target_comp.items():
                if 'zero_fill' in target_info and 'keep_nan' in target_info:
                    zero_stats = target_info['zero_fill']
                    nan_stats = target_info['keep_nan']
                    
                    target_data.append({
                        'target_variable': target,
                        'strategy': 'zero_fill',
                        'count': zero_stats.get('count', 0),
                        'mean': zero_stats.get('mean', 0),
                        'std': zero_stats.get('std', 0),
                        'missing_percentage': zero_stats.get('missing_percentage', 0)
                    })
                    
                    target_data.append({
                        'target_variable': target,
                        'strategy': 'keep_nan',
                        'count': nan_stats.get('count', 0),
                        'mean': nan_stats.get('mean', 0),
                        'std': nan_stats.get('std', 0),
                        'missing_percentage': nan_stats.get('missing_percentage', 0)
                    })
            
            if target_data:
                target_df = pd.DataFrame(target_data)
                target_path = self.output_dir / 'target_variable_comparison.csv'
                target_df.to_csv(target_path, index=False, encoding='utf-8-sig')
                self.logger.info(f"目标变量对比表已保存: {target_path}")
            
        except Exception as e:
            self.logger.error(f"生成CSV报告失败: {e}")
    
    def _make_serializable(self, obj):
        """将对象转换为可序列化的格式"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, pd.DataFrame):
            return "DataFrame (excluded from JSON)"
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
        print("开始简化的缺失值处理策略对比分析...")
        print("=" * 80)
        
        # 创建对比系统
        comparison_system = SimplifiedMissingValueComparison(sample_size=500)
        
        # 运行对比
        results = comparison_system.run_simplified_comparison()
        
        print("\n对比分析完成！")
        print(f"详细结果已保存在: {comparison_system.output_dir}")
        
        # 打印简要总结
        summary = results.get('comparison', {}).get('summary', {})
        if 'key_findings' in summary:
            print("\n主要发现:")
            for finding in summary['key_findings']:
                print(f"- {finding}")
        
        if 'recommendations' in summary:
            print("\n建议:")
            for rec in summary['recommendations']:
                print(f"- {rec}")
        
    except Exception as e:
        print(f"分析失败: {e}")
        print(f"错误详情: {traceback.format_exc()}")

if __name__ == "__main__":
    main()