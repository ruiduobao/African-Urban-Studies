# -*- coding: utf-8 -*-
"""
真实模型性能对比脚本

目的：
1. 真正运行完整的XGBoost模型训练
2. 对比0填充和保留缺失值两种策略的模型性能
3. 生成详细的R²、RMSE等性能指标对比
4. 输出有意义的性能对比结果

作者: 锐多宝 (ruiduobao)
创建时间: 2025年
"""

import sys
import os
import logging
import traceback
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from datetime import datetime
import json

# 机器学习相关库
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入自定义模块
from config import config
from utils import setup_logging, load_data_safely
from data_processor import DataProcessor

# 忽略警告
warnings.filterwarnings('ignore')

class RealModelPerformanceComparison:
    """真实模型性能对比类"""
    
    def __init__(self):
        """初始化对比系统"""
        self.config = config
        
        # 设置输出目录
        self.output_dir = Path(self.config.output_dir) / 'real_model_performance_comparison'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        self.setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # 初始化数据处理器
        self.data_processor = DataProcessor(self.config)
        
        # 存储结果
        self.results = {
            'zero_fill': {},
            'keep_nan': {},
            'comparison': {}
        }
        
        # 目标变量列表
        self.target_variables = [
            'expansion_95_percentile',
            'expansion_95_percentile_no_time',
            'log_expansion',
            'log_expansion_no_time',
            'standardized_expansion',
            'standardized_expansion_no_time'
        ]
        
        self.logger.info("真实模型性能对比系统初始化完成")
    
    def setup_logging(self):
        """设置日志系统"""
        log_file = self.output_dir / 'real_comparison.log'
        
        # 创建日志格式
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # 文件处理器
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        
        # 配置根日志器
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    def load_and_prepare_data(self) -> pd.DataFrame:
        """加载和准备数据"""
        try:
            self.logger.info("开始加载和准备数据")
            
            # 使用DataProcessor加载数据
            raw_data = self.data_processor.load_data()
            
            if raw_data is None or raw_data.empty:
                raise ValueError("数据加载失败或数据为空")
            
            self.logger.info(f"原始数据形状: {raw_data.shape}")
            
            # 基础数据处理（不包括缺失值处理）
            processed_data = self._basic_data_processing(raw_data)
            
            self.logger.info(f"基础处理后数据形状: {processed_data.shape}")
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"数据加载和准备失败: {e}")
            raise
    
    def _basic_data_processing(self, data: pd.DataFrame) -> pd.DataFrame:
        """基础数据处理（不包括缺失值处理）"""
        try:
            # 复制数据
            processed_data = data.copy()
            
            # 使用DataProcessor的方法来计算expansion变量
            self.logger.info("使用DataProcessor计算expansion变量")
            
            # 临时设置processed_data到data_processor
            self.data_processor.processed_data = processed_data
            
            # 调用expansion计算方法
            self.data_processor._calculate_expansion_variables()
            
            # 获取处理后的数据
            processed_data = self.data_processor.processed_data
            
            # 处理分类变量
            categorical_cols = ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER']
            for col in categorical_cols:
                if col in processed_data.columns:
                    le = LabelEncoder()
                    processed_data[col] = le.fit_transform(processed_data[col].astype(str))
            
            # 计算扩张量的额外变换版本
            if 'expansion' in processed_data.columns:
                # 95%截断
                expansion_95 = np.percentile(processed_data['expansion'].dropna(), 95)
                processed_data['expansion_95_percentile'] = np.clip(processed_data['expansion'], 0, expansion_95)
                
                # 对数变换（加1避免log(0)）
                processed_data['log_expansion'] = np.log1p(processed_data['expansion'].fillna(0))
                
                # 标准化
                expansion_mean = processed_data['expansion'].mean()
                expansion_std = processed_data['expansion'].std()
                processed_data['standardized_expansion'] = (processed_data['expansion'] - expansion_mean) / expansion_std
                
                # 无时间效应版本（复制相同值，在特征选择时排除时间相关特征）
                processed_data['expansion_95_percentile_no_time'] = processed_data['expansion_95_percentile']
                processed_data['log_expansion_no_time'] = processed_data['log_expansion']
                processed_data['standardized_expansion_no_time'] = processed_data['standardized_expansion']
                
                self.logger.info("扩张量目标变量计算完成:")
                self.logger.info(f"  expansion: {processed_data['expansion'].describe()}")
                self.logger.info(f"  expansion_95_percentile: 95%截断值={expansion_95:.2f}")
                self.logger.info(f"  log_expansion: 对数变换完成")
                self.logger.info(f"  standardized_expansion: 标准化完成")
            else:
                self.logger.error("未能计算expansion变量")
                raise ValueError("expansion变量计算失败")
            
            self.logger.info("基础数据处理完成")
            self.logger.info(f"处理后数据形状: {processed_data.shape}")
            self.logger.info(f"目标变量列: {[col for col in processed_data.columns if 'expansion' in col]}")
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"基础数据处理失败: {e}")
            raise
    
    def apply_missing_value_strategy(self, data: pd.DataFrame, strategy: str) -> pd.DataFrame:
        """应用缺失值处理策略"""
        try:
            processed_data = data.copy()
            
            if strategy == 'zero_fill':
                # 0填充策略
                self.logger.info("应用0填充策略")
                processed_data = processed_data.fillna(0)
                
            elif strategy == 'keep_nan':
                # 保留缺失值策略
                self.logger.info("应用保留缺失值策略")
                # 不做任何处理，保持原始缺失值
                pass
            
            else:
                raise ValueError(f"未知的缺失值处理策略: {strategy}")
            
            # 记录缺失值统计
            missing_count = processed_data.isnull().sum().sum()
            total_values = processed_data.size
            missing_ratio = missing_count / total_values
            
            self.logger.info(f"{strategy} 策略处理后:")
            self.logger.info(f"  缺失值数量: {missing_count:,}")
            self.logger.info(f"  缺失值比例: {missing_ratio:.4f}")
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"缺失值处理失败: {e}")
            raise
    
    def prepare_features_and_targets(self, data: pd.DataFrame, target_var: str) -> Tuple[pd.DataFrame, pd.Series]:
        """准备特征和目标变量"""
        try:
            # 排除的列
            exclude_cols = [
                'City_ID', 'city_id', 'Year', 'year', 'fid_1', 'ORIG_FID', 'old_fid',
                'expansion', 'cumulative_expansion'  # 原始扩张量列
            ] + self.target_variables  # 排除所有目标变量
            
            # 获取特征列
            feature_cols = [col for col in data.columns 
                          if col not in exclude_cols and 
                          data[col].dtype in ['int64', 'float64', 'int32', 'float32']]
            
            # 如果是无时间效应版本，排除时间相关特征
            if 'no_time' in target_var:
                time_related_cols = ['year_trend', 'year_trend_sq', 'cumulative_expansion']
                feature_cols = [col for col in feature_cols if col not in time_related_cols]
            
            # 准备特征矩阵
            X = data[feature_cols].copy()
            
            # 准备目标变量
            if target_var not in data.columns:
                raise ValueError(f"目标变量 {target_var} 不存在于数据中")
            
            y = data[target_var].copy()
            
            # 移除目标变量为空的行
            valid_idx = ~y.isnull()
            X = X[valid_idx]
            y = y[valid_idx]
            
            self.logger.info(f"特征准备完成 - 目标变量: {target_var}")
            self.logger.info(f"  特征数量: {len(feature_cols)}")
            self.logger.info(f"  样本数量: {len(X)}")
            self.logger.info(f"  目标变量统计: 均值={y.mean():.4f}, 标准差={y.std():.4f}")
            
            return X, y
            
        except Exception as e:
            self.logger.error(f"特征和目标变量准备失败: {e}")
            raise
    
    def train_xgboost_model(self, X: pd.DataFrame, y: pd.Series, target_var: str) -> Dict:
        """训练XGBoost模型并评估性能"""
        try:
            self.logger.info(f"开始训练XGBoost模型 - 目标变量: {target_var}")
            
            # 分割训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=None
            )
            
            # XGBoost参数
            xgb_params = {
                'objective': 'reg:squarederror',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'n_jobs': -1
            }
            
            # 训练模型
            model = xgb.XGBRegressor(**xgb_params)
            model.fit(X_train, y_train)
            
            # 预测
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # 计算性能指标
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            train_mae = mean_absolute_error(y_train, y_train_pred)
            test_mae = mean_absolute_error(y_test, y_test_pred)
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            cv_r2_mean = cv_scores.mean()
            cv_r2_std = cv_scores.std()
            
            # 过拟合检测
            overfitting = (train_r2 - test_r2) / train_r2 if train_r2 > 0 else 0
            
            # 特征重要性
            feature_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # 结果字典
            results = {
                'model': model,
                'performance': {
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'train_rmse': train_rmse,
                    'test_rmse': test_rmse,
                    'train_mae': train_mae,
                    'test_mae': test_mae,
                    'cv_r2_mean': cv_r2_mean,
                    'cv_r2_std': cv_r2_std,
                    'overfitting': overfitting,
                    'sample_size': len(X),
                    'feature_count': len(X.columns)
                },
                'feature_importance': feature_importance,
                'predictions': {
                    'y_train': y_train,
                    'y_train_pred': y_train_pred,
                    'y_test': y_test,
                    'y_test_pred': y_test_pred
                }
            }
            
            self.logger.info(f"模型训练完成 - {target_var}:")
            self.logger.info(f"  训练集 R²: {train_r2:.4f}")
            self.logger.info(f"  测试集 R²: {test_r2:.4f}")
            self.logger.info(f"  交叉验证 R²: {cv_r2_mean:.4f} (±{cv_r2_std:.4f})")
            self.logger.info(f"  测试集 RMSE: {test_rmse:.4f}")
            self.logger.info(f"  过拟合程度: {overfitting:.4f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"XGBoost模型训练失败: {e}")
            raise
    
    def run_strategy_comparison(self, data: pd.DataFrame, strategy: str) -> Dict:
        """运行单个策略的完整分析"""
        try:
            self.logger.info(f"开始运行 {strategy} 策略分析")
            
            # 应用缺失值处理策略
            processed_data = self.apply_missing_value_strategy(data, strategy)
            
            # 存储策略结果
            strategy_results = {
                'data_info': {
                    'total_samples': len(processed_data),
                    'missing_values': processed_data.isnull().sum().sum(),
                    'missing_ratio': processed_data.isnull().sum().sum() / processed_data.size
                },
                'model_results': {}
            }
            
            # 对每个目标变量训练模型
            for target_var in self.target_variables:
                try:
                    self.logger.info(f"处理目标变量: {target_var}")
                    
                    # 准备特征和目标变量
                    X, y = self.prepare_features_and_targets(processed_data, target_var)
                    
                    if len(X) == 0 or len(y) == 0:
                        self.logger.warning(f"目标变量 {target_var} 没有有效数据，跳过")
                        continue
                    
                    # 训练模型
                    model_results = self.train_xgboost_model(X, y, target_var)
                    strategy_results['model_results'][target_var] = model_results
                    
                except Exception as e:
                    self.logger.error(f"目标变量 {target_var} 处理失败: {e}")
                    continue
            
            self.logger.info(f"{strategy} 策略分析完成")
            return strategy_results
            
        except Exception as e:
            self.logger.error(f"{strategy} 策略分析失败: {e}")
            raise
    
    def compare_strategies(self) -> Dict:
        """对比两种策略的结果"""
        try:
            self.logger.info("开始对比两种策略的结果")
            
            comparison_results = {
                'performance_comparison': [],
                'summary': {}
            }
            
            # 对比每个目标变量的性能
            for target_var in self.target_variables:
                if (target_var in self.results['zero_fill']['model_results'] and 
                    target_var in self.results['keep_nan']['model_results']):
                    
                    zero_fill_perf = self.results['zero_fill']['model_results'][target_var]['performance']
                    keep_nan_perf = self.results['keep_nan']['model_results'][target_var]['performance']
                    
                    comparison = {
                        'target_variable': target_var,
                        'zero_fill_test_r2': zero_fill_perf['test_r2'],
                        'keep_nan_test_r2': keep_nan_perf['test_r2'],
                        'r2_difference': zero_fill_perf['test_r2'] - keep_nan_perf['test_r2'],
                        'zero_fill_cv_r2': zero_fill_perf['cv_r2_mean'],
                        'keep_nan_cv_r2': keep_nan_perf['cv_r2_mean'],
                        'cv_r2_difference': zero_fill_perf['cv_r2_mean'] - keep_nan_perf['cv_r2_mean'],
                        'zero_fill_rmse': zero_fill_perf['test_rmse'],
                        'keep_nan_rmse': keep_nan_perf['test_rmse'],
                        'rmse_difference': zero_fill_perf['test_rmse'] - keep_nan_perf['test_rmse'],
                        'zero_fill_overfitting': zero_fill_perf['overfitting'],
                        'keep_nan_overfitting': keep_nan_perf['overfitting']
                    }
                    
                    comparison_results['performance_comparison'].append(comparison)
            
            # 计算总体统计
            if comparison_results['performance_comparison']:
                comparisons = comparison_results['performance_comparison']
                
                comparison_results['summary'] = {
                    'avg_r2_difference': np.mean([c['r2_difference'] for c in comparisons]),
                    'avg_cv_r2_difference': np.mean([c['cv_r2_difference'] for c in comparisons]),
                    'avg_rmse_difference': np.mean([c['rmse_difference'] for c in comparisons]),
                    'zero_fill_wins': sum(1 for c in comparisons if c['r2_difference'] > 0),
                    'keep_nan_wins': sum(1 for c in comparisons if c['r2_difference'] < 0),
                    'total_comparisons': len(comparisons)
                }
            
            self.logger.info("策略对比完成")
            return comparison_results
            
        except Exception as e:
            self.logger.error(f"策略对比失败: {e}")
            raise
    
    def save_results(self):
        """保存对比结果"""
        try:
            self.logger.info("开始保存对比结果")
            
            # 保存性能对比表格
            if 'performance_comparison' in self.results['comparison']:
                comparison_df = pd.DataFrame(self.results['comparison']['performance_comparison'])
                comparison_file = self.output_dir / 'performance_comparison.csv'
                comparison_df.to_csv(comparison_file, index=False, encoding='utf-8-sig')
                self.logger.info(f"性能对比表格已保存: {comparison_file}")
            
            # 保存详细结果JSON
            results_file = self.output_dir / 'detailed_results.json'
            with open(results_file, 'w', encoding='utf-8') as f:
                # 移除不能序列化的对象
                serializable_results = self._make_serializable(self.results)
                json.dump(serializable_results, f, ensure_ascii=False, indent=2)
            self.logger.info(f"详细结果已保存: {results_file}")
            
            # 生成文本报告
            self._generate_text_report()
            
        except Exception as e:
            self.logger.error(f"保存结果失败: {e}")
            raise
    
    def _make_serializable(self, obj):
        """使对象可序列化"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items() 
                   if k not in ['model', 'predictions']}  # 排除模型和预测结果
        elif isinstance(obj, (list, tuple)):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        elif isinstance(obj, pd.Series):
            return obj.tolist()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        else:
            return obj
    
    def _generate_text_report(self):
        """生成文本格式的对比报告"""
        try:
            report_lines = []
            report_lines.append("真实模型性能对比报告")
            report_lines.append("=" * 60)
            report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report_lines.append("")
            
            # 数据概况
            report_lines.append("1. 数据概况")
            report_lines.append("-" * 30)
            if 'zero_fill' in self.results and 'data_info' in self.results['zero_fill']:
                zero_info = self.results['zero_fill']['data_info']
                report_lines.append(f"0填充策略:")
                report_lines.append(f"  总样本数: {zero_info['total_samples']:,}")
                report_lines.append(f"  缺失值数量: {zero_info['missing_values']:,}")
                report_lines.append(f"  缺失值比例: {zero_info['missing_ratio']:.4f}")
            
            if 'keep_nan' in self.results and 'data_info' in self.results['keep_nan']:
                nan_info = self.results['keep_nan']['data_info']
                report_lines.append(f"保留缺失值策略:")
                report_lines.append(f"  总样本数: {nan_info['total_samples']:,}")
                report_lines.append(f"  缺失值数量: {nan_info['missing_values']:,}")
                report_lines.append(f"  缺失值比例: {nan_info['missing_ratio']:.4f}")
            report_lines.append("")
            
            # 性能对比
            report_lines.append("2. 模型性能对比")
            report_lines.append("-" * 30)
            if 'comparison' in self.results and 'performance_comparison' in self.results['comparison']:
                for comp in self.results['comparison']['performance_comparison']:
                    report_lines.append(f"目标变量: {comp['target_variable']}")
                    report_lines.append(f"  0填充策略 - 测试集R²: {comp['zero_fill_test_r2']:.4f}")
                    report_lines.append(f"  保留缺失值策略 - 测试集R²: {comp['keep_nan_test_r2']:.4f}")
                    report_lines.append(f"  R²差异: {comp['r2_difference']:.4f} {'(0填充更优)' if comp['r2_difference'] > 0 else '(保留缺失值更优)'}")
                    report_lines.append(f"  0填充策略 - 交叉验证R²: {comp['zero_fill_cv_r2']:.4f}")
                    report_lines.append(f"  保留缺失值策略 - 交叉验证R²: {comp['keep_nan_cv_r2']:.4f}")
                    report_lines.append(f"  交叉验证R²差异: {comp['cv_r2_difference']:.4f}")
                    report_lines.append(f"  0填充策略 - RMSE: {comp['zero_fill_rmse']:.4f}")
                    report_lines.append(f"  保留缺失值策略 - RMSE: {comp['keep_nan_rmse']:.4f}")
                    report_lines.append("")
            
            # 总结
            report_lines.append("3. 总结")
            report_lines.append("-" * 30)
            if 'comparison' in self.results and 'summary' in self.results['comparison']:
                summary = self.results['comparison']['summary']
                report_lines.append(f"总对比次数: {summary['total_comparisons']}")
                report_lines.append(f"0填充策略获胜次数: {summary['zero_fill_wins']}")
                report_lines.append(f"保留缺失值策略获胜次数: {summary['keep_nan_wins']}")
                report_lines.append(f"平均R²差异: {summary['avg_r2_difference']:.4f}")
                report_lines.append(f"平均交叉验证R²差异: {summary['avg_cv_r2_difference']:.4f}")
                report_lines.append(f"平均RMSE差异: {summary['avg_rmse_difference']:.4f}")
            
            # 保存报告
            report_file = self.output_dir / 'performance_comparison_report.txt'
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_lines))
            
            self.logger.info(f"文本报告已保存: {report_file}")
            
        except Exception as e:
            self.logger.error(f"生成文本报告失败: {e}")
    
    def run_complete_comparison(self):
        """运行完整的对比分析"""
        try:
            self.logger.info("开始运行完整的模型性能对比分析")
            self.logger.info("=" * 80)
            
            # 1. 加载数据
            self.logger.info("步骤1: 加载和准备数据")
            data = self.load_and_prepare_data()
            
            # 2. 运行0填充策略
            self.logger.info("步骤2: 运行0填充策略分析")
            self.results['zero_fill'] = self.run_strategy_comparison(data, 'zero_fill')
            
            # 3. 运行保留缺失值策略
            self.logger.info("步骤3: 运行保留缺失值策略分析")
            self.results['keep_nan'] = self.run_strategy_comparison(data, 'keep_nan')
            
            # 4. 对比结果
            self.logger.info("步骤4: 对比两种策略结果")
            self.results['comparison'] = self.compare_strategies()
            
            # 5. 保存结果
            self.logger.info("步骤5: 保存对比结果")
            self.save_results()
            
            self.logger.info("完整的模型性能对比分析完成")
            self.logger.info("=" * 80)
            
            return self.results
            
        except Exception as e:
            self.logger.error(f"完整对比分析失败: {e}")
            self.logger.error(f"错误详情: {traceback.format_exc()}")
            raise

def main():
    """主函数"""
    try:
        # 创建对比系统
        comparison_system = RealModelPerformanceComparison()
        
        # 运行完整对比
        results = comparison_system.run_complete_comparison()
        
        print("\n" + "=" * 60)
        print("真实模型性能对比分析完成！")
        print("=" * 60)
        
        # 显示关键结果
        if 'comparison' in results and 'summary' in results['comparison']:
            summary = results['comparison']['summary']
            print(f"\n关键发现:")
            print(f"- 总对比次数: {summary['total_comparisons']}")
            print(f"- 0填充策略获胜: {summary['zero_fill_wins']} 次")
            print(f"- 保留缺失值策略获胜: {summary['keep_nan_wins']} 次")
            print(f"- 平均R²差异: {summary['avg_r2_difference']:.4f}")
            
            if summary['avg_r2_difference'] > 0:
                print("\n结论: 0填充策略总体表现更优")
            elif summary['avg_r2_difference'] < 0:
                print("\n结论: 保留缺失值策略总体表现更优")
            else:
                print("\n结论: 两种策略表现相当")
        
        print(f"\n详细结果已保存到: {comparison_system.output_dir}")
        
    except Exception as e:
        print(f"程序执行失败: {e}")
        print(f"错误详情: {traceback.format_exc()}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)