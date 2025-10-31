# -*- coding: utf-8 -*-
"""
缺失值处理策略对比测试脚本
对比两种缺失值处理策略：
1. 用0填充（当前方法）
2. 保留缺失值让XGBoost自然处理

作者: 驱动力分析系统
创建时间: 2025年
"""

import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
from datetime import datetime

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入自定义模块
from config import config
from data_processor import DataProcessor
from utils import setup_logging, format_number

# 忽略警告
warnings.filterwarnings('ignore')

class MissingValueComparison:
    """缺失值处理策略对比类"""
    
    def __init__(self, config_obj=None):
        """初始化对比测试器
        
        Args:
            config_obj: 配置对象，默认使用全局配置
        """
        self.config = config_obj or config
        
        # 设置日志
        setup_logging(self.config)
        self.logger = logging.getLogger(__name__)
        
        # 结果存储
        self.results = {
            'zero_fill': {},  # 0填充策略结果
            'natural_missing': {},  # 保留缺失值策略结果
            'comparison': {}  # 对比结果
        }
        
        self.logger.info("缺失值处理策略对比测试器初始化完成")
    
    def load_and_prepare_data(self) -> pd.DataFrame:
        """加载和准备数据
        
        Returns:
            原始数据框
        """
        self.logger.info("开始加载数据...")
        
        # 使用DataProcessor加载数据
        data_processor = DataProcessor(self.config)
        raw_data = data_processor.load_data()
        
        if raw_data is None or raw_data.empty:
            raise ValueError("数据加载失败或数据为空")
        
        self.logger.info(f"原始数据形状: {raw_data.shape}")
        
        # 进行基本的数据处理（不包括缺失值填充）
        # 只进行必要的数据转换，保留缺失值
        processed_data = self._basic_data_processing(raw_data)
        
        self.logger.info(f"基本处理后数据形状: {processed_data.shape}")
        
        return processed_data
    
    def _basic_data_processing(self, data: pd.DataFrame) -> pd.DataFrame:
        """基本数据处理（不填充缺失值）
        
        Args:
            data: 输入数据框
        
        Returns:
            处理后的数据框
        """
        self.logger.info("进行基本数据处理（保留缺失值）...")
        
        # 复制数据
        processed_data = data.copy()
        
        # 移除重复行
        initial_rows = len(processed_data)
        processed_data = processed_data.drop_duplicates()
        removed_rows = initial_rows - len(processed_data)
        if removed_rows > 0:
            self.logger.info(f"移除重复行: {removed_rows}")
        
        # 处理无穷大值（替换为NaN）
        numeric_columns = processed_data.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            processed_data[col] = processed_data[col].replace([np.inf, -np.inf], np.nan)
        
        # 计算expansion相关变量（这部分需要保留）
        processed_data = self._calculate_expansion_variables(processed_data)
        
        return processed_data
    
    def _calculate_expansion_variables(self, data: pd.DataFrame) -> pd.DataFrame:
        """计算expansion相关变量（简化版本）
        
        Args:
            data: 输入数据框
        
        Returns:
            包含expansion变量的数据框
        """
        self.logger.info("计算expansion相关变量...")
        
        # 识别不透水面像素数列
        imperv_columns = [col for col in data.columns 
                         if col.startswith('Imperv_Pixels_') and col.split('_')[-1].isdigit()]
        
        if not imperv_columns:
            self.logger.warning("未找到Imperv_Pixels_年份格式的列，跳过expansion计算")
            return data
        
        # 提取年份并排序
        years = sorted([int(col.split('_')[-1]) for col in imperv_columns])
        self.logger.info(f"发现不透水面数据年份: {years[0]}-{years[-1]}")
        
        # 确定城市ID列
        city_id_col = None
        for col in ['old_fid', 'fid_1', 'ORIG_FID', 'city_id', 'City_ID']:
            if col in data.columns:
                city_id_col = col
                break
        
        if city_id_col is None:
            self.logger.error("未找到城市ID列，无法计算expansion")
            return data
        
        # 为每个城市计算expansion
        expansion_data = []
        
        for _, row in data.iterrows():
            city_id = row[city_id_col]
            
            for year in years:
                # 创建面板数据记录
                record = {
                    'city_id': city_id,
                    'year': year,
                    'time_id': year - years[0]
                }
                
                # 添加固定特征（非时变）
                time_varying_patterns = [
                    'Imperv_Pixels_', 'NTL_', 'landscan_sum_', 'landscan_mean_'
                ]
                
                for col in data.columns:
                    if col in ['city_id', 'year', 'time_id']:
                        continue
                    
                    # 检查是否为时变特征
                    is_time_varying = any(col.startswith(pattern) for pattern in time_varying_patterns)
                    
                    # 如果不是时变特征，则添加为固定特征
                    if not is_time_varying:
                        record[col] = row[col]
                
                # 计算expansion（年度扩张量）
                current_imperv_col = f'Imperv_Pixels_{year}'
                if year == years[0]:
                    record['expansion'] = 0
                    record['cumulative_expansion'] = row[current_imperv_col] if current_imperv_col in row.index else np.nan
                else:
                    prev_imperv_col = f'Imperv_Pixels_{year-1}'
                    if current_imperv_col in row.index and prev_imperv_col in row.index:
                        current_imperv = row[current_imperv_col]
                        prev_imperv = row[prev_imperv_col]
                        
                        # 保留缺失值，不用0填充
                        if pd.isna(current_imperv) or pd.isna(prev_imperv):
                            record['expansion'] = np.nan
                            record['cumulative_expansion'] = current_imperv
                        else:
                            record['expansion'] = max(0, current_imperv - prev_imperv)
                            record['cumulative_expansion'] = current_imperv
                    else:
                        record['expansion'] = np.nan
                        record['cumulative_expansion'] = np.nan
                
                # 添加当年的时变特征
                ntl_col = f'NTL_{year}'
                if ntl_col in row.index:
                    record['NTL'] = row[ntl_col]
                
                landscan_col = f'landscan_sum_{year}'
                if landscan_col in row.index:
                    record['landscan_sum'] = row[landscan_col]
                
                # 添加滞后变量
                if year > years[0]:
                    ntl_lag_col = f'NTL_{year-1}'
                    if ntl_lag_col in row.index:
                        record['NTL_lag1'] = row[ntl_lag_col]
                    
                    landscan_lag_col = f'landscan_sum_{year-1}'
                    if landscan_lag_col in row.index:
                        record['landscan_sum_lag1'] = row[landscan_lag_col]
                
                # 添加年度趋势
                record['year_trend'] = year - years[0]
                record['year_trend_sq'] = (year - years[0]) ** 2
                
                expansion_data.append(record)
        
        # 转换为DataFrame
        panel_df = pd.DataFrame(expansion_data)
        
        # 计算expansion的变换版本
        if 'expansion' in panel_df.columns:
            # 对数变换（保留缺失值）
            panel_df['log_expansion'] = np.log(panel_df['expansion'] + 1)
            panel_df.loc[panel_df['expansion'].isna(), 'log_expansion'] = np.nan
            
            # 按年份标准化（保留缺失值）
            panel_df['expansion_normalized'] = panel_df.groupby('year')['expansion'].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )
            
            # 95%截断版本（保留缺失值）
            expansion_95 = panel_df['expansion'].quantile(0.95)
            panel_df['expansion_95'] = panel_df['expansion'].copy()
            panel_df.loc[panel_df['expansion'] > expansion_95, 'expansion_95'] = expansion_95
        
        self.logger.info(f"转换为面板数据格式，形状: {panel_df.shape}")
        
        return panel_df
    
    def prepare_data_with_zero_fill(self, data: pd.DataFrame) -> pd.DataFrame:
        """使用0填充策略处理缺失值
        
        Args:
            data: 输入数据框
        
        Returns:
            0填充后的数据框
        """
        self.logger.info("使用0填充策略处理缺失值...")
        
        data_zero_fill = data.copy()
        
        # 对数值列进行0填充
        numeric_columns = data_zero_fill.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            data_zero_fill[col] = data_zero_fill[col].fillna(0)
        
        missing_count_after = data_zero_fill[numeric_columns].isnull().sum().sum()
        self.logger.info(f"0填充后剩余缺失值: {missing_count_after}")
        
        return data_zero_fill
    
    def prepare_data_with_natural_missing(self, data: pd.DataFrame) -> pd.DataFrame:
        """保留缺失值让XGBoost自然处理
        
        Args:
            data: 输入数据框
        
        Returns:
            保留缺失值的数据框
        """
        self.logger.info("保留缺失值让XGBoost自然处理...")
        
        data_natural = data.copy()
        
        # 统计缺失值情况
        numeric_columns = data_natural.select_dtypes(include=[np.number]).columns
        missing_count = data_natural[numeric_columns].isnull().sum().sum()
        missing_percentage = missing_count / (len(data_natural) * len(numeric_columns)) * 100
        
        self.logger.info(f"保留缺失值数量: {missing_count}")
        self.logger.info(f"缺失值比例: {missing_percentage:.2f}%")
        
        return data_natural
    
    def train_and_evaluate_model(self, 
                                data: pd.DataFrame, 
                                target_variables: List[str],
                                strategy_name: str) -> Dict:
        """训练和评估XGBoost模型
        
        Args:
            data: 输入数据框
            target_variables: 目标变量列表
            strategy_name: 策略名称
        
        Returns:
            评估结果字典
        """
        self.logger.info(f"使用{strategy_name}策略训练和评估模型...")
        
        results = {}
        
        for target_var in target_variables:
            if target_var not in data.columns:
                self.logger.warning(f"目标变量 {target_var} 不存在，跳过")
                continue
            
            self.logger.info(f"训练目标变量: {target_var}")
            
            try:
                # 准备特征和目标变量
                y = data[target_var].copy()
                
                # 排除不需要的列
                exclude_cols = [target_var, 'city_id', 'year', 'time_id']
                numeric_columns = data.select_dtypes(include=[np.number]).columns
                feature_columns = [col for col in numeric_columns if col not in exclude_cols]
                
                X = data[feature_columns].copy()
                
                # 移除目标变量为缺失值的样本
                valid_mask = ~y.isna()
                X = X[valid_mask]
                y = y[valid_mask]
                
                if len(X) == 0:
                    self.logger.warning(f"目标变量 {target_var} 没有有效样本，跳过")
                    continue
                
                self.logger.info(f"有效样本数: {len(X)}, 特征数: {X.shape[1]}")
                
                # 分割数据
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
                
                # 训练XGBoost模型
                model_params = self.config.model_params['xgboost'].copy()
                model = xgb.XGBRegressor(**model_params)
                
                model.fit(X_train, y_train)
                
                # 预测
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                
                # 计算性能指标
                performance = {
                    'train_r2': r2_score(y_train, y_train_pred),
                    'test_r2': r2_score(y_test, y_test_pred),
                    'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
                    'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
                    'sample_count': len(X),
                    'feature_count': X.shape[1]
                }
                
                # 交叉验证
                cv_scores = cross_val_score(
                    model, X, y, cv=5, scoring='r2', n_jobs=-1
                )
                performance['cv_r2_mean'] = cv_scores.mean()
                performance['cv_r2_std'] = cv_scores.std()
                
                # 计算过拟合程度
                performance['overfitting'] = performance['train_r2'] - performance['test_r2']
                
                results[target_var] = performance
                
                self.logger.info(f"{target_var} - 测试集R²: {format_number(performance['test_r2'])}")
                self.logger.info(f"{target_var} - 交叉验证R²: {format_number(performance['cv_r2_mean'])} (±{format_number(performance['cv_r2_std'])})")
                
            except Exception as e:
                self.logger.error(f"训练目标变量 {target_var} 时出错: {e}")
                continue
        
        return results
    
    def compare_strategies(self) -> Dict:
        """对比两种策略的结果
        
        Returns:
            对比结果字典
        """
        self.logger.info("对比两种缺失值处理策略的结果...")
        
        comparison = {}
        
        # 获取共同的目标变量
        zero_fill_targets = set(self.results['zero_fill'].keys())
        natural_targets = set(self.results['natural_missing'].keys())
        common_targets = zero_fill_targets & natural_targets
        
        for target in common_targets:
            zero_perf = self.results['zero_fill'][target]
            natural_perf = self.results['natural_missing'][target]
            
            comparison[target] = {
                'zero_fill': {
                    'test_r2': zero_perf['test_r2'],
                    'cv_r2_mean': zero_perf['cv_r2_mean'],
                    'cv_r2_std': zero_perf['cv_r2_std'],
                    'overfitting': zero_perf['overfitting'],
                    'sample_count': zero_perf['sample_count']
                },
                'natural_missing': {
                    'test_r2': natural_perf['test_r2'],
                    'cv_r2_mean': natural_perf['cv_r2_mean'],
                    'cv_r2_std': natural_perf['cv_r2_std'],
                    'overfitting': natural_perf['overfitting'],
                    'sample_count': natural_perf['sample_count']
                },
                'improvement': {
                    'test_r2_diff': natural_perf['test_r2'] - zero_perf['test_r2'],
                    'cv_r2_diff': natural_perf['cv_r2_mean'] - zero_perf['cv_r2_mean'],
                    'overfitting_diff': natural_perf['overfitting'] - zero_perf['overfitting'],
                    'sample_count_diff': natural_perf['sample_count'] - zero_perf['sample_count']
                }
            }
        
        return comparison
    
    def generate_report(self) -> str:
        """生成详细的对比报告
        
        Returns:
            报告字符串
        """
        report_lines = []
        report_lines.append("缺失值处理策略对比报告")
        report_lines.append("=" * 50)
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        report_lines.append("测试策略:")
        report_lines.append("1. 0填充策略: 将所有缺失值用0填充")
        report_lines.append("2. 自然缺失策略: 保留缺失值让XGBoost自然处理")
        report_lines.append("")
        
        # 详细结果对比
        for target, comp in self.results['comparison'].items():
            report_lines.append(f"目标变量: {target}")
            report_lines.append("-" * 30)
            
            # 0填充策略结果
            zero_fill = comp['zero_fill']
            report_lines.append("0填充策略:")
            report_lines.append(f"  测试集R²: {format_number(zero_fill['test_r2'])}")
            report_lines.append(f"  交叉验证R²: {format_number(zero_fill['cv_r2_mean'])} (±{format_number(zero_fill['cv_r2_std'])})")
            report_lines.append(f"  过拟合程度: {format_number(zero_fill['overfitting'])}")
            report_lines.append(f"  样本数量: {zero_fill['sample_count']}")
            report_lines.append("")
            
            # 自然缺失策略结果
            natural = comp['natural_missing']
            report_lines.append("自然缺失策略:")
            report_lines.append(f"  测试集R²: {format_number(natural['test_r2'])}")
            report_lines.append(f"  交叉验证R²: {format_number(natural['cv_r2_mean'])} (±{format_number(natural['cv_r2_std'])})")
            report_lines.append(f"  过拟合程度: {format_number(natural['overfitting'])}")
            report_lines.append(f"  样本数量: {natural['sample_count']}")
            report_lines.append("")
            
            # 改进情况
            improvement = comp['improvement']
            report_lines.append("改进情况 (自然缺失 - 0填充):")
            report_lines.append(f"  测试集R²改进: {format_number(improvement['test_r2_diff'])} {'✓' if improvement['test_r2_diff'] > 0 else '✗'}")
            report_lines.append(f"  交叉验证R²改进: {format_number(improvement['cv_r2_diff'])} {'✓' if improvement['cv_r2_diff'] > 0 else '✗'}")
            report_lines.append(f"  过拟合程度变化: {format_number(improvement['overfitting_diff'])} {'✓' if improvement['overfitting_diff'] < 0 else '✗'}")
            report_lines.append(f"  样本数量变化: {improvement['sample_count_diff']}")
            report_lines.append("")
        
        # 总结
        report_lines.append("总结:")
        report_lines.append("-" * 10)
        
        # 计算平均改进
        test_r2_improvements = [comp['improvement']['test_r2_diff'] for comp in self.results['comparison'].values()]
        cv_r2_improvements = [comp['improvement']['cv_r2_diff'] for comp in self.results['comparison'].values()]
        
        if test_r2_improvements:
            avg_test_r2_improvement = np.mean(test_r2_improvements)
            avg_cv_r2_improvement = np.mean(cv_r2_improvements)
            
            report_lines.append(f"平均测试集R²改进: {format_number(avg_test_r2_improvement)}")
            report_lines.append(f"平均交叉验证R²改进: {format_number(avg_cv_r2_improvement)}")
            
            if avg_test_r2_improvement > 0:
                report_lines.append("✓ 自然缺失策略在测试集上表现更好")
            else:
                report_lines.append("✗ 0填充策略在测试集上表现更好")
            
            if avg_cv_r2_improvement > 0:
                report_lines.append("✓ 自然缺失策略在交叉验证上表现更好")
            else:
                report_lines.append("✗ 0填充策略在交叉验证上表现更好")
        
        return "\n".join(report_lines)
    
    def run_comparison(self, target_variables: List[str] = None) -> Dict:
        """运行完整的对比测试
        
        Args:
            target_variables: 目标变量列表，默认使用配置中的变量
        
        Returns:
            完整的对比结果
        """
        self.logger.info("开始缺失值处理策略对比测试")
        
        # 使用默认目标变量
        if target_variables is None:
            target_variables = list(self.config.target_variables.keys())
        
        # 1. 加载和准备数据
        raw_data = self.load_and_prepare_data()
        
        # 2. 测试0填充策略
        self.logger.info("\n" + "="*50)
        self.logger.info("测试策略1: 0填充")
        self.logger.info("="*50)
        
        data_zero_fill = self.prepare_data_with_zero_fill(raw_data)
        self.results['zero_fill'] = self.train_and_evaluate_model(
            data_zero_fill, target_variables, "0填充"
        )
        
        # 3. 测试自然缺失策略
        self.logger.info("\n" + "="*50)
        self.logger.info("测试策略2: 自然缺失")
        self.logger.info("="*50)
        
        data_natural = self.prepare_data_with_natural_missing(raw_data)
        self.results['natural_missing'] = self.train_and_evaluate_model(
            data_natural, target_variables, "自然缺失"
        )
        
        # 4. 对比结果
        self.logger.info("\n" + "="*50)
        self.logger.info("对比结果")
        self.logger.info("="*50)
        
        self.results['comparison'] = self.compare_strategies()
        
        # 5. 生成报告
        report = self.generate_report()
        
        # 保存报告
        output_path = self.config.get_output_path('missing_value_comparison_report.txt')
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        self.logger.info(f"\n对比报告已保存: {output_path}")
        
        # 打印关键结果
        print("\n" + "="*60)
        print("缺失值处理策略对比结果")
        print("="*60)
        print(report)
        
        return self.results

def main():
    """主函数"""
    try:
        # 创建对比测试器
        comparator = MissingValueComparison()
        
        # 运行对比测试
        results = comparator.run_comparison()
        
        print("\n缺失值处理策略对比测试完成！")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()