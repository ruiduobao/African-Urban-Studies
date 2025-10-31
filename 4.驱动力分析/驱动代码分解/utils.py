# -*- coding: utf-8 -*-
"""
工具函数模块
包含数据处理、统计分析、文件操作等通用工具函数

作者: 驱动力分析系统
创建时间: 2025年
"""

import os
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 忽略警告
warnings.filterwarnings('ignore')

def setup_logging(config):
    """设置日志配置"""
    logging.basicConfig(
        level=getattr(logging, config.logging_config['level']),
        format=config.logging_config['format'],
        handlers=[
            logging.FileHandler(config.logging_config['file'], encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def safe_divide(numerator: Union[int, float, np.ndarray], 
                denominator: Union[int, float, np.ndarray], 
                default_value: float = 0.0) -> Union[float, np.ndarray]:
    """安全除法，避免除零错误"""
    if isinstance(denominator, (int, float)):
        return numerator / denominator if denominator != 0 else default_value
    else:
        return np.where(denominator != 0, numerator / denominator, default_value)

def calculate_statistics(data: pd.Series) -> Dict[str, float]:
    """计算基础统计量"""
    return {
        'mean': data.mean(),
        'median': data.median(),
        'std': data.std(),
        'min': data.min(),
        'max': data.max(),
        'q25': data.quantile(0.25),
        'q75': data.quantile(0.75),
        'count': len(data),
        'missing': data.isnull().sum()
    }

def detect_outliers(data: pd.Series, method: str = 'iqr', threshold: float = 1.5) -> pd.Series:
    """检测异常值
    
    Args:
        data: 输入数据
        method: 检测方法 ('iqr', 'zscore')
        threshold: 阈值
    
    Returns:
        布尔序列，True表示异常值
    """
    if method == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        return (data < lower_bound) | (data > upper_bound)
    
    elif method == 'zscore':
        z_scores = np.abs((data - data.mean()) / data.std())
        return z_scores > threshold
    
    else:
        raise ValueError(f"不支持的异常值检测方法: {method}")

def handle_missing_values(df: pd.DataFrame, 
                         strategy: str = 'mean', 
                         columns: Optional[List[str]] = None) -> pd.DataFrame:
    """处理缺失值
    
    Args:
        df: 输入数据框
        strategy: 处理策略 ('mean', 'median', 'mode', 'drop', 'forward_fill', 'keep_nan')
        columns: 要处理的列名列表，None表示所有数值列
    
    Returns:
        处理后的数据框
    """
    df_copy = df.copy()
    
    # 如果策略是keep_nan，直接返回原数据，不做任何处理
    if strategy == 'keep_nan':
        return df_copy
    
    if columns is None:
        columns = df_copy.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in columns:
        if col not in df_copy.columns:
            continue
            
        if strategy == 'mean':
            df_copy[col].fillna(df_copy[col].mean(), inplace=True)
        elif strategy == 'median':
            df_copy[col].fillna(df_copy[col].median(), inplace=True)
        elif strategy == 'mode':
            mode_value = df_copy[col].mode()
            if len(mode_value) > 0:
                df_copy[col].fillna(mode_value[0], inplace=True)
        elif strategy == 'forward_fill':
            df_copy[col].fillna(method='ffill', inplace=True)
        elif strategy == 'drop':
            df_copy.dropna(subset=[col], inplace=True)
    
    return df_copy

def standardize_features(X_train: pd.DataFrame, 
                        X_test: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], StandardScaler]:
    """标准化特征
    
    Args:
        X_train: 训练集特征
        X_test: 测试集特征（可选）
    
    Returns:
        标准化后的训练集、测试集和标准化器
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    
    X_test_scaled = None
    if X_test is not None:
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
    
    return X_train_scaled, X_test_scaled, scaler

def split_data(X: pd.DataFrame, 
               y: pd.Series, 
               test_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """分割数据集"""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def categorize_features(feature_names: List[str], 
                       category_patterns: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """根据模式将特征分类
    
    Args:
        feature_names: 特征名称列表
        category_patterns: 类别模式字典，键为类别名，值为模式列表
    
    Returns:
        分类后的特征字典
    """
    categorized = {category: [] for category in category_patterns.keys()}
    uncategorized = []
    
    for feature in feature_names:
        assigned = False
        for category, patterns in category_patterns.items():
            for pattern in patterns:
                if pattern.startswith('*') and pattern.endswith('*'):
                    # 包含匹配 (如 *landscan_sum*)
                    substring = pattern[1:-1]
                    if substring in feature:
                        categorized[category].append(feature)
                        assigned = True
                        break
                elif pattern.endswith('*'):
                    # 前缀匹配 (如 landscan_sum*)
                    if feature.startswith(pattern[:-1]):
                        categorized[category].append(feature)
                        assigned = True
                        break
                elif pattern.startswith('*'):
                    # 后缀匹配 (如 *NTL)
                    if feature.endswith(pattern[1:]):
                        categorized[category].append(feature)
                        assigned = True
                        break
                else:
                    # 精确匹配
                    if feature == pattern:
                        categorized[category].append(feature)
                        assigned = True
                        break
            if assigned:
                break
        
        if not assigned:
            uncategorized.append(feature)
    
    if uncategorized:
        categorized['其他'] = uncategorized
    
    return categorized

def calculate_feature_importance_stats(importance_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    """计算特征重要性统计量
    
    Args:
        importance_dict: 特征重要性字典，键为方法名，值为重要性数组
    
    Returns:
        包含统计量的数据框
    """
    stats_list = []
    
    for method, importance in importance_dict.items():
        stats = {
            'method': method,
            'mean': np.mean(importance),
            'std': np.std(importance),
            'min': np.min(importance),
            'max': np.max(importance),
            'median': np.median(importance)
        }
        stats_list.append(stats)
    
    return pd.DataFrame(stats_list)

def save_results_to_file(results: Dict, filepath: Path, format_type: str = 'txt'):
    """保存结果到文件
    
    Args:
        results: 结果字典
        filepath: 文件路径
        format_type: 文件格式 ('txt', 'json', 'csv')
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if format_type == 'txt':
        with open(filepath, 'w', encoding='utf-8') as f:
            for key, value in results.items():
                f.write(f"{key}:\n{value}\n\n")
    
    elif format_type == 'json':
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    
    elif format_type == 'csv' and isinstance(results, pd.DataFrame):
        results.to_csv(filepath, index=False, encoding='utf-8-sig')

def load_data_safely(filepath: Path, **kwargs) -> Optional[pd.DataFrame]:
    """安全加载数据文件
    
    Args:
        filepath: 文件路径
        **kwargs: pandas读取参数
    
    Returns:
        数据框或None（如果加载失败）
    """
    try:
        if filepath.suffix.lower() == '.csv':
            return pd.read_csv(filepath, **kwargs)
        elif filepath.suffix.lower() in ['.xlsx', '.xls']:
            return pd.read_excel(filepath, **kwargs)
        elif filepath.suffix.lower() == '.parquet':
            return pd.read_parquet(filepath, **kwargs)
        else:
            print(f"不支持的文件格式: {filepath.suffix}")
            return None
    except Exception as e:
        print(f"加载文件失败 {filepath}: {e}")
        return None

def validate_data_quality(df: pd.DataFrame, required_columns: List[str] = None) -> Dict[str, any]:
    """验证数据质量
    
    Args:
        df: 输入数据框
        required_columns: 必需的列名列表
    
    Returns:
        数据质量报告字典
    """
    report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict()
    }
    
    if required_columns:
        missing_columns = set(required_columns) - set(df.columns)
        report['missing_required_columns'] = list(missing_columns)
    
    # 检查数值列的异常值
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    outliers = {}
    for col in numeric_columns:
        outlier_mask = detect_outliers(df[col])
        outliers[col] = outlier_mask.sum()
    report['outliers'] = outliers
    
    return report

def format_number(number: float, decimal_places: int = 3) -> str:
    """格式化数字显示"""
    if pd.isna(number):
        return 'N/A'
    return f"{number:.{decimal_places}f}"

def create_summary_table(data_dict: Dict[str, Dict], 
                        columns: List[str] = None) -> pd.DataFrame:
    """创建汇总表格
    
    Args:
        data_dict: 嵌套字典数据
        columns: 要包含的列名
    
    Returns:
        汇总数据框
    """
    df = pd.DataFrame.from_dict(data_dict, orient='index')
    
    if columns:
        available_columns = [col for col in columns if col in df.columns]
        df = df[available_columns]
    
    return df

def memory_usage_check(df: pd.DataFrame) -> Dict[str, str]:
    """检查数据框内存使用情况"""
    memory_usage = df.memory_usage(deep=True)
    total_memory = memory_usage.sum()
    
    return {
        'total_memory_mb': f"{total_memory / 1024 / 1024:.2f} MB",
        'memory_per_column': {col: f"{mem / 1024:.2f} KB" 
                             for col, mem in memory_usage.items()}
    }