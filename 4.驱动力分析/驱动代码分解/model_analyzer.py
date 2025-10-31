# -*- coding: utf-8 -*-
"""
模型分析模块
负责XGBoost模型训练、SHAP分析和特征重要性评估

作者: 驱动力分析系统
创建时间: 2025年
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
import xgboost as xgb
import shap
import joblib

from config import config
from utils import (
    standardize_features, split_data, categorize_features,
    calculate_feature_importance_stats, save_results_to_file, format_number
)

# 忽略警告
warnings.filterwarnings('ignore')

class ModelAnalyzer:
    """模型分析类，负责XGBoost训练和SHAP分析"""
    
    def __init__(self, config_obj=None):
        """初始化模型分析器
        
        Args:
            config_obj: 配置对象，默认使用全局配置
        """
        self.config = config_obj or config
        self.logger = logging.getLogger(__name__)
        
        # 模型和结果存储
        self.models = {}
        self.model_performance = {}
        self.feature_importance = {}
        self.shap_values = {}
        self.shap_explainers = {}
        
        # 数据存储
        self.training_data = {}
        self.test_data = {}
    
    def run_xgboost_analysis(self, 
                           data: pd.DataFrame, 
                           target_variable: str,
                           exclude_columns: List[str] = None) -> Dict:
        """运行XGBoost分析的主方法
        
        Args:
            data: 输入数据框
            target_variable: 目标变量名
            exclude_columns: 要排除的列名列表
        
        Returns:
            分析结果字典
        """
        self.logger.info(f"开始XGBoost分析，目标变量: {target_variable}")
        
        # 检查目标变量是否存在
        if target_variable not in data.columns:
            raise ValueError(f"目标变量 {target_variable} 不存在于数据中")
        
        # 准备特征和目标变量
        y = data[target_variable].copy()
        
        # 排除不需要的列
        exclude_cols = [target_variable]
        if exclude_columns:
            exclude_cols.extend(exclude_columns)
        
        # 自动排除非数值列和ID列
        exclude_cols.extend(['city_id', 'year', 'time_id'])
        
        # 排除所有可能导致数据泄露的expansion相关变量
        # 注意：cumulative_expansion现在是合法特征（截止到前一年的累积值），不应排除
        expansion_related_cols = [
            'expansion', 'log_expansion', 'expansion_normalized', 
            'expansion_95', 'expansion_rate', 'normalized_expansion'
        ]
        # 只有当目标变量是cumulative_expansion时才排除它
        if target_variable == 'cumulative_expansion':
            expansion_related_cols.append('cumulative_expansion')
        exclude_cols.extend(expansion_related_cols)
        
        # 排除当年的不透水面像素数据（这些是目标变量的直接来源）
        current_year_imperv_cols = [col for col in data.columns 
                                   if 'Imperv_Pixels' in col and any(year in col for year in ['2020', '2019', '2018', '2017', '2016', '2015'])]
        exclude_cols.extend(current_year_imperv_cols)
        
        # 排除所有Imperv_Ratio相关变量（避免数据泄露）
        imperv_ratio_cols = [col for col in data.columns if 'Imperv_Ratio' in col]
        exclude_cols.extend(imperv_ratio_cols)
        self.logger.info(f"排除Imperv_Ratio相关变量: {len(imperv_ratio_cols)} 个")
        
        # 排除其他可能的目标变量相关特征
        other_target_cols = [col for col in data.columns 
                           if any(keyword in col.lower() for keyword in ['expansion', 'growth', 'change', 'delta'])]
        exclude_cols.extend(other_target_cols)
        
        # 去重
        exclude_cols = list(set(exclude_cols))
        
        # 选择数值特征
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_columns if col not in exclude_cols]
        
        X = data[feature_columns].copy()
        
        # 处理无穷大值和NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        self.logger.info(f"特征数量: {X.shape[1]}, 样本数量: {X.shape[0]}")
        
        # 训练模型
        train_result = self.train_xgboost_model(X, y, target_variable)
        
        # 计算特征重要性（包含SHAP分析）
        importance_result = self.calculate_feature_importance(target_variable)
        
        # 保存城市级别SHAP值（包含空间信息）
        self.save_city_level_shap_values_with_spatial_info(target_variable, data)
        
        # 合并结果
        analysis_result = {
            'target_variable': target_variable,
            'model_performance': train_result['performance'],
            'feature_importance': importance_result,
            'feature_names': train_result['feature_names']
        }
        
        self.logger.info(f"XGBoost分析完成，目标变量: {target_variable}")
        
        return analysis_result
        
    def train_xgboost_model(self, 
                           X: pd.DataFrame, 
                           y: pd.Series,
                           target_name: str,
                           test_size: float = 0.2,
                           cv_folds: int = 5,
                           **model_params) -> Dict:
        """训练XGBoost模型
        
        Args:
            X: 特征矩阵
            y: 目标变量
            target_name: 目标变量名称
            test_size: 测试集比例
            cv_folds: 交叉验证折数
            **model_params: 模型参数
        
        Returns:
            训练结果字典
        """
        self.logger.info(f"开始训练XGBoost模型，目标变量: {target_name}")
        
        # 合并配置参数和传入参数
        final_params = self.config.model_params['xgboost'].copy()
        final_params.update(model_params)
        
        # 分割数据
        X_train, X_test, y_train, y_test = split_data(
            X, y, test_size=test_size, 
            random_state=final_params.get('random_state', 42)
        )
        
        # 存储数据用于后续分析
        self.training_data[target_name] = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test
        }
        
        # 创建和训练模型
        model = xgb.XGBRegressor(**final_params)
        
        self.logger.info("训练模型中...")
        model.fit(X_train, y_train)
        
        # 存储模型
        self.models[target_name] = model
        
        # 预测
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # 计算性能指标
        performance = self._calculate_model_performance(
            y_train, y_train_pred, y_test, y_test_pred
        )
        
        # 交叉验证
        cv_scores = self._perform_cross_validation(
            model, X, y, cv_folds, final_params.get('random_state', 42)
        )
        performance.update(cv_scores)
        
        # 存储性能结果
        self.model_performance[target_name] = performance
        
        self.logger.info(f"模型训练完成，测试集R²: {format_number(performance['test_r2'])}")
        
        return {
            'model': model,
            'performance': performance,
            'feature_names': list(X.columns)
        }
    
    def _calculate_model_performance(self, 
                                   y_train_true: pd.Series, 
                                   y_train_pred: np.ndarray,
                                   y_test_true: pd.Series, 
                                   y_test_pred: np.ndarray) -> Dict:
        """计算模型性能指标"""
        performance = {
            # 训练集性能
            'train_r2': r2_score(y_train_true, y_train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train_true, y_train_pred)),
            'train_mae': mean_absolute_error(y_train_true, y_train_pred),
            
            # 测试集性能
            'test_r2': r2_score(y_test_true, y_test_pred),
            'test_rmse': np.sqrt(mean_squared_error(y_test_true, y_test_pred)),
            'test_mae': mean_absolute_error(y_test_true, y_test_pred),
            
            # 样本数量
            'train_samples': len(y_train_true),
            'test_samples': len(y_test_true)
        }
        
        # 计算过拟合指标
        performance['overfitting_score'] = performance['train_r2'] - performance['test_r2']
        
        return performance
    
    def _perform_cross_validation(self, 
                                model: xgb.XGBRegressor, 
                                X: pd.DataFrame, 
                                y: pd.Series, 
                                cv_folds: int,
                                random_state: int) -> Dict:
        """执行交叉验证"""
        self.logger.info(f"执行 {cv_folds} 折交叉验证")
        
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        
        # R²交叉验证
        cv_r2_scores = cross_val_score(
            model, X, y, cv=kfold, scoring='r2', n_jobs=-1
        )
        
        # RMSE交叉验证
        cv_rmse_scores = cross_val_score(
            model, X, y, cv=kfold, scoring='neg_root_mean_squared_error', n_jobs=-1
        )
        cv_rmse_scores = -cv_rmse_scores  # 转换为正值
        
        return {
            'cv_r2_mean': cv_r2_scores.mean(),
            'cv_r2_std': cv_r2_scores.std(),
            'cv_r2_scores': cv_r2_scores.tolist(),
            'cv_rmse_mean': cv_rmse_scores.mean(),
            'cv_rmse_std': cv_rmse_scores.std(),
            'cv_rmse_scores': cv_rmse_scores.tolist()
        }
    
    def calculate_feature_importance(self, 
                                   target_name: str,
                                   methods: List[str] = None) -> Dict:
        """计算特征重要性
        
        Args:
            target_name: 目标变量名称
            methods: 计算方法列表 ['xgboost', 'permutation', 'shap']
        
        Returns:
            特征重要性结果字典
        """
        if target_name not in self.models:
            raise ValueError(f"未找到目标变量 {target_name} 的模型")
        
        if methods is None:
            methods = ['xgboost', 'permutation', 'shap']
        
        self.logger.info(f"计算特征重要性，方法: {methods}")
        
        model = self.models[target_name]
        data = self.training_data[target_name]
        X_train, X_test = data['X_train'], data['X_test']
        y_train, y_test = data['y_train'], data['y_test']
        
        importance_results = {}
        
        # 1. XGBoost内置重要性
        if 'xgboost' in methods:
            self.logger.info("计算XGBoost内置重要性")
            
            # 获取不同类型的重要性
            importance_types = ['weight', 'gain', 'cover']
            for imp_type in importance_types:
                try:
                    importance = model.get_booster().get_score(importance_type=imp_type)
                    # 转换为DataFrame格式
                    imp_df = pd.DataFrame([
                        {'feature': k, 'importance': v} 
                        for k, v in importance.items()
                    ])
                    if not imp_df.empty:
                        imp_df = imp_df.sort_values('importance', ascending=False)
                        importance_results[f'xgboost_{imp_type}'] = imp_df
                except Exception as e:
                    self.logger.warning(f"计算XGBoost {imp_type} 重要性失败: {e}")
        
        # 2. 排列重要性
        if 'permutation' in methods:
            self.logger.info("计算排列重要性")
            try:
                perm_importance = permutation_importance(
                    model, X_test, y_test, 
                    n_repeats=10, random_state=42, n_jobs=-1
                )
                
                perm_df = pd.DataFrame({
                    'feature': X_test.columns,
                    'importance': perm_importance.importances_mean,
                    'std': perm_importance.importances_std
                }).sort_values('importance', ascending=False)
                
                importance_results['permutation'] = perm_df
                
            except Exception as e:
                self.logger.warning(f"计算排列重要性失败: {e}")
        
        # 3. SHAP重要性
        if 'shap' in methods:
            self.logger.info("计算SHAP重要性")
            try:
                shap_importance = self._calculate_shap_importance(
                    target_name, X_train, X_test
                )
                if shap_importance is not None:
                    importance_results['shap'] = shap_importance
                    
            except Exception as e:
                self.logger.warning(f"计算SHAP重要性失败: {e}")
        
        # 存储结果
        self.feature_importance[target_name] = importance_results
        
        self.logger.info(f"特征重要性计算完成，共计算了 {len(importance_results)} 种方法")
        
        return importance_results
    
    def _calculate_shap_importance(self, 
                                 target_name: str,
                                 X_train: pd.DataFrame, 
                                 X_test: pd.DataFrame) -> Optional[pd.DataFrame]:
        """计算SHAP重要性"""
        try:
            model = self.models[target_name]
            
            # 创建SHAP解释器
            explainer = shap.TreeExplainer(model)
            
            # 计算SHAP值（使用训练集的子样本以提高速度）
            if self.config.shap_config['sample_size'] is None:
                sample_size = len(X_train)  # 使用全部数据
                X_sample = X_train
            else:
                sample_size = min(self.config.shap_config['sample_size'], len(X_train))
                X_sample = X_train.sample(n=sample_size, random_state=42)
            
            self.logger.info(f"计算SHAP值，样本数: {sample_size}")
            shap_values = explainer.shap_values(X_sample)
            
            # 存储SHAP值和解释器
            self.shap_values[target_name] = {
                'shap_values': shap_values,
                'base_value': explainer.expected_value,
                'data': X_sample,
                'feature_names': list(X_sample.columns)
            }
            self.shap_explainers[target_name] = explainer
            
            # 计算平均绝对SHAP值作为重要性
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
            shap_df = pd.DataFrame({
                'feature': X_sample.columns,
                'importance': mean_abs_shap
            }).sort_values('importance', ascending=False)
            
            return shap_df
            
        except Exception as e:
            self.logger.error(f"SHAP计算失败: {e}")
            return None
    
    def save_city_level_shap_values(self, target_name: str) -> Optional[Path]:
        """保存城市级别的SHAP值
        
        Args:
            target_name: 目标变量名称
        
        Returns:
            保存文件的路径
        """
        if target_name not in self.shap_values:
            self.logger.warning(f"未找到目标变量 {target_name} 的SHAP值")
            return None
        
        try:
            shap_data = self.shap_values[target_name]
            shap_values = shap_data['shap_values']
            sample_data = shap_data['data']
            feature_names = shap_data['feature_names']
            
            # 创建SHAP值DataFrame
            shap_df = pd.DataFrame(
                shap_values, 
                columns=[f'shap_{col}' for col in feature_names],
                index=sample_data.index
            )
            
            # 添加原始数据的索引信息
            if hasattr(sample_data.index, 'names') and len(sample_data.index.names) > 1:
                # 多重索引情况
                for i, name in enumerate(sample_data.index.names):
                    if name:
                        shap_df[name] = sample_data.index.get_level_values(i)
            else:
                # 单一索引情况
                shap_df['sample_id'] = sample_data.index
            
            # 添加基础值
            shap_df['base_value'] = shap_data['base_value']
            
            # 保存文件
            filepath = self.config.get_output_path('shap_values', target_name)
            shap_df.to_csv(filepath, index=False, encoding='utf-8-sig')
            
            self.logger.info(f"城市级别SHAP值已保存到: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"保存城市级别SHAP值失败: {e}")
            return None
    
    def save_city_level_shap_values_with_spatial_info(self, target_name: str, original_data: pd.DataFrame) -> Optional[Path]:
        """保存包含空间信息的城市级别SHAP值
        
        Args:
            target_name: 目标变量名称
            original_data: 原始数据，包含城市ID、年份、经纬度等信息
        
        Returns:
            保存文件的路径
        """
        if target_name not in self.shap_values:
            self.logger.warning(f"未找到目标变量 {target_name} 的SHAP值")
            return None
        
        try:
            shap_data = self.shap_values[target_name]
            shap_values = shap_data['shap_values']
            sample_data = shap_data['data']
            feature_names = shap_data['feature_names']
            
            # 创建SHAP值DataFrame
            shap_df = pd.DataFrame(
                shap_values, 
                columns=[f'shap_{col}' for col in feature_names],
                index=sample_data.index
            )
            
            # 从原始数据中提取空间信息
            spatial_columns = []
            
            # 查找城市ID列
            city_id_cols = [col for col in original_data.columns if 'city' in col.lower() and 'id' in col.lower()]
            if city_id_cols:
                spatial_columns.extend(city_id_cols)
            elif 'City_ID' in original_data.columns:
                spatial_columns.append('City_ID')
            elif 'city_id' in original_data.columns:
                spatial_columns.append('city_id')
            
            # 查找年份列
            year_cols = [col for col in original_data.columns if col.lower() in ['year', 'yr']]
            if year_cols:
                spatial_columns.extend(year_cols)
            
            # 查找经纬度列
            coord_cols = [col for col in original_data.columns 
                         if any(keyword in col.lower() for keyword in ['longitude', 'latitude', 'lon', 'lat', 'lng'])]
            if coord_cols:
                spatial_columns.extend(coord_cols)
            
            # 查找城市名称列
            name_cols = [col for col in original_data.columns 
                        if any(keyword in col.lower() for keyword in ['name', 'city_name', 'cityname'])]
            if name_cols:
                spatial_columns.extend(name_cols)
            
            # 添加空间信息到SHAP DataFrame
            for col in spatial_columns:
                if col in original_data.columns:
                    # 根据索引匹配添加空间信息
                    matched_data = original_data.loc[sample_data.index, col] if col in original_data.columns else None
                    if matched_data is not None:
                        shap_df[col] = matched_data.values
            
            # 添加基础值
            shap_df['base_value'] = shap_data['base_value']
            
            # 重新排列列顺序，将空间信息放在前面
            spatial_cols_in_df = [col for col in spatial_columns if col in shap_df.columns]
            shap_cols = [col for col in shap_df.columns if col.startswith('shap_')]
            other_cols = [col for col in shap_df.columns if col not in spatial_cols_in_df and not col.startswith('shap_')]
            
            column_order = spatial_cols_in_df + shap_cols + other_cols
            shap_df = shap_df[column_order]
            
            # 保存文件
            filepath = self.config.get_output_path(f'shap_values_by_city_{target_name}.csv')
            shap_df.to_csv(filepath, index=False, encoding='utf-8-sig')
            
            self.logger.info(f"包含空间信息的城市级别SHAP值已保存到: {filepath}")
            self.logger.info(f"包含的空间信息列: {spatial_cols_in_df}")
            self.logger.info(f"SHAP特征数量: {len(shap_cols)}")
            
            return filepath
            
        except Exception as e:
            self.logger.error(f"保存包含空间信息的城市级别SHAP值失败: {e}")
            self.logger.error(f"错误详情: {traceback.format_exc()}")
            return None
    
    def create_composite_importance(self, 
                                  target_name: str,
                                  weights: Dict[str, float] = None) -> pd.DataFrame:
        """创建综合特征重要性
        
        Args:
            target_name: 目标变量名称
            weights: 各方法的权重字典
        
        Returns:
            综合重要性DataFrame
        """
        if target_name not in self.feature_importance:
            raise ValueError(f"未找到目标变量 {target_name} 的特征重要性")
        
        importance_data = self.feature_importance[target_name]
        
        if weights is None:
            # 默认权重
            weights = {
                'xgboost_gain': 0.3,
                'permutation': 0.3,
                'shap': 0.4
            }
        
        self.logger.info("创建综合特征重要性")
        
        # 收集所有特征
        all_features = set()
        for method_data in importance_data.values():
            if isinstance(method_data, pd.DataFrame) and 'feature' in method_data.columns:
                all_features.update(method_data['feature'].tolist())
        
        # 创建综合重要性
        composite_scores = {}
        
        for feature in all_features:
            weighted_score = 0
            total_weight = 0
            
            for method, weight in weights.items():
                if method in importance_data:
                    method_data = importance_data[method]
                    if isinstance(method_data, pd.DataFrame):
                        feature_row = method_data[method_data['feature'] == feature]
                        if not feature_row.empty:
                            # 标准化重要性分数（0-1范围）
                            max_importance = method_data['importance'].max()
                            if max_importance > 0:
                                normalized_score = feature_row['importance'].iloc[0] / max_importance
                                weighted_score += normalized_score * weight
                                total_weight += weight
            
            if total_weight > 0:
                composite_scores[feature] = weighted_score / total_weight
            else:
                composite_scores[feature] = 0
        
        # 创建结果DataFrame
        composite_df = pd.DataFrame([
            {'feature': feature, 'composite_importance': score}
            for feature, score in composite_scores.items()
        ]).sort_values('composite_importance', ascending=False)
        
        # 添加到重要性结果中
        self.feature_importance[target_name]['composite'] = composite_df
        
        self.logger.info(f"综合特征重要性创建完成，共 {len(composite_df)} 个特征")
        
        return composite_df
    
    def categorize_importance_by_type(self, 
                                    target_name: str,
                                    method: str = 'composite') -> Dict[str, pd.DataFrame]:
        """按类型分类特征重要性
        
        Args:
            target_name: 目标变量名称
            method: 重要性计算方法
        
        Returns:
            按类型分类的重要性字典
        """
        if target_name not in self.feature_importance:
            raise ValueError(f"未找到目标变量 {target_name} 的特征重要性")
        
        if method not in self.feature_importance[target_name]:
            raise ValueError(f"未找到方法 {method} 的重要性结果")
        
        importance_df = self.feature_importance[target_name][method]
        feature_names = importance_df['feature'].tolist()
        
        # 使用配置中的特征分类
        categorized_features = categorize_features(
            feature_names, 
            self.config.feature_categories
        )
        
        # 按类别组织重要性
        categorized_importance = {}
        
        for category, features in categorized_features.items():
            if features:  # 只处理非空类别
                category_df = importance_df[
                    importance_df['feature'].isin(features)
                ].copy()
                
                if not category_df.empty:
                    categorized_importance[category] = category_df
        
        self.logger.info(f"特征重要性按类型分类完成，共 {len(categorized_importance)} 个类别")
        
        return categorized_importance
    
    def save_feature_importance(self, target_name: str, filepath: Path = None):
        """保存特征重要性结果
        
        Args:
            target_name: 目标变量名称
            filepath: 保存路径
        """
        if target_name not in self.feature_importance:
            raise ValueError(f"未找到目标变量 {target_name} 的特征重要性")
        
        if filepath is None:
            filepath = self.config.get_output_path('feature_importance', target_name)
        
        importance_data = self.feature_importance[target_name]
        
        # 保存每种方法的重要性
        for method, data in importance_data.items():
            if isinstance(data, pd.DataFrame):
                method_filepath = filepath.parent / f"{filepath.stem}_{method}.csv"
                data.to_csv(method_filepath, index=False, encoding='utf-8-sig')
                self.logger.info(f"{method} 重要性已保存到: {method_filepath}")
    
    def save_model(self, target_name: str, filepath: Path = None):
        """保存训练好的模型
        
        Args:
            target_name: 目标变量名称
            filepath: 保存路径
        """
        if target_name not in self.models:
            raise ValueError(f"未找到目标变量 {target_name} 的模型")
        
        if filepath is None:
            filepath = self.config.output_dir / f"model_{target_name}.pkl"
        
        model = self.models[target_name]
        joblib.dump(model, filepath)
        
        self.logger.info(f"模型已保存到: {filepath}")
    
    def create_performance_summary(self) -> pd.DataFrame:
        """创建模型性能摘要
        
        Returns:
            性能摘要DataFrame
        """
        if not self.model_performance:
            return pd.DataFrame()
        
        summary_data = []
        
        for target_name, performance in self.model_performance.items():
            summary = {
                'target_variable': target_name,
                'train_r2': performance.get('train_r2', np.nan),
                'test_r2': performance.get('test_r2', np.nan),
                'cv_r2_mean': performance.get('cv_r2_mean', np.nan),
                'cv_r2_std': performance.get('cv_r2_std', np.nan),
                'test_rmse': performance.get('test_rmse', np.nan),
                'test_mae': performance.get('test_mae', np.nan),
                'overfitting_score': performance.get('overfitting_score', np.nan),
                'train_samples': performance.get('train_samples', 0),
                'test_samples': performance.get('test_samples', 0)
            }
            summary_data.append(summary)
        
        return pd.DataFrame(summary_data)
    
    def get_analysis_summary(self) -> Dict:
        """获取分析摘要
        
        Returns:
            分析摘要字典
        """
        summary = {
            'trained_models': list(self.models.keys()),
            'model_count': len(self.models),
            'feature_importance_methods': {},
            'shap_analysis_completed': list(self.shap_values.keys()),
            'performance_summary': self.create_performance_summary().to_dict('records')
        }
        
        # 统计特征重要性方法
        for target, importance_data in self.feature_importance.items():
            summary['feature_importance_methods'][target] = list(importance_data.keys())
        
        return summary