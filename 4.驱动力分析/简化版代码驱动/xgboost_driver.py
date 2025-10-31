# -*- coding: utf-8 -*-
"""
XGBoost驱动力分析 - 标准化扩张量专用版本
专注于分析标准化扩张量(Normalized Expansion)的驱动机制

功能:
1. 加载不透水面增长数据和驱动要素数据
2. 计算标准化扩张量：按年标准化expansion，公式为(expansion - 年均值)/年标准差
3. 使用XGBoost模型训练和预测
4. 进行SHAP分析，输出每个城市的SHAP值
5. 输出模型性能指标和特征重要性表格

作者: 驱动力分析系统
创建时间: 2025年
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime

# 机器学习相关
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder

# SHAP分析
import shap

# 忽略警告
warnings.filterwarnings('ignore')

class XGBoostDriverAnalysis:
    """XGBoost驱动力分析类 - 专注于标准化扩张量分析"""
    
    def __init__(self):
        """初始化分析器"""
        # 设置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # 数据路径配置
        self.base_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析")
        self.growth_data_path = self.base_dir / "输入数据" / "不透水面每年的数据_with_growth.csv"
        self.driver_data_path = self.base_dir / "输入数据" / "各要素数据集.csv"
        
        # 输出目录
        self.output_dir = self.base_dir / "简化版代码驱动" / "输出结果"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 时间范围配置
        self.start_year = 2001
        self.end_year = 2020
        
        # 模型参数
        self.xgb_params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1
        }
        
        # 数据存储
        self.raw_data = None
        self.processed_data = None
        self.model = None
        self.feature_names = None
        self.results = {}
        
        self.logger.info("XGBoost驱动力分析器初始化完成")
    
    def load_data(self) -> pd.DataFrame:
        """加载不透水面增长数据和驱动要素数据并合并"""
        self.logger.info("开始加载数据...")
        
        # 尝试不同编码格式
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
        
        # 加载不透水面增长数据
        growth_data = None
        for encoding in encodings:
            try:
                growth_data = pd.read_csv(self.growth_data_path, encoding=encoding)
                self.logger.info(f"不透水面增长数据加载成功，编码: {encoding}")
                break
            except Exception as e:
                continue
        
        if growth_data is None:
            raise ValueError(f"无法加载不透水面增长数据: {self.growth_data_path}")
        
        # 加载驱动要素数据
        driver_data = None
        for encoding in encodings:
            try:
                driver_data = pd.read_csv(self.driver_data_path, encoding=encoding)
                self.logger.info(f"驱动要素数据加载成功，编码: {encoding}")
                break
            except Exception as e:
                continue
        
        if driver_data is None:
            raise ValueError(f"无法加载驱动要素数据: {self.driver_data_path}")
        
        self.logger.info(f"不透水面增长数据形状: {growth_data.shape}")
        self.logger.info(f"驱动要素数据形状: {driver_data.shape}")
        
        # 通过old_fid合并数据
        if 'old_fid' not in growth_data.columns:
            raise ValueError("不透水面增长数据缺少old_fid字段")
        if 'old_fid' not in driver_data.columns:
            raise ValueError("驱动要素数据缺少old_fid字段")
        
        # 合并数据
        self.raw_data = pd.merge(growth_data, driver_data, on='old_fid', how='inner')
        self.logger.info(f"合并后数据形状: {self.raw_data.shape}")
        
        return self.raw_data
    
    def prepare_panel_data(self) -> pd.DataFrame:
        """准备面板数据格式，计算标准化扩张量"""
        self.logger.info("开始准备面板数据...")
        
        if self.raw_data is None:
            raise ValueError("请先加载数据")
        
        # 创建面板数据列表
        panel_data_list = []
        
        # 获取年度增长量列
        growth_columns = [col for col in self.raw_data.columns if col.startswith('impervious_grow_nub_')]
        
        # 为每个城市和年份创建记录
        for _, row in self.raw_data.iterrows():
            old_fid = row['old_fid']
            
            for growth_col in growth_columns:
                # 提取年份
                year = int(growth_col.split('_')[-1])
                
                # 只处理指定时间范围内的数据
                if year < self.start_year or year > self.end_year:
                    continue
                
                # 获取年度扩张量
                expansion = row[growth_col]
                
                # 跳过缺失值
                if pd.isna(expansion):
                    continue
                
                # 创建记录
                record = {
                    'old_fid': old_fid,
                    'year': year,
                    'expansion': expansion
                }
                
                # 添加驱动要素
                # 地形因子
                record['DEM_MEAN'] = row.get('DEM_MEAN', np.nan)
                record['SLOPE_MEAN'] = row.get('SLOPE_MEAN', np.nan)
                record['ASPECT_MEA'] = row.get('ASPECT_MEA', np.nan)
                record['DEM_std'] = row.get('DEM_std', np.nan)
                
                # 区位因子
                record['longitude'] = row.get('longitude', np.nan)
                record['latitude'] = row.get('latitude', np.nan)
                record['ocean_distance_km'] = row.get('ocean_distance_km', np.nan)
                record['RIVER_DISTANCE_KM_MULTIPOINT'] = row.get('RIVER_DISTANCE_KM_MULTIPOINT', np.nan)
                
                # 气候因子
                record['TEMP_MEAN'] = row.get('TEMP_MEAN', np.nan)
                record['PRECIP_MEAN'] = row.get('PRECIP_MEAN', np.nan)
                record['SOLAR_RADIATION_MEAN'] = row.get('SOLAR_RADIATION_MEAN', np.nan)
                
                # 时变因子：夜光数据
                ntl_col = f'NTL_{year}'
                if ntl_col in row.index:
                    record['NTL'] = row[ntl_col]
                else:
                    record['NTL'] = np.nan
                
                # 时变因子：人口数据
                pop_col = f'landscan_sum_{year}'
                if pop_col in row.index:
                    record['landscan_sum'] = row[pop_col]
                else:
                    record['landscan_sum'] = np.nan
                
                # 制度环境因子
                record['COUNTRY_ISO'] = row.get('COUNTRY_ISO', '')
                record['FORMER_COLONIAL_POWER'] = row.get('FORMER_COLONIAL_POWER', '')
                record['is_capital'] = row.get('is_capital', 0)
                
                panel_data_list.append(record)
        
        # 转换为DataFrame
        panel_data = pd.DataFrame(panel_data_list)
        self.logger.info(f"面板数据形状: {panel_data.shape}")
        
        # 计算标准化扩张量
        self.logger.info("计算标准化扩张量...")
        panel_data['expansion_normalized'] = np.nan
        
        for year in range(self.start_year, self.end_year + 1):
            year_mask = panel_data['year'] == year
            year_data = panel_data.loc[year_mask, 'expansion']
            
            if len(year_data) > 0 and not year_data.isna().all():
                # 计算年度均值和标准差
                year_mean = year_data.mean()
                year_std = year_data.std()
                
                if year_std > 0:  # 避免除零
                    # 标准化公式：(expansion - 年均值) / 年标准差
                    normalized = (year_data - year_mean) / year_std
                    panel_data.loc[year_mask, 'expansion_normalized'] = normalized
                    
                    self.logger.info(f"{year}年: 均值={year_mean:.4f}, 标准差={year_std:.4f}, 样本数={len(year_data)}")
        
        # 移除缺失目标变量的记录
        panel_data = panel_data.dropna(subset=['expansion_normalized'])
        self.logger.info(f"移除缺失值后数据形状: {panel_data.shape}")
        
        self.processed_data = panel_data
        return panel_data
    
    def prepare_features(self) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """准备特征和目标变量"""
        self.logger.info("准备特征和目标变量...")
        
        if self.processed_data is None:
            raise ValueError("请先准备面板数据")
        
        data = self.processed_data.copy()
        
        # 目标变量
        y = data['expansion_normalized']
        
        # 特征列
        feature_columns = [
            'year',  # 时间趋势
            'DEM_MEAN', 'SLOPE_MEAN', 'ASPECT_MEA', 'DEM_std',  # 地形因子
            'longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT',  # 区位因子
            'TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN',  # 气候因子
            'NTL', 'landscan_sum',  # 时变因子
            'is_capital'  # 制度环境因子
        ]
        
        # 处理分类变量
        categorical_columns = ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER']
        
        # 标签编码
        for col in categorical_columns:
            if col in data.columns:
                le = LabelEncoder()
                # 处理缺失值
                data[col] = data[col].fillna('Unknown')
                data[f'{col}_encoded'] = le.fit_transform(data[col])
                feature_columns.append(f'{col}_encoded')
        
        # 选择特征
        available_features = [col for col in feature_columns if col in data.columns]
        X = data[available_features]
        
        # 处理缺失值 - 使用均值填充数值型特征
        for col in X.columns:
            if X[col].dtype in ['float64', 'int64']:
                X[col] = X[col].fillna(X[col].mean())
        
        self.feature_names = available_features
        self.logger.info(f"特征数量: {len(available_features)}")
        self.logger.info(f"特征列表: {available_features}")
        
        return X, y, available_features
    
    def train_model(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """训练XGBoost模型"""
        self.logger.info("开始训练XGBoost模型...")
        
        # 分割训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.logger.info(f"训练集大小: {X_train.shape}")
        self.logger.info(f"测试集大小: {X_test.shape}")
        
        # 训练模型
        self.model = xgb.XGBRegressor(**self.xgb_params)
        self.model.fit(X_train, y_train)
        
        # 预测
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        # 计算性能指标
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # 交叉验证
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='r2')
        
        # 存储结果
        performance = {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std()
        }
        
        self.results['model_performance'] = performance
        
        self.logger.info(f"模型性能 - 测试集R²: {test_r2:.4f}")
        self.logger.info(f"模型性能 - 测试集RMSE: {test_rmse:.4f}")
        self.logger.info(f"交叉验证R² - 均值: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        return performance
    
    def analyze_feature_importance(self) -> pd.DataFrame:
        """分析特征重要性"""
        self.logger.info("分析特征重要性...")
        
        if self.model is None:
            raise ValueError("请先训练模型")
        
        # 获取特征重要性
        importance_scores = self.model.feature_importances_
        
        # 创建特征重要性DataFrame
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        self.results['feature_importance'] = feature_importance
        
        self.logger.info("特征重要性排序（前10）:")
        for _, row in feature_importance.head(10).iterrows():
            self.logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        return feature_importance
    
    def calculate_shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """计算SHAP值"""
        self.logger.info("计算SHAP值...")
        
        if self.model is None:
            raise ValueError("请先训练模型")
        
        # 创建SHAP解释器
        explainer = shap.TreeExplainer(self.model)
        
        # 计算SHAP值（如果数据量太大，可以采样）
        if len(X) > 5000:
            self.logger.info(f"数据量较大({len(X)})，采样5000个样本计算SHAP值")
            sample_idx = np.random.choice(len(X), 5000, replace=False)
            X_sample = X.iloc[sample_idx]
            shap_values = explainer.shap_values(X_sample)
            
            # 为完整数据集创建SHAP值DataFrame
            shap_df = pd.DataFrame(index=X.index, columns=self.feature_names)
            shap_df.iloc[sample_idx] = shap_values
        else:
            shap_values = explainer.shap_values(X)
            shap_df = pd.DataFrame(shap_values, index=X.index, columns=self.feature_names)
        
        # 添加城市ID和年份信息
        shap_df['old_fid'] = self.processed_data['old_fid'].values
        shap_df['year'] = self.processed_data['year'].values
        
        self.results['shap_values'] = shap_df
        
        self.logger.info(f"SHAP值计算完成，形状: {shap_df.shape}")
        
        return shap_df
    
    def save_results(self):
        """保存分析结果"""
        self.logger.info("保存分析结果...")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存模型性能
        if 'model_performance' in self.results:
            performance_file = self.output_dir / f"model_performance_{timestamp}.txt"
            with open(performance_file, 'w', encoding='utf-8') as f:
                f.write("XGBoost模型性能报告 - 标准化扩张量分析\n")
                f.write("=" * 50 + "\n\n")
                
                perf = self.results['model_performance']
                f.write(f"训练集R²: {perf['train_r2']:.4f}\n")
                f.write(f"测试集R²: {perf['test_r2']:.4f}\n")
                f.write(f"训练集RMSE: {perf['train_rmse']:.4f}\n")
                f.write(f"测试集RMSE: {perf['test_rmse']:.4f}\n")
                f.write(f"训练集MAE: {perf['train_mae']:.4f}\n")
                f.write(f"测试集MAE: {perf['test_mae']:.4f}\n")
                f.write(f"交叉验证R²均值: {perf['cv_r2_mean']:.4f}\n")
                f.write(f"交叉验证R²标准差: {perf['cv_r2_std']:.4f}\n")
            
            self.logger.info(f"模型性能报告已保存: {performance_file}")
        
        # 保存特征重要性
        if 'feature_importance' in self.results:
            importance_file = self.output_dir / f"feature_importance_{timestamp}.csv"
            self.results['feature_importance'].to_csv(importance_file, index=False, encoding='utf-8-sig')
            self.logger.info(f"特征重要性已保存: {importance_file}")
        
        # 保存SHAP值
        if 'shap_values' in self.results:
            shap_file = self.output_dir / f"shap_values_by_city_{timestamp}.csv"
            self.results['shap_values'].to_csv(shap_file, index=False, encoding='utf-8-sig')
            self.logger.info(f"SHAP值已保存: {shap_file}")
        
        # 保存处理后的数据
        if self.processed_data is not None:
            data_file = self.output_dir / f"processed_panel_data_{timestamp}.csv"
            self.processed_data.to_csv(data_file, index=False, encoding='utf-8-sig')
            self.logger.info(f"处理后数据已保存: {data_file}")
    
    def run_complete_analysis(self):
        """运行完整的分析流程"""
        self.logger.info("开始完整的XGBoost驱动力分析...")
        
        try:
            # 1. 加载数据
            self.load_data()
            
            # 2. 准备面板数据
            self.prepare_panel_data()
            
            # 3. 准备特征
            X, y, feature_names = self.prepare_features()
            
            # 4. 训练模型
            self.train_model(X, y)
            
            # 5. 分析特征重要性
            self.analyze_feature_importance()
            
            # 6. 计算SHAP值
            self.calculate_shap_values(X)
            
            # 7. 保存结果
            self.save_results()
            
            self.logger.info("XGBoost驱动力分析完成！")
            
            return self.results
            
        except Exception as e:
            self.logger.error(f"分析过程中发生错误: {e}")
            raise

def main():
    """主函数"""
    print("XGBoost驱动力分析 - 标准化扩张量专用版本")
    print("=" * 50)
    
    # 创建分析器
    analyzer = XGBoostDriverAnalysis()
    
    # 运行分析
    results = analyzer.run_complete_analysis()
    
    print("\n分析完成！结果已保存到输出目录。")
    print(f"输出目录: {analyzer.output_dir}")
    
    # 显示关键结果
    if 'model_performance' in results:
        perf = results['model_performance']
        print(f"\n模型性能:")
        print(f"  测试集R²: {perf['test_r2']:.4f}")
        print(f"  测试集RMSE: {perf['test_rmse']:.4f}")
        print(f"  交叉验证R²: {perf['cv_r2_mean']:.4f} ± {perf['cv_r2_std']:.4f}")
    
    if 'feature_importance' in results:
        print(f"\n特征重要性前5名:")
        for _, row in results['feature_importance'].head(5).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")

if __name__ == "__main__":
    main()