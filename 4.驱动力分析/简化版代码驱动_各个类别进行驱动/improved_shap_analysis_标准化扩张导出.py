#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
改进的SHAP值分析脚本
解决原始脚本中SHAP值大量空值的问题，并生成适合空间展示的综合SHAP重要性表

主要改进：
1. 为所有样本计算SHAP值，不进行采样
2. 按城市(old_fid)聚合所有年份的SHAP值
3. 计算每个驱动要素的平均绝对SHAP值
4. 输出城市级别的综合SHAP重要性表格

作者: 锐多宝
日期: 2025-01-12
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from pathlib import Path
import logging
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import warnings
warnings.filterwarnings('ignore')

class ImprovedSHAPAnalysis:
    """
    改进的SHAP值分析类
    专门用于生成适合空间展示的综合SHAP重要性表
    """
    
    def __init__(self):
        # 设置路径
        self.base_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\简化版代码驱动_各个类别进行驱动\输出结果\cluster3")
        self.data_dir = self.base_dir / "数据"
        self.output_dir = self.base_dir / "输出结果"
        self.models_dir = self.base_dir / "保存的模型"
        
        # 确保目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置日志
        self.setup_logging()
        
        # 初始化变量
        self.growth_data = None
        self.driver_data = None
        self.processed_data = None
        self.model = None
        self.feature_names = None
        self.scaler = StandardScaler()
        
        # 模型文件路径
        self.model_file = self.models_dir / "xgboost_model.pkl"
        self.scaler_file = self.models_dir / "scaler.pkl"
        self.features_file = self.models_dir / "feature_names.pkl"
        
    def setup_logging(self):
        """设置日志"""
        log_file = self.output_dir / f"improved_shap_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        
    def load_data(self):
        """加载数据"""
        self.logger.info("加载数据...")
        
        # 定义数据文件路径
        growth_data_file = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16/4.驱动力分析\简化版代码驱动_各个类别进行驱动\输入数据\不透水面每年的数据_with_growth.csv")
        driver_data_file = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16/4.驱动力分析\简化版代码驱动_各个类别进行驱动\输入数据\各要素数据集.csv")
        # 筛选数据 只筛选Cluster为1的数据进行数据训练等。
        cluster = 3
        # 使用实际存在的聚类结果文件路径
        cluster_data_file = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16/4.驱动力分析\简化版代码驱动_各个类别进行驱动\输入数据\聚类结果.csv")
        
        # 详细检查文件是否存在并输出日志
        self.logger.info(f"检查增长数据文件: {growth_data_file}")
        self.logger.info(f"文件是否存在: {growth_data_file.exists()}")
        if not growth_data_file.exists():
            self.logger.error(f"增长数据文件不存在: {growth_data_file}")
            self.logger.error("请确保以下文件存在:")
            self.logger.error("1. 不透水面每年的数据_with_growth.csv")
            self.logger.error("2. 该文件应包含old_fid字段和各年份的impervious_grow_nub_YYYY列")
            raise FileNotFoundError(f"找不到增长数据文件: {growth_data_file}")
            
        self.logger.info(f"检查驱动要素数据文件: {driver_data_file}")
        self.logger.info(f"文件是否存在: {driver_data_file.exists()}")
        if not driver_data_file.exists():
            self.logger.error(f"驱动要素数据文件不存在: {driver_data_file}")
            self.logger.error("请确保以下文件存在:")
            self.logger.error("1. 各要素数据集.csv")
            self.logger.error("2. 该文件应包含old_fid字段和各种驱动要素列")
            raise FileNotFoundError(f"找不到驱动要素数据文件: {driver_data_file}")
            
        self.logger.info(f"检查聚类结果文件: {cluster_data_file}")
        self.logger.info(f"文件是否存在: {cluster_data_file.exists()}")
        if not cluster_data_file.exists():
            self.logger.error(f"聚类结果文件不存在: {cluster_data_file}")
            self.logger.error("请确保以下文件存在:")
            self.logger.error("1. 城市聚类结果.csv (位于3.聚类目录下)")
            self.logger.error("2. 该文件应包含old_fid和Cluster字段")
            raise FileNotFoundError(f"找不到聚类结果文件: {cluster_data_file}")
        
        # 加载增长数据
        self.growth_data = pd.read_csv(growth_data_file)
        self.logger.info(f"加载增长数据: {self.growth_data.shape}")
        
        # 加载驱动要素数据
        self.driver_data = pd.read_csv(driver_data_file)
        self.logger.info(f"加载驱动要素数据: {self.driver_data.shape}")
        
        # 加载聚类结果数据
        cluster_data = pd.read_csv(cluster_data_file)
        self.logger.info(f"加载聚类结果数据: {cluster_data.shape}")
        
        # 检查聚类数据是否包含必要字段
        # 检查是否有FID或old_fid字段
        id_field = None
        if 'old_fid' in cluster_data.columns:
            id_field = 'old_fid'
        elif 'FID' in cluster_data.columns:
            id_field = 'FID'
        else:
            raise ValueError("聚类结果数据缺少old_fid或FID字段")
        
        if 'Cluster' not in cluster_data.columns:
            raise ValueError("聚类结果数据缺少Cluster字段")
        
        self.logger.info(f"使用字段 {id_field} 作为城市ID")
        
        # 筛选出指定cluster的ID
        cluster_filtered = cluster_data[cluster_data['Cluster'] == cluster]
        target_old_fids = set(cluster_filtered[id_field].tolist())
        self.logger.info(f"Cluster {cluster} 包含 {len(target_old_fids)} 个城市")
        
        # 通过old_fid字段合并数据
        if 'old_fid' not in self.growth_data.columns:
            raise ValueError("增长数据缺少old_fid字段")
        if 'old_fid' not in self.driver_data.columns:
            raise ValueError("驱动要素数据缺少old_fid字段")
        
        # 合并数据
        self.merged_data = pd.merge(self.growth_data, self.driver_data, on='old_fid', how='inner')
        self.logger.info(f"合并后数据: {self.merged_data.shape}")
        
        # 根据cluster筛选数据，只保留指定cluster的数据
        # 如果聚类数据使用的是FID字段而不是old_fid，需要进行映射
        if id_field == 'FID':
            # 假设FID和old_fid是相同的值，直接使用
            self.logger.info("聚类数据使用FID字段，假设与old_fid值相同")
        
        original_count = len(self.merged_data)
        self.merged_data = self.merged_data[self.merged_data['old_fid'].isin(target_old_fids)]
        filtered_count = len(self.merged_data)
        self.logger.info(f"Cluster {cluster} 筛选: {original_count} -> {filtered_count} 行数据 (保留 {filtered_count/original_count*100:.1f}%)")
        
        if filtered_count == 0:
            raise ValueError(f"筛选后没有数据！请检查Cluster {cluster} 是否存在于聚类结果中")
        
        # 立即删除所有不需要的带年份后缀的时变要素列，只保留增长列
        cols_to_keep = ['old_fid']
        
        # 只保留2001-2020年的impervious_grow_nub_增长列（作为目标变量，不是驱动要素）
        for year in range(2001, 2021):
            growth_col = f'impervious_grow_nub_{year}'
            if growth_col in self.merged_data.columns:
                cols_to_keep.append(growth_col)
        
        # 保留非时变驱动要素
        non_temporal_cols = ['DEM_MEAN', 'SLOPE_MEAN', 'ASPECT_MEA', 'DEM_std',
                           'longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT',
                           'TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN',
                           'COUNTRY_ISO', 'FORMER_COLONIAL_POWER', 'is_capital']
        for col in non_temporal_cols:
            if col in self.merged_data.columns:
                cols_to_keep.append(col)
        
        # 只添加2001-2020年的时变要素（NTL和landscan_sum）
        for year in range(2001, 2021):
            ntl_col = f'NTL_{year}'
            pop_col = f'landscan_sum_{year}'
            if ntl_col in self.merged_data.columns:
                cols_to_keep.append(ntl_col)
            if pop_col in self.merged_data.columns:
                cols_to_keep.append(pop_col)
        
        # 删除所有不在保留列表中的列，特别是超出年份范围的时变要素
        all_cols = list(self.merged_data.columns)
        cols_to_drop = []
        for col in all_cols:
            if col not in cols_to_keep:
                cols_to_drop.append(col)
        
        if cols_to_drop:
            self.logger.info(f"删除不需要的列: {len(cols_to_drop)} 个")
            # 只显示前10个被删除的列用于调试
            self.logger.info(f"删除的列示例: {cols_to_drop[:10]}")
            self.merged_data = self.merged_data.drop(columns=cols_to_drop)
        
        # 只保留需要的列
        self.merged_data = self.merged_data[cols_to_keep]
        self.logger.info(f"清理后数据: {self.merged_data.shape}")
        self.logger.info(f"保留的列: {list(self.merged_data.columns)}")
        
    def prepare_panel_data(self):
        """准备面板数据"""
        self.logger.info("准备面板数据...")
        
        # 获取年份列表（2001-2020）
        years = list(range(2001, 2021))
        
        panel_data_list = []
        
        for year in years:
            # 获取当年的增长数据
            growth_col = f'impervious_grow_nub_{year}'
            if growth_col not in self.merged_data.columns:
                self.logger.warning(f"跳过年份 {year}，找不到列 {growth_col}")
                continue
            
            # 创建当年的数据
            year_data = self.merged_data[['old_fid', growth_col]].copy()
            year_data['year'] = year
            year_data['standardized_expansion'] = year_data[growth_col]
            
            # 添加驱动要素数据
            # 1. 地形因子（非时变）
            terrain_cols = ['DEM_MEAN', 'SLOPE_MEAN', 'ASPECT_MEA', 'DEM_std']
            for col in terrain_cols:
                if col in self.merged_data.columns:
                    year_data[col] = self.merged_data[col]
            
            # 2. 区位因子（非时变）
            location_cols = ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT']
            for col in location_cols:
                if col in self.merged_data.columns:
                    year_data[col] = self.merged_data[col]
            
            # 3. 气候因子（非时变）
            climate_cols = ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN']
            for col in climate_cols:
                if col in self.merged_data.columns:
                    year_data[col] = self.merged_data[col]
            
            # 4. 制度环境因子（非时变）
            institutional_cols = ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER', 'is_capital']
            for col in institutional_cols:
                if col in self.merged_data.columns:
                    year_data[col] = self.merged_data[col]
            
            # 5. 时变因子：只使用对应年份的数据
            # 夜光数据
            ntl_col = f'NTL_{year}'
            if ntl_col in self.merged_data.columns:
                year_data['NTL'] = self.merged_data[ntl_col]
            else:
                year_data['NTL'] = np.nan
            
            # 人口数据
            pop_col = f'landscan_sum_{year}'
            if pop_col in self.merged_data.columns:
                year_data['landscan_sum'] = self.merged_data[pop_col]
            else:
                year_data['landscan_sum'] = np.nan
            
            # 移除原始增长列
            year_data = year_data.drop(columns=[growth_col])
            
            panel_data_list.append(year_data)
        
        # 合并所有年份数据
        self.processed_data = pd.concat(panel_data_list, ignore_index=True)
        
        # 智能处理缺失值，避免丢失重要数据
        initial_rows = len(self.processed_data)
        
        # 检查6626-7140范围的数据
        target_range = range(6626, 7141)
        target_data_before = self.processed_data[self.processed_data['old_fid'].isin(target_range)]
        self.logger.info(f"处理缺失值前，6626-7140范围数据: {len(target_data_before)} 行")
        
        # 分析缺失值模式
        missing_info = self.processed_data.isnull().sum()
        problematic_cols = []
        for col, missing_count in missing_info.items():
            if missing_count > 0:
                missing_rate = missing_count / len(self.processed_data) * 100
                self.logger.info(f"列 {col}: {missing_count} 个缺失值 ({missing_rate:.1f}%)")
                if missing_rate > 50:  # 超过50%缺失的列
                    problematic_cols.append(col)
        
        if problematic_cols:
            self.logger.warning(f"发现高缺失率列: {problematic_cols}")
            
            # 对于FORMER_COLONIAL_POWER等分类变量，用'Unknown'填充
            for col in problematic_cols:
                if col in ['FORMER_COLONIAL_POWER', 'COUNTRY_ISO']:
                    self.logger.info(f"用'Unknown'填充分类变量 {col} 的缺失值")
                    self.processed_data[col] = self.processed_data[col].fillna('Unknown')
                elif self.processed_data[col].dtype in ['float64', 'int64']:
                    # 对于数值变量，用均值填充
                    mean_val = self.processed_data[col].mean()
                    self.logger.info(f"用均值 {mean_val:.2f} 填充数值变量 {col} 的缺失值")
                    self.processed_data[col] = self.processed_data[col].fillna(mean_val)
        
        # 对剩余的少量缺失值进行处理
        remaining_missing = self.processed_data.isnull().sum().sum()
        if remaining_missing > 0:
            self.logger.info(f"处理剩余的 {remaining_missing} 个缺失值")
            
            # 对于分类变量用'Unknown'填充
            for col in self.processed_data.columns:
                if self.processed_data[col].dtype == 'object' or self.processed_data[col].dtype.name == 'string':
                    if self.processed_data[col].isnull().any():
                        self.processed_data[col] = self.processed_data[col].fillna('Unknown')
            
            # 对于数值变量用均值填充
            for col in self.processed_data.columns:
                if self.processed_data[col].dtype in ['float64', 'int64']:
                    if self.processed_data[col].isnull().any():
                        self.processed_data[col] = self.processed_data[col].fillna(self.processed_data[col].mean())
        
        # 最后检查是否还有缺失值
        final_missing = self.processed_data.isnull().sum().sum()
        if final_missing > 0:
            self.logger.warning(f"仍有 {final_missing} 个缺失值，将删除这些行")
            self.processed_data = self.processed_data.dropna()
        
        final_rows = len(self.processed_data)
        
        # 再次检查6626-7140范围的数据
        target_data_after = self.processed_data[self.processed_data['old_fid'].isin(target_range)]
        self.logger.info(f"处理缺失值后，6626-7140范围数据: {len(target_data_after)} 行")
        
        if len(target_data_after) == 0 and len(target_data_before) > 0:
            self.logger.error("*** 警告: 6626-7140范围的数据在缺失值处理后完全丢失! ***")
        elif len(target_data_after) > 0:
            self.logger.info(f"*** 成功保留了6626-7140范围的数据: {target_data_after['old_fid'].nunique()} 个城市 ***")
        
        self.logger.info(f"面板数据准备完成: {final_rows} 行 (处理了 {initial_rows - final_rows} 行缺失值)")
        self.logger.info(f"年份范围: {self.processed_data['year'].min()} - {self.processed_data['year'].max()}")
        self.logger.info(f"城市数量: {self.processed_data['old_fid'].nunique()}")
        
    def prepare_features(self):
        """准备特征和目标变量"""
        self.logger.info("准备特征和目标变量...")
        
        # 定义特征列（排除ID、年份和目标变量）
        exclude_cols = ['old_fid', 'year', 'standardized_expansion']
        feature_cols = [col for col in self.processed_data.columns if col not in exclude_cols]
        
        # 准备特征矩阵
        X = self.processed_data[feature_cols].copy()
        y = self.processed_data['standardized_expansion'].copy()
        
        # 处理分类变量 - 对字符串类型的列进行标签编码
        from sklearn.preprocessing import LabelEncoder
        
        for col in X.columns:
            if X[col].dtype == 'object' or X[col].dtype.name == 'string':
                self.logger.info(f"对分类变量 {col} 进行标签编码")
                le = LabelEncoder()
                # 处理缺失值
                X[col] = X[col].fillna('Unknown')
                X[col] = le.fit_transform(X[col].astype(str))
        
        # 处理数值型特征的缺失值
        for col in X.columns:
            if X[col].dtype in ['float64', 'int64']:
                if X[col].isna().any():
                    X[col] = X[col].fillna(X[col].mean())
        
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=feature_cols, index=X.index)
        
        self.feature_names = feature_cols
        
        self.logger.info(f"特征数量: {len(feature_cols)}")
        self.logger.info(f"样本数量: {len(X)}")
        
        return X, y
        
    def save_model(self):
        """保存训练好的模型、标准化器和特征名称"""
        self.logger.info("保存模型和相关组件...")
        
        if self.model is None:
            raise ValueError("没有训练好的模型可以保存")
        
        # 保存XGBoost模型
        with open(self.model_file, 'wb') as f:
            pickle.dump(self.model, f)
        self.logger.info(f"模型已保存: {self.model_file}")
        
        # 保存标准化器
        with open(self.scaler_file, 'wb') as f:
            pickle.dump(self.scaler, f)
        self.logger.info(f"标准化器已保存: {self.scaler_file}")
        
        # 保存特征名称
        with open(self.features_file, 'wb') as f:
            pickle.dump(self.feature_names, f)
        self.logger.info(f"特征名称已保存: {self.features_file}")
        
    def load_model(self):
        """加载已保存的模型、标准化器和特征名称"""
        self.logger.info("加载已保存的模型...")
        
        # 检查文件是否存在
        if not all([self.model_file.exists(), self.scaler_file.exists(), self.features_file.exists()]):
            return False
        
        try:
            # 加载XGBoost模型
            with open(self.model_file, 'rb') as f:
                self.model = pickle.load(f)
            self.logger.info(f"模型已加载: {self.model_file}")
            
            # 加载标准化器
            with open(self.scaler_file, 'rb') as f:
                self.scaler = pickle.load(f)
            self.logger.info(f"标准化器已加载: {self.scaler_file}")
            
            # 加载特征名称
            with open(self.features_file, 'rb') as f:
                self.feature_names = pickle.load(f)
            self.logger.info(f"特征名称已加载: {self.features_file}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"加载模型时发生错误: {e}")
            return False
    
    def check_model_exists(self):
        """检查是否存在已保存的模型"""
        return all([self.model_file.exists(), self.scaler_file.exists(), self.features_file.exists()])
        
    def train_model(self, X, y, force_retrain=False):
        """训练XGBoost模型"""
        # 检查是否存在已保存的模型
        if not force_retrain and self.check_model_exists():
            self.logger.info("发现已保存的模型，尝试加载...")
            if self.load_model():
                self.logger.info("成功加载已保存的模型，跳过训练")
                # 仍需要评估模型性能
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=None
                )
                y_test_pred = self.model.predict(X_test)
                test_r2 = r2_score(y_test, y_test_pred)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
                self.logger.info(f"加载模型性能 - 测试集R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
                
                # 保存预测对比表
                self.prediction_comparison_file = self.save_prediction_comparison_table(X_test, y_test, y_test_pred, X_test.index)
                
                return test_r2, test_rmse
            else:
                self.logger.warning("加载模型失败，将重新训练")
        
        self.logger.info("训练XGBoost模型...")
        
        # 分割训练测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=None
        )
        
        # 训练XGBoost模型
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # 评估模型性能
        y_test_pred = self.model.predict(X_test)
        test_r2 = r2_score(y_test, y_test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        self.logger.info(f"模型训练完成 - 测试集R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}")
        
        # 保存预测对比表
        self.prediction_comparison_file = self.save_prediction_comparison_table(X_test, y_test, y_test_pred, X_test.index)
        
        # 保存训练好的模型
        self.save_model()
        
        return test_r2, test_rmse
        
    def calculate_comprehensive_shap(self, X):
        """计算所有样本的SHAP值并生成综合重要性表"""
        self.logger.info("计算所有样本的SHAP值...")
        
        if self.model is None:
            raise ValueError("请先训练模型")
        
        # 创建SHAP解释器
        explainer = shap.TreeExplainer(self.model)
        
        # 分批计算SHAP值以避免内存问题
        batch_size = 1000
        n_samples = len(X)
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        shap_values_list = []
        
        self.logger.info(f"分 {n_batches} 批计算SHAP值，每批 {batch_size} 个样本")
        
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n_samples)
            
            X_batch = X.iloc[start_idx:end_idx]
            shap_batch = explainer.shap_values(X_batch)
            shap_values_list.append(shap_batch)
            
            if (i + 1) % 10 == 0 or (i + 1) == n_batches:
                self.logger.info(f"已完成 {i + 1}/{n_batches} 批")
        
        # 合并所有SHAP值
        shap_values = np.vstack(shap_values_list)
        
        # 创建SHAP值DataFrame
        shap_df = pd.DataFrame(shap_values, index=X.index, columns=self.feature_names)
        
        # 添加城市ID和年份信息
        shap_df['old_fid'] = self.processed_data['old_fid'].values
        shap_df['year'] = self.processed_data['year'].values
        
        self.logger.info(f"SHAP值计算完成，形状: {shap_df.shape}")
        
        return shap_df
        
    def create_city_level_shap_summary(self, shap_df):
        """创建城市级别的SHAP重要性综合表"""
        self.logger.info("创建城市级别的SHAP重要性综合表...")
        
        # 获取特征列（排除old_fid和year）
        feature_cols = [col for col in shap_df.columns if col not in ['old_fid', 'year']]
        
        # 按城市聚合SHAP值
        city_shap_summary = []
        
        for city_id in shap_df['old_fid'].unique():
            city_data = shap_df[shap_df['old_fid'] == city_id]
            
            # 计算每个特征的平均绝对SHAP值
            city_summary = {'old_fid': city_id}
            
            for feature in feature_cols:
                # 平均绝对SHAP值表示该特征在该城市的总体重要性
                mean_abs_shap = np.abs(city_data[feature]).mean()
                city_summary[f'{feature}_importance'] = mean_abs_shap
                
                # 平均SHAP值表示该特征对该城市的平均影响方向
                mean_shap = city_data[feature].mean()
                city_summary[f'{feature}_direction'] = mean_shap
            
            # 添加统计信息
            city_summary['years_count'] = len(city_data)
            city_summary['total_importance'] = sum([city_summary[f'{f}_importance'] for f in feature_cols])
            
            city_shap_summary.append(city_summary)
        
        city_summary_df = pd.DataFrame(city_shap_summary)
        
        self.logger.info(f"城市级别SHAP综合表创建完成: {len(city_summary_df)} 个城市")
        
        return city_summary_df
        
    def create_feature_ranking_table(self, city_summary_df):
        """创建特征重要性排名表"""
        self.logger.info("创建特征重要性排名表...")
        
        # 获取重要性列
        importance_cols = [col for col in city_summary_df.columns if col.endswith('_importance')]
        feature_names = [col.replace('_importance', '') for col in importance_cols]
        
        # 计算每个特征的全局重要性统计
        feature_stats = []
        
        for i, feature in enumerate(feature_names):
            importance_col = importance_cols[i]
            
            stats = {
                'feature': feature,
                'mean_importance': city_summary_df[importance_col].mean(),
                'std_importance': city_summary_df[importance_col].std(),
                'max_importance': city_summary_df[importance_col].max(),
                'min_importance': city_summary_df[importance_col].min(),
                'median_importance': city_summary_df[importance_col].median()
            }
            
            feature_stats.append(stats)
        
        feature_ranking_df = pd.DataFrame(feature_stats)
        feature_ranking_df = feature_ranking_df.sort_values('mean_importance', ascending=False)
        
        self.logger.info("特征重要性排名:")
        for _, row in feature_ranking_df.head(10).iterrows():
            self.logger.info(f"  {row['feature']}: {row['mean_importance']:.4f}")
        
        return feature_ranking_df
    
    def save_prediction_comparison_table(self, X_test, y_test, y_test_pred, test_indices):
        """保存测试集的真实值vs预测值对比表
        
        Args:
            X_test: 测试集特征数据
            y_test: 测试集真实值
            y_test_pred: 测试集预测值
            test_indices: 测试集在原始数据中的索引
        """
        self.logger.info("保存预测对比表...")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建预测对比表
        comparison_data = []
        
        for i, idx in enumerate(test_indices):
            # 获取对应的城市ID和年份
            old_fid = self.processed_data.loc[idx, 'old_fid']
            year = self.processed_data.loc[idx, 'year']
            
            comparison_data.append({
                'old_fid': old_fid,
                'year': year,
                'actual_value': y_test.iloc[i],
                'predicted_value': y_test_pred[i],
                'residual': y_test.iloc[i] - y_test_pred[i],
                'absolute_error': abs(y_test.iloc[i] - y_test_pred[i]),
                'squared_error': (y_test.iloc[i] - y_test_pred[i]) ** 2
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # 保存预测对比表
        comparison_file = self.output_dir / f"prediction_comparison_{timestamp}.csv"
        comparison_df.to_csv(comparison_file, index=False, encoding='utf-8-sig')
        
        self.logger.info(f"预测对比表已保存: {comparison_file}")
        self.logger.info(f"测试集样本数: {len(comparison_df)}")
        
        return comparison_file
        
    def save_results(self, shap_df, city_summary_df, feature_ranking_df, model_performance):
        """保存分析结果"""
        self.logger.info("保存分析结果...")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 1. 保存完整的SHAP值（所有样本）
        shap_file = self.output_dir / f"complete_shap_values_{timestamp}.csv"
        shap_df.to_csv(shap_file, index=False, encoding='utf-8-sig')
        self.logger.info(f"完整SHAP值已保存: {shap_file}")
        
        # 2. 保存城市级别SHAP综合表（用于空间展示）
        city_file = self.output_dir / f"city_shap_importance_{timestamp}.csv"
        city_summary_df.to_csv(city_file, index=False, encoding='utf-8-sig')
        self.logger.info(f"城市级SHAP重要性表已保存: {city_file}")
        
        # 3. 保存特征重要性排名
        ranking_file = self.output_dir / f"feature_importance_ranking_{timestamp}.csv"
        feature_ranking_df.to_csv(ranking_file, index=False, encoding='utf-8-sig')
        self.logger.info(f"特征重要性排名已保存: {ranking_file}")
        
        # 4. 保存模型性能报告
        performance_file = self.output_dir / f"improved_model_performance_{timestamp}.txt"
        with open(performance_file, 'w', encoding='utf-8') as f:
            f.write("改进的SHAP分析 - 模型性能报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"测试集R²: {model_performance['r2']:.4f}\n")
            f.write(f"测试集RMSE: {model_performance['rmse']:.4f}\n")
            f.write(f"\n数据统计:\n")
            f.write(f"总样本数: {len(shap_df)}\n")
            f.write(f"城市数量: {len(city_summary_df)}\n")
            f.write(f"特征数量: {len(feature_ranking_df)}\n")
            f.write(f"\n说明:\n")
            f.write("1. complete_shap_values: 包含所有样本的SHAP值\n")
            f.write("2. city_shap_importance: 按城市聚合的SHAP重要性，适合空间展示\n")
            f.write("3. feature_importance_ranking: 特征重要性全局排名\n")
        
        self.logger.info(f"模型性能报告已保存: {performance_file}")
        
        result = {
            'shap_file': shap_file,
            'city_file': city_file,
            'ranking_file': ranking_file,
            'performance_file': performance_file
        }
        
        # 如果有预测对比文件，也包含在结果中
        if hasattr(self, 'prediction_comparison_file') and self.prediction_comparison_file:
            result['prediction_comparison_file'] = self.prediction_comparison_file
        
        return result
        
    def run_analysis(self, force_retrain=False):
        """运行完整的改进SHAP分析
        
        Args:
            force_retrain (bool): 是否强制重新训练模型，默认False
        """
        self.logger.info("开始改进的SHAP分析...")
        
        try:
            # 1. 加载数据
            self.load_data()
            
            # 2. 准备面板数据
            self.prepare_panel_data()
            
            # 3. 准备特征
            X, y = self.prepare_features()
            
            # 4. 训练或加载模型
            test_r2, test_rmse = self.train_model(X, y, force_retrain=force_retrain)
            model_performance = {'r2': test_r2, 'rmse': test_rmse}
            
            # 5. 计算所有样本的SHAP值
            shap_df = self.calculate_comprehensive_shap(X)
            
            # 6. 创建城市级别SHAP综合表
            city_summary_df = self.create_city_level_shap_summary(shap_df)
            
            # 7. 创建特征重要性排名表
            feature_ranking_df = self.create_feature_ranking_table(city_summary_df)
            
            # 8. 保存结果
            saved_files = self.save_results(shap_df, city_summary_df, feature_ranking_df, model_performance)
            
            self.logger.info("改进的SHAP分析完成！")
            
            return {
                'shap_values': shap_df,
                'city_summary': city_summary_df,
                'feature_ranking': feature_ranking_df,
                'model_performance': model_performance,
                'saved_files': saved_files
            }
            
        except Exception as e:
            self.logger.error(f"分析过程中发生错误: {e}")
            raise
    
    def run_shap_only(self, X=None):
        """仅运行SHAP分析（使用已保存的模型）
        
        Args:
            X (DataFrame, optional): 特征数据，如果为None则使用已处理的数据
        """
        self.logger.info("开始仅SHAP分析（使用已保存模型）...")
        
        # 检查并加载模型
        if not self.check_model_exists():
            raise FileNotFoundError("未找到已保存的模型，请先运行完整分析")
        
        if not self.load_model():
            raise RuntimeError("加载模型失败")
        
        # 如果没有提供X，则需要准备数据
        if X is None:
            if self.processed_data is None:
                self.load_data()
                self.prepare_panel_data()
                X, _ = self.prepare_features()
            else:
                # 使用已有的处理数据
                exclude_cols = ['old_fid', 'year', 'standardized_expansion']
                feature_cols = [col for col in self.processed_data.columns if col not in exclude_cols]
                X = self.processed_data[feature_cols].copy()
                
                # 应用已保存的标准化器
                X_scaled = self.scaler.transform(X)
                X = pd.DataFrame(X_scaled, columns=feature_cols, index=X.index)
        
        # 计算SHAP值
        shap_df = self.calculate_comprehensive_shap(X)
        
        # 创建城市级别SHAP综合表
        city_summary_df = self.create_city_level_shap_summary(shap_df)
        
        # 创建特征重要性排名表
        feature_ranking_df = self.create_feature_ranking_table(city_summary_df)
        
        self.logger.info("SHAP分析完成！")
        
        return {
            'shap_values': shap_df,
            'city_summary': city_summary_df,
            'feature_ranking': feature_ranking_df
        }

def main():
    """主函数"""
    print("改进的SHAP值分析")
    print("解决空值问题，生成适合空间展示的综合SHAP重要性表")
    print("=" * 60)
    
    # 创建分析器
    analyzer = ImprovedSHAPAnalysis()
    
    # 检查是否存在已保存的模型
    if analyzer.check_model_exists():
        print("\n发现已保存的模型！")
        choice = input("选择操作: [1] 使用已保存模型进行SHAP分析 [2] 重新训练模型 [3] 完整分析(自动选择): ")
        
        if choice == '1':
            # 仅运行SHAP分析
            results = analyzer.run_shap_only()
            print("\nSHAP分析完成！")
            print(f"输出目录: {analyzer.output_dir}")
            print(f"模型目录: {analyzer.models_dir}")
            
        elif choice == '2':
            # 强制重新训练
            results = analyzer.run_analysis(force_retrain=True)
            print("\n分析完成！")
            print(f"输出目录: {analyzer.output_dir}")
            print(f"模型目录: {analyzer.models_dir}")
            
        else:
            # 默认完整分析（强制重新训练以确保模型匹配当前代码）
            print("自动选择：强制重新训练模型以确保与当前代码匹配...")
            results = analyzer.run_analysis(force_retrain=True)
            print("\n分析完成！")
            print(f"输出目录: {analyzer.output_dir}")
            print(f"模型目录: {analyzer.models_dir}")
    else:
        print("\n未发现已保存的模型，将进行完整分析...")
        results = analyzer.run_analysis(force_retrain=True)
        print("\n分析完成！")
        print(f"输出目录: {analyzer.output_dir}")
        print(f"模型目录: {analyzer.models_dir}")
    
    # 显示关键结果
    if 'model_performance' in results:
        print(f"\n模型性能:")
        print(f"  测试集R²: {results['model_performance']['r2']:.4f}")
        print(f"  测试集RMSE: {results['model_performance']['rmse']:.4f}")
    
    print(f"\n数据统计:")
    print(f"  总样本数: {len(results['shap_values'])}")
    print(f"  城市数量: {len(results['city_summary'])}")
    print(f"  特征数量: {len(results['feature_ranking'])}")
    
    print(f"\n特征重要性前5名:")
    for _, row in results['feature_ranking'].head(5).iterrows():
        print(f"  {row['feature']}: {row['mean_importance']:.4f}")
    
    if 'saved_files' in results:
        print(f"\n输出文件:")
        for key, file_path in results['saved_files'].items():
            print(f"  {key}: {file_path.name}")
    
    print(f"\n使用说明:")
    print(f"  - city_shap_importance_*.csv: 用于空间展示，通过old_fid连接矢量数据")
    print(f"  - 每个特征有两个指标: _importance(重要性强度) 和 _direction(影响方向)")
    print(f"  - total_importance: 该城市所有特征的总重要性")
    print(f"  - 模型已保存在: {analyzer.models_dir}")
    print(f"  - 下次可直接使用已保存模型进行SHAP分析")

if __name__ == "__main__":
    main()