#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SHAP分析结果可视化脚本
用于对SHAP分析结果进行制图，生成特征重要性图表

功能包括：
1. 特征重要性条形图
2. SHAP摘要图（蜂群图）
3. 瀑布图
4. 依赖图
5. 力图
6. 决策图

作者: 锐多宝
日期: 2025-01-12
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import xgboost as xgb
from pathlib import Path
import logging
from datetime import datetime
import pickle
import warnings
warnings.filterwarnings('ignore')

# 设置英文字体 - Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.style'] = 'normal'
plt.rcParams['axes.unicode_minus'] = False

class SHAPVisualizer:
    """
    SHAP可视化类
    用于生成各种SHAP分析图表
    """
    
    def __init__(self):
        # 设置路径
        self.base_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\简化版代码驱动_各个类别进行驱动\输出结果\cluster3")
        self.data_dir = self.base_dir / "数据"
        self.output_dir = self.base_dir / "输出结果"
        self.models_dir = self.base_dir / "保存的模型"
        self.plots_dir = self.output_dir / "SHAP可视化图表"
        
        # 确保目录存在
        self.plots_dir.mkdir(exist_ok=True)
        
        # 设置日志
        self.setup_logging()
        
        # 初始化变量
        self.model = None
        self.X_test = None
        self.shap_values = None
        self.explainer = None
        self.feature_names = None
        
        # 特征名称映射（英文版本）
        self.feature_name_mapping = {
            'DEM_MEAN': 'Mean Elevation',
            'SLOPE_MEAN': 'Mean Slope',
            'ASPECT_MEA': 'Mean Aspect',
            'DEM_std': 'Elevation Std',
            'longitude': 'Longitude',
            'latitude': 'Latitude',
            'ocean_distance_km': 'Distance to Ocean',
            'RIVER_DISTANCE_KM_MULTIPOINT': 'Distance to River',
            'TEMP_MEAN': 'Mean Temperature',
            'PRECIP_MEAN': 'Mean Precipitation',
            'SOLAR_RADIATION_MEAN': 'Mean Solar Radiation',
            'COUNTRY_ISO': 'Country Code',
            'FORMER_COLONIAL_POWER': 'Former Colonial Power',
            'is_capital': 'Is Capital',
            'NTL': 'Night Light Intensity',
            'landscan_sum': 'Total Population'
        }
        
        # 定义驱动要素分组
        self.factor_groups = {
            'Topographic Factors': ['DEM_MEAN', 'SLOPE_MEAN', 'ASPECT_MEA', 'DEM_std'],
            'Locational Factors': ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
            'Climatic Factors': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
            'Political & Historical Factors': ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER', 'is_capital'],
            'Socio-Economic Core': ['landscan_sum', 'NTL']
        }
        
        # 设置分组输出目录
        self.group_output_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\简化版代码驱动_各个类别进行驱动\输出结果\cluster3\制图")
        self.group_output_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_logging(self):
        """设置日志"""
        log_file = self.plots_dir / f"shap_visualization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        
    def load_model_and_data(self):
        """加载已保存的模型和数据"""
        self.logger.info("加载模型和数据...")
        
        # 尝试多种方式加载模型
        model_loaded = False
        
        # 1. 尝试加载pickle格式的模型
        model_file = self.models_dir / "xgboost_model.pkl"
        if model_file.exists():
            try:
                with open(model_file, 'rb') as f:
                    self.model = pickle.load(f)
                self.logger.info("XGBoost模型(pickle格式)加载成功")
                model_loaded = True
            except Exception as e:
                self.logger.warning(f"加载pickle模型失败: {e}")
                # 尝试使用joblib加载
                try:
                    import joblib
                    self.model = joblib.load(model_file)
                    self.logger.info("使用joblib成功加载XGBoost模型")
                    model_loaded = True
                except Exception as e2:
                    self.logger.warning(f"使用joblib加载模型也失败: {e2}")
        
        # 2. 尝试加载XGBoost原生格式
        if not model_loaded:
            # 尝试.json格式
            json_file = self.models_dir / "xgboost_model.json"
            if json_file.exists():
                try:
                    self.model = xgb.XGBRegressor()
                    self.model.load_model(str(json_file))
                    self.logger.info("XGBoost模型(JSON格式)加载成功")
                    model_loaded = True
                except Exception as e:
                    self.logger.warning(f"加载JSON模型失败: {e}")
            
            # 尝试.model格式
            if not model_loaded:
                model_file_native = self.models_dir / "xgboost_model.model"
                if model_file_native.exists():
                    try:
                        self.model = xgb.XGBRegressor()
                        self.model.load_model(str(model_file_native))
                        self.logger.info("XGBoost模型(.model格式)加载成功")
                        model_loaded = True
                    except Exception as e:
                        self.logger.warning(f"加载.model模型失败: {e}")
        
        # 3. 如果所有格式都失败，尝试重新训练模型
        if not model_loaded:
            self.logger.warning("所有模型文件加载失败，尝试重新训练模型...")
            if self._retrain_model():
                model_loaded = True
            else:
                raise FileNotFoundError("无法加载或重新训练模型")
        
        # 加载特征名称
        features_file = self.models_dir / "feature_names.pkl"
        if features_file.exists():
            try:
                with open(features_file, 'rb') as f:
                    self.feature_names = pickle.load(f)
                self.logger.info(f"特征名称加载成功: {len(self.feature_names)} 个特征")
            except Exception as e:
                self.logger.warning(f"加载特征名称失败: {e}，将使用默认特征名称")
                self.feature_names = None
        else:
            self.logger.warning("未找到特征名称文件，将使用默认特征名称")
            self.feature_names = None
    
    def _retrain_model(self):
        """重新训练模型"""
        try:
            self.logger.info("开始重新训练模型...")
            
            # 导入improved_shap_analysis模块
            import sys
            sys.path.append(str(self.base_dir))
            
            from improved_shap_analysis_标准化扩张导出 import ImprovedSHAPAnalysis
            
            # 创建分析实例并训练模型
            analysis = ImprovedSHAPAnalysis()
            analysis.load_data()
            
            # 检查数据是否加载成功
            if analysis.growth_data is None or analysis.driver_data is None:
                self.logger.error("数据加载失败")
                return False
            
            analysis.prepare_panel_data()
            
            # 检查面板数据是否创建成功
            if analysis.processed_data is None or analysis.processed_data.empty:
                self.logger.error("面板数据创建失败")
                return False
            
            # 使用analysis的prepare_features方法来准备特征和目标变量
            X, y = analysis.prepare_features()
            
            if X is None or y is None or X.empty or y.empty:
                self.logger.error("特征或目标数据准备失败")
                return False
            
            self.logger.info(f"训练数据准备完成: {len(X)} 个样本, {len(X.columns)} 个特征")
            
            # 训练模型
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # 创建并训练XGBoost模型
            self.model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            
            self.model.fit(X_train, y_train)
            
            # 保存模型和特征名称
            self.models_dir.mkdir(exist_ok=True)
            
            # 保存为JSON格式（推荐）
            json_file = self.models_dir / "xgboost_model.json"
            self.model.save_model(str(json_file))
            
            # 保存特征名称
            self.feature_names = analysis.feature_names
            features_file = self.models_dir / "feature_names.pkl"
            with open(features_file, 'wb') as f:
                pickle.dump(self.feature_names, f)
            
            self.logger.info("模型重新训练并保存成功")
            return True
            
        except Exception as e:
            self.logger.error(f"重新训练模型失败: {e}")
            return False
        
    def load_shap_data(self, shap_file=None):
        """加载SHAP分析结果数据"""
        self.logger.info("加载SHAP数据...")
        
        if shap_file is None:
            # 自动查找最新的SHAP文件
            shap_files = list(self.output_dir.glob("complete_shap_values_*.csv"))
            if not shap_files:
                self.logger.warning("未找到SHAP值文件，将使用模型重新计算SHAP值")
                return None
            shap_file = max(shap_files, key=lambda x: x.stat().st_mtime)
        
        try:
            # 加载SHAP数据
            shap_df = pd.read_csv(shap_file)
            self.logger.info(f"SHAP数据加载成功: {shap_df.shape}")
            
            # 提取特征列（排除old_fid和year）
            feature_cols = [col for col in shap_df.columns if col not in ['old_fid', 'year']]
            
            # 分离特征值和SHAP值
            self.X_test = shap_df[feature_cols].copy()
            
            # 如果有对应的SHAP值列，提取它们
            shap_cols = [col for col in shap_df.columns if col.startswith('shap_')]
            if shap_cols:
                # 重新排序SHAP列以匹配特征顺序
                ordered_shap_cols = []
                for feat in feature_cols:
                    shap_col = f'shap_{feat}'
                    if shap_col in shap_cols:
                        ordered_shap_cols.append(shap_col)
                
                if ordered_shap_cols:
                    self.shap_values = shap_df[ordered_shap_cols].values
                    self.logger.info(f"SHAP值加载成功: {self.shap_values.shape}")
                else:
                    self.logger.warning("未找到匹配的SHAP值列")
                    self.shap_values = None
            else:
                self.logger.warning("SHAP文件中未找到SHAP值列")
                self.shap_values = None
            
            return shap_df
        except Exception as e:
            self.logger.error(f"加载SHAP数据失败: {e}")
            return None
    
    def load_original_data(self):
        """从improved_shap_analysis.py加载原始数据"""
        self.logger.info("加载原始数据...")
        
        # 导入improved_shap_analysis模块
        import sys
        sys.path.append(str(self.base_dir))
        
        try:
            from improved_shap_analysis_标准化扩张导出 import ImprovedSHAPAnalysis
            
            # 创建分析实例
            analysis = ImprovedSHAPAnalysis()
            
            # 加载数据
            analysis.load_data()
            
            # 检查数据是否加载成功
            if analysis.growth_data is None or analysis.driver_data is None:
                self.logger.error("数据加载失败")
                return False
            
            # 准备面板数据
            analysis.prepare_panel_data()
            
            # 检查面板数据是否创建成功
            if analysis.processed_data is None or analysis.processed_data.empty:
                self.logger.error("面板数据创建失败")
                return False
            
            # 使用analysis的prepare_features方法来准备特征和目标变量
            X, y = analysis.prepare_features()
            
            if X is None or y is None or X.empty or y.empty:
                self.logger.error("特征或目标数据准备失败")
                return False
            
            self.X_test = X.copy()
            self.y_test = y.copy()
            self.feature_names = analysis.feature_names
            
            self.logger.info(f"原始数据加载成功: X_test shape: {self.X_test.shape}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"加载原始数据失败: {e}")
            return False
        
    def calculate_shap_values(self, sample_size=1000):
        """计算SHAP值（如果没有预计算的值）"""
        if self.model is None:
            raise ValueError("请先加载模型")
        
        if self.X_test is None or len(self.X_test) == 0:
            raise ValueError("请先加载测试数据")
        
        self.logger.info("计算SHAP值...")
        
        # 如果数据量太大，进行采样
        if len(self.X_test) > sample_size:
            self.logger.info(f"数据量较大({len(self.X_test)})，采样{sample_size}个样本进行可视化")
            sample_idx = np.random.choice(len(self.X_test), sample_size, replace=False)
            X_sample = self.X_test.iloc[sample_idx]
        else:
            X_sample = self.X_test
        
        # 创建SHAP解释器
        self.explainer = shap.TreeExplainer(self.model)
        
        # 计算SHAP值
        self.shap_values = self.explainer.shap_values(X_sample)
        self.X_test = X_sample  # 更新为采样后的数据
        
        self.logger.info(f"SHAP值计算完成: {self.shap_values.shape}")
        
    def get_feature_display_names(self, features):
        """获取特征的显示名称"""
        display_names = []
        for feat in features:
            # 处理带年份的特征
            base_feat = feat
            year_suffix = ""
            
            # 检查是否有年份后缀
            if '_' in feat and feat.split('_')[-1].isdigit():
                parts = feat.split('_')
                year_suffix = f"_{parts[-1]}"
                base_feat = '_'.join(parts[:-1])
            
            # 获取中文名称
            if base_feat in self.feature_name_mapping:
                display_name = self.feature_name_mapping[base_feat] + year_suffix
            else:
                display_name = feat
            
            display_names.append(display_name)
        
        return display_names
        
    def plot_feature_importance_bar(self, top_n=20, figsize=(12, 8)):
        """绘制特征重要性条形图"""
        self.logger.info("绘制特征重要性条形图...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # 计算特征重要性（平均绝对SHAP值）
        feature_importance = np.abs(self.shap_values).mean(axis=0)
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        # 创建DataFrame并排序
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': feature_importance
        }).sort_values('importance', ascending=True)
        
        # 取前N个特征
        top_features = importance_df.tail(top_n)
        
        # 获取显示名称
        display_names = self.get_feature_display_names(top_features['feature'])
        
        # 绘图
        plt.figure(figsize=figsize)
        bars = plt.barh(range(len(top_features)), top_features['importance'], 
                       color='steelblue', alpha=0.7)
        
        # 设置标签
        plt.yticks(range(len(top_features)), display_names)
        plt.xlabel('Mean Absolute SHAP Value', fontsize=24)
        plt.title(f'Feature Importance Ranking (Top {top_n})', fontsize=24, fontweight='bold')
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center', fontsize=24)
        
        plt.tight_layout()
        
        # 保存图片
        save_path = self.plots_dir / f"feature_importance_bar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"特征重要性条形图已保存: {save_path}")
        
        plt.show()
        
        return importance_df
        
    def plot_shap_summary(self, max_display=20, figsize=(12, 8)):
        """绘制SHAP摘要图（蜂群图）"""
        self.logger.info("绘制SHAP摘要图...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        # 获取显示名称
        display_names = self.get_feature_display_names(features)
        
        # 创建临时的X_test副本，用于显示
        X_display = self.X_test.copy()
        X_display.columns = display_names
        
        plt.figure(figsize=figsize)
        shap.summary_plot(self.shap_values, X_display, 
                         max_display=max_display, show=False)
        
        plt.title('SHAP Summary Plot (Feature Impact Distribution)', fontsize=24, fontweight='bold', pad=20)
        plt.tight_layout()
        
        # 保存图片
        save_path = self.plots_dir / f"shap_summary_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"SHAP摘要图已保存: {save_path}")
        
        plt.show()
        
    def plot_shap_waterfall(self, sample_idx=0, max_display=20, figsize=(12, 8)):
        """绘制SHAP瀑布图"""
        self.logger.info(f"绘制SHAP瀑布图 (样本 {sample_idx})...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        if self.explainer is None:
            self.explainer = shap.TreeExplainer(self.model)
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        # 获取显示名称
        display_names = self.get_feature_display_names(features)
        
        # 创建Explanation对象
        explanation = shap.Explanation(
            values=self.shap_values[sample_idx],
            base_values=self.explainer.expected_value,
            data=self.X_test.iloc[sample_idx].values,
            feature_names=display_names
        )
        
        plt.figure(figsize=figsize)
        shap.waterfall_plot(explanation, max_display=max_display, show=False)
        
        plt.title(f'SHAP Waterfall Plot (Sample {sample_idx})', fontsize=24, fontweight='bold')
        plt.tight_layout()
        
        # 保存图片
        save_path = self.plots_dir / f"shap_waterfall_sample_{sample_idx}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"SHAP瀑布图已保存: {save_path}")
        
        plt.show()
        
    def plot_shap_dependence(self, feature_idx=0, interaction_idx='auto', figsize=(10, 6)):
        """绘制SHAP依赖图"""
        if isinstance(feature_idx, str):
            # 如果传入的是特征名称，转换为索引
            if self.feature_names is not None:
                features = self.feature_names
            else:
                features = self.X_test.columns.tolist()
            
            if feature_idx in features:
                feature_idx = features.index(feature_idx)
            else:
                self.logger.error(f"特征 '{feature_idx}' 不存在")
                return
        
        feature_name = self.feature_names[feature_idx] if self.feature_names else self.X_test.columns[feature_idx]
        self.logger.info(f"绘制SHAP依赖图 (特征: {feature_name})...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # 获取显示名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        display_names = self.get_feature_display_names(features)
        
        # 创建临时的X_test副本，用于显示
        X_display = self.X_test.copy()
        X_display.columns = display_names
        
        plt.figure(figsize=figsize)
        shap.dependence_plot(feature_idx, self.shap_values, X_display, 
                           interaction_index=interaction_idx, show=False)
        
        display_feature_name = display_names[feature_idx]
        plt.title(f'SHAP Dependence Plot: {display_feature_name}', fontsize=24, fontweight='bold')
        
        # 修复colorbar标签
        try:
            cbar = plt.gca().collections[0].colorbar
            if cbar is not None:
                cbar.set_label('SHAP Value', fontsize=24)
        except (IndexError, AttributeError):
            pass
        plt.tight_layout()
        
        # 保存图片
        safe_feature_name = feature_name.replace('/', '_').replace('\\', '_')
        save_path = self.plots_dir / f"shap_dependence_{safe_feature_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"SHAP依赖图已保存: {save_path}")
        
        plt.show()
        
    def plot_multiple_dependence(self, top_n=6, figsize=(15, 10)):
        """绘制多个重要特征的依赖图"""
        self.logger.info(f"绘制前{top_n}个重要特征的依赖图...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # 计算特征重要性
        feature_importance = np.abs(self.shap_values).mean(axis=0)
        
        # 获取前N个重要特征的索引
        top_indices = np.argsort(feature_importance)[-top_n:]
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        display_names = self.get_feature_display_names(features)
        
        # 创建临时的X_test副本，用于显示
        X_display = self.X_test.copy()
        X_display.columns = display_names
        
        # 计算子图布局
        cols = 3
        rows = (top_n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, feature_idx in enumerate(top_indices):
            row = i // cols
            col = i % cols
            
            plt.sca(axes[row, col])
            shap.dependence_plot(feature_idx, self.shap_values, X_display, 
                               interaction_index='auto', show=False, ax=axes[row, col])
            
            display_feature_name = display_names[feature_idx]
            axes[row, col].set_title(f'{display_feature_name}', fontsize=24, fontweight='bold')
            
            # 修复colorbar标签
            try:
                cbar = axes[row, col].collections[0].colorbar
                if cbar is not None:
                    cbar.set_label('SHAP Value', fontsize=24)
            except (IndexError, AttributeError):
                pass
        
        # 隐藏多余的子图
        for i in range(top_n, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].set_visible(False)
        
        plt.suptitle(f'SHAP Dependence Plots for Top {top_n} Important Features', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # 保存图片
        save_path = self.plots_dir / f"shap_multiple_dependence_top{top_n}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"多特征依赖图已保存: {save_path}")
        
        plt.show()
        
    def plot_shap_force(self, sample_idx=0, figsize=(20, 3)):
        """绘制SHAP力图"""
        self.logger.info(f"绘制SHAP力图 (样本 {sample_idx})...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        if self.explainer is None:
            self.explainer = shap.TreeExplainer(self.model)
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        display_names = self.get_feature_display_names(features)
        
        # 创建临时的X_test副本，用于显示
        X_display = self.X_test.copy()
        X_display.columns = display_names
        
        # 绘制力图
        shap.force_plot(self.explainer.expected_value, 
                       self.shap_values[sample_idx], 
                       X_display.iloc[sample_idx],
                       matplotlib=True, show=False, figsize=figsize)
        
        plt.title(f'SHAP Force Plot (Sample {sample_idx})', fontsize=24, fontweight='bold', pad=20)
        plt.tight_layout()
        
        # 保存图片
        save_path = self.plots_dir / f"shap_force_sample_{sample_idx}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"SHAP力图已保存: {save_path}")
        
        plt.show()
        
    def plot_all_dependence_plots(self, figsize=(10, 6)):
        """绘制所有特征的SHAP依赖图"""
        self.logger.info("开始绘制所有特征的SHAP依赖图...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        # 获取显示名称
        display_names = self.get_feature_display_names(features)
        
        # 为每个特征生成单独的依赖图
        for i, (feature, display_name) in enumerate(zip(features, display_names)):
            try:
                self.logger.info(f"正在绘制特征 {i+1}/{len(features)}: {display_name}")
                
                # 创建临时的X_test副本，用于显示
                X_display = self.X_test.copy()
                X_display.columns = display_names
                
                plt.figure(figsize=figsize)
                shap.dependence_plot(i, self.shap_values, X_display, show=False)
                
                plt.title(f'SHAP Dependence Plot: {display_name}', fontsize=16, fontweight='bold')
                plt.xlabel(f'{display_name}', fontsize=14)
                plt.ylabel(f'SHAP value for {display_name}', fontsize=14)
                plt.tight_layout()
                
                # 保存图片
                safe_name = display_name.replace('/', '_').replace('\\', '_').replace(':', '_')
                save_path = self.plots_dir / f"shap_dependence_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"依赖图已保存: {save_path}")
                
                plt.show()
                
            except Exception as e:
                self.logger.error(f"绘制特征 '{display_name}' 的依赖图时发生错误: {e}")
                continue
        
        self.logger.info(f"所有特征的SHAP依赖图绘制完成，共处理 {len(features)} 个特征")
        
    def generate_all_plots(self, sample_indices=[0, 1, 2], top_features=None):
        """生成所有类型的SHAP图表"""
        self.logger.info("开始生成所有SHAP可视化图表...")
        
        try:
            # 1. 特征重要性条形图
            importance_df = self.plot_feature_importance_bar(top_n=20)
            
            # 2. SHAP摘要图
            self.plot_shap_summary(max_display=20)
            
            # 3. 多个样本的瀑布图
            for idx in sample_indices:
                if idx < len(self.X_test):
                    self.plot_shap_waterfall(sample_idx=idx)
            
            # 4. 多特征依赖图
            self.plot_multiple_dependence(top_n=6)
            
            # 5. 所有特征的依赖图
            self.plot_all_dependence_plots()
            
            # 6. 力图（选择几个代表性样本）
            for idx in sample_indices[:2]:  # 只绘制前2个样本的力图
                if idx < len(self.X_test):
                    self.plot_shap_force(sample_idx=idx)
            
            # 7. 计算并保存分组统计结果
            self.calculate_and_save_group_statistics()
            
            self.logger.info("所有SHAP可视化图表生成完成！")
            self.logger.info(f"图表保存目录: {self.plots_dir}")
            self.logger.info(f"分组统计结果保存目录: {self.group_output_dir}")
            
        except Exception as e:
            self.logger.error(f"生成图表时发生错误: {e}")
            raise
    
    def calculate_and_save_group_statistics(self):
        """计算并保存驱动要素分组统计结果"""
        self.logger.info("计算驱动要素分组统计结果...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        # 计算特征重要性（平均绝对SHAP值）
        feature_importance = np.abs(self.shap_values).mean(axis=0)
        
        # 创建特征重要性DataFrame
        importance_df = pd.DataFrame({
            'feature': features,
            'importance': feature_importance
        })
        
        # 计算各分组的统计结果
        group_stats = {}
        group_details = {}
        
        for group_name, group_features in self.factor_groups.items():
            # 找到该分组中存在的特征
            existing_features = [f for f in group_features if f in features]
            
            if existing_features:
                # 获取该分组特征的重要性
                group_importance = importance_df[importance_df['feature'].isin(existing_features)]['importance']
                
                # 计算分组统计
                group_stats[group_name] = {
                    'total_importance': group_importance.sum(),
                    'mean_importance': group_importance.mean(),
                    'max_importance': group_importance.max(),
                    'min_importance': group_importance.min(),
                    'feature_count': len(existing_features),
                    'std_importance': group_importance.std()
                }
                
                # 保存详细信息
                group_details[group_name] = importance_df[importance_df['feature'].isin(existing_features)].sort_values('importance', ascending=False)
            else:
                self.logger.warning(f"分组 '{group_name}' 中没有找到匹配的特征")
        
        # 保存分组统计结果
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 1. 保存分组汇总统计
        summary_file = self.group_output_dir / f"group_summary_statistics_{timestamp}.csv"
        summary_df = pd.DataFrame(group_stats).T
        summary_df.index.name = 'Factor_Group'
        summary_df.to_csv(summary_file, encoding='utf-8-sig')
        self.logger.info(f"分组汇总统计已保存: {summary_file}")
        
        # 2. 保存各分组详细结果
        for group_name, details_df in group_details.items():
            details_file = self.group_output_dir / f"group_details_{group_name.replace(' & ', '_').replace(' ', '_')}_{timestamp}.csv"
            details_df.to_csv(details_file, index=False, encoding='utf-8-sig')
            self.logger.info(f"分组 '{group_name}' 详细结果已保存: {details_file}")
        
        # 3. 创建分组重要性排名
        group_ranking = pd.DataFrame({
            'Factor_Group': list(group_stats.keys()),
            'Total_Importance': [stats['total_importance'] for stats in group_stats.values()],
            'Mean_Importance': [stats['mean_importance'] for stats in group_stats.values()],
            'Feature_Count': [stats['feature_count'] for stats in group_stats.values()]
        }).sort_values('Total_Importance', ascending=False)
        
        ranking_file = self.group_output_dir / f"group_importance_ranking_{timestamp}.csv"
        group_ranking.to_csv(ranking_file, index=False, encoding='utf-8-sig')
        self.logger.info(f"分组重要性排名已保存: {ranking_file}")
        
        # 4. 创建分组统计报告
        report_file = self.group_output_dir / f"group_statistics_report_{timestamp}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("驱动要素分组统计报告\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总样本数: {len(self.X_test)}\n")
            f.write(f"总特征数: {len(features)}\n\n")
            
            f.write("分组重要性排名:\n")
            f.write("-" * 30 + "\n")
            for i, (_, row) in enumerate(group_ranking.iterrows(), 1):
                f.write(f"{i}. {row['Factor_Group']}:\n")
                f.write(f"   总重要性: {row['Total_Importance']:.4f}\n")
                f.write(f"   平均重要性: {row['Mean_Importance']:.4f}\n")
                f.write(f"   特征数量: {row['Feature_Count']}\n\n")
            
            f.write("各分组详细统计:\n")
            f.write("-" * 30 + "\n")
            for group_name, stats in group_stats.items():
                f.write(f"{group_name}:\n")
                f.write(f"  总重要性: {stats['total_importance']:.4f}\n")
                f.write(f"  平均重要性: {stats['mean_importance']:.4f}\n")
                f.write(f"  最大重要性: {stats['max_importance']:.4f}\n")
                f.write(f"  最小重要性: {stats['min_importance']:.4f}\n")
                f.write(f"  标准差: {stats['std_importance']:.4f}\n")
                f.write(f"  特征数量: {stats['feature_count']}\n\n")
        
        self.logger.info(f"分组统计报告已保存: {report_file}")
        
        # 5. 绘制分组重要性图表
        self.plot_group_importance(group_ranking)
        
        return group_stats, group_details, group_ranking
    
    def plot_group_importance(self, group_ranking, figsize=(12, 8)):
        """绘制分组重要性图表"""
        self.logger.info("绘制分组重要性图表...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 1. 总重要性条形图
        bars1 = ax1.barh(range(len(group_ranking)), group_ranking['Total_Importance'], 
                        color='steelblue', alpha=0.7)
        ax1.set_yticks(range(len(group_ranking)))
        ax1.set_yticklabels(group_ranking['Factor_Group'])
        ax1.set_xlabel('Total Importance', fontsize=24)
        ax1.set_title('Total Importance by Factor Group', fontsize=24, fontweight='bold')
        
        # 添加数值标签
        for i, bar in enumerate(bars1):
            width = bar.get_width()
            ax1.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center', fontsize=24)
        
        # 2. 平均重要性条形图
        bars2 = ax2.barh(range(len(group_ranking)), group_ranking['Mean_Importance'], 
                        color='orange', alpha=0.7)
        ax2.set_yticks(range(len(group_ranking)))
        ax2.set_yticklabels(group_ranking['Factor_Group'])
        ax2.set_xlabel('Mean Importance', fontsize=24)
        ax2.set_title('Mean Importance by Factor Group', fontsize=24, fontweight='bold')
        
        # 添加数值标签
        for i, bar in enumerate(bars2):
            width = bar.get_width()
            ax2.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center', fontsize=24)
        
        plt.tight_layout()
        
        # 保存图片
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = self.group_output_dir / f"group_importance_chart_{timestamp}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"分组重要性图表已保存: {save_path}")
        
        plt.show()
            
    def create_summary_report(self):
        """创建可视化总结报告"""
        self.logger.info("创建可视化总结报告...")
        
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # 计算统计信息
        feature_importance = np.abs(self.shap_values).mean(axis=0)
        
        # 获取特征名称
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = self.X_test.columns.tolist()
        
        # 创建报告
        report_file = self.plots_dir / f"shap_visualization_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("SHAP Visualization Analysis Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Sample Count: {len(self.X_test)}\n")
            f.write(f"Feature Count: {len(features)}\n\n")
            
            f.write("Feature Importance Ranking (Top 10):\n")
            f.write("-" * 30 + "\n")
            
            # 排序特征重要性
            importance_df = pd.DataFrame({
                'feature': features,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            
            for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
                display_name = self.get_feature_display_names([row['feature']])[0]
                f.write(f"{i:2d}. {display_name}: {row['importance']:.4f}\n")
            
            f.write("\nGenerated Chart Files:\n")
            f.write("-" * 30 + "\n")
            
            # 列出生成的图片文件
            plot_files = list(self.plots_dir.glob("*.png"))
            plot_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            for plot_file in plot_files:
                if plot_file.stat().st_mtime > (datetime.now().timestamp() - 3600):  # 最近1小时内的文件
                    f.write(f"- {plot_file.name}\n")
            
            f.write("\nUsage Instructions:\n")
            f.write("-" * 30 + "\n")
            f.write("1. Feature Importance Bar Chart: Shows average impact of each feature on model predictions\n")
            f.write("2. SHAP Summary Plot: Shows distribution of feature values vs SHAP values\n")
            f.write("3. Waterfall Plot: Shows prediction process for individual samples\n")
            f.write("4. Dependence Plot: Shows relationship between features and SHAP values with interaction effects\n")
            f.write("5. Force Plot: Shows contribution of each feature to individual predictions\n")
        
        self.logger.info(f"可视化总结报告已保存: {report_file}")
        
        return report_file

def main():
    """主函数"""
    print("SHAP分析结果可视化")
    print("生成特征重要性图表")
    print("=" * 50)
    
    # 创建可视化器
    visualizer = SHAPVisualizer()
    
    try:
        # 加载模型和数据
        visualizer.load_model_and_data()
        
        # 加载SHAP数据
        shap_df = visualizer.load_shap_data()
        
        # 如果没有预计算的SHAP数据，则加载原始数据并计算
        if shap_df is None or visualizer.shap_values is None:
            print("\n未找到预计算的SHAP数据，正在加载原始数据...")
            if visualizer.load_original_data():
                print("原始数据加载成功，正在计算SHAP值...")
                visualizer.calculate_shap_values(sample_size=1000)
            else:
                raise Exception("无法加载原始数据")
        
        print(f"\n数据加载成功:")
        print(f"  样本数量: {len(visualizer.X_test)}")
        print(f"  特征数量: {len(visualizer.X_test.columns)}")
        if visualizer.shap_values is not None:
            print(f"  SHAP值形状: {visualizer.shap_values.shape}")
        
        # 选择操作
        print("\n选择操作:")
        print("[1] 生成所有图表")
        print("[2] 生成特征重要性条形图")
        print("[3] 生成SHAP摘要图")
        print("[4] 生成瀑布图")
        print("[5] 生成依赖图")
        print("[6] 生成力图")
        print("[7] 计算分组统计结果")
        print("[8] 生成所有特征依赖图")
        
        choice = input("\n请选择 (默认为1): ").strip() or '1'
        
        if choice == '1':
            # 生成所有图表
            visualizer.generate_all_plots()
            
        elif choice == '2':
            # 特征重要性条形图
            top_n = input("显示前几个特征 (默认20): ").strip() or '20'
            visualizer.plot_feature_importance_bar(top_n=int(top_n))
            
        elif choice == '3':
            # SHAP摘要图
            max_display = input("显示前几个特征 (默认20): ").strip() or '20'
            visualizer.plot_shap_summary(max_display=int(max_display))
            
        elif choice == '4':
            # 瀑布图
            sample_idx = input("样本索引 (默认0): ").strip() or '0'
            visualizer.plot_shap_waterfall(sample_idx=int(sample_idx))
            
        elif choice == '5':
            # 依赖图
            feature_input = input("特征索引或名称 (默认0): ").strip() or '0'
            try:
                feature_idx = int(feature_input)
            except ValueError:
                feature_idx = feature_input
            visualizer.plot_shap_dependence(feature_idx=feature_idx)
            
        elif choice == '6':
            # 力图
            sample_idx = input("样本索引 (默认0): ").strip() or '0'
            visualizer.plot_shap_force(sample_idx=int(sample_idx))
            
        elif choice == '7':
            # 计算分组统计结果
            visualizer.calculate_and_save_group_statistics()
            
        elif choice == '8':
            # 生成所有特征依赖图
            visualizer.plot_all_dependence_plots()
        
        # 创建总结报告
        report_file = visualizer.create_summary_report()
        
        print(f"\n可视化完成！")
        print(f"图表保存目录: {visualizer.plots_dir}")
        print(f"总结报告: {report_file.name}")
        
    except Exception as e:
        print(f"\n错误: {e}")
        logging.error(f"可视化过程中发生错误: {e}")
        raise

if __name__ == "__main__":
    main()