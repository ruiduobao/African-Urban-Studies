"""
超级大陆亚型驱动力分析脚本 - XGBoost + SHAP 方法
====================================================

目的：使用机器学习方法(XGBoost)和SHAP解释性分析，量化各驱动因子
对超级大陆内部5个亚型分类的真正驱动力和影响程度。

与统计显著性分析不同，本脚本关注：
1. 预测能力：哪些因子能够准确预测城市亚型
2. 影响程度：每个因子对分类决策的贡献度
3. 影响方向：因子值变化如何影响亚型归属
4. 因子交互：不同因子间的相互作用

作者：锐多宝 (ruiduobao) - GIS & RS 科学家  
日期：2025年7月8日
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import logging
from datetime import datetime
from multiprocessing import Pool, cpu_count

# 机器学习和模型解释库
try:
    import xgboost as xgb
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.ensemble import RandomForestClassifier
    import shap
    from sklearn.inspection import permutation_importance
except ImportError as e:
    print(f"❌ 缺少必要的机器学习包: {e}")
    print("请安装: pip install xgboost scikit-learn shap")
    exit()

try:
    import geopandas as gpd
    from matplotlib.patheffects import withStroke
except ImportError as e:
    print(f"警告: 部分包未安装 {e}. 空间分析功能可能不可用。")
    gpd = None

warnings.filterwarnings('ignore')

def setup_logging(output_dir):
    """设置日志系统"""
    log_file = os.path.join(output_dir, f"xgboost_shap_analysis_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def set_plot_style():
    """设置图表样式"""
    plt.style.use('seaborn-v0_8')
    sns.set_style("whitegrid")
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 12
    plt.rcParams['figure.dpi'] = 300

set_plot_style()

class SupercontinentSubtypeDriverForceAnalysis:
    """超级大陆亚型驱动力分析类 - 基于XGBoost和SHAP"""
    
    def __init__(self, features_path, clustering_path, output_dir):
        """
        初始化驱动力分析系统
        
        Parameters:
        -----------
        features_path : str
            驱动因子特征数据文件路径
        clustering_path : str  
            聚类结果文件路径（包含亚型信息）
        output_dir : str
            结果输出目录
        """
        self.features_path = features_path
        self.clustering_path = clustering_path
        self.output_dir = output_dir
        self.supercontinent_data = None
        self.X = None  # 特征矩阵
        self.y = None  # 目标变量（亚型）
        self.feature_names = None
        self.models = {}  # 存储不同模型
        self.shap_values = {}  # 存储SHAP值
        self.subtype_mapping = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E'}
        self.country_encoder = None  # 国别编码器
        self.colonial_encoder = None  # 宗主国编码器
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置日志
        self.logger = setup_logging(output_dir)
        
        self.logger.info("🚀 初始化超级大陆亚型驱动力分析系统 (XGBoost + SHAP)...")
        self.logger.info(f"📊 特征数据路径: {features_path}")
        self.logger.info(f"🎯 聚类结果路径: {clustering_path}")
        self.logger.info(f"💾 输出目录: {output_dir}")
    
    def load_and_prepare_data(self):
        """加载并准备机器学习数据"""
        self.logger.info("\n📂 正在加载和准备数据...")
        
        # 加载特征数据
        features_df = pd.read_csv(self.features_path)
        self.logger.info(f"✅ 特征数据加载: {features_df.shape[0]} 条记录, {features_df.shape[1]} 个字段")
        
        # 加载聚类结果
        clustering_df = pd.read_csv(self.clustering_path)
        self.logger.info(f"✅ 聚类结果加载: {clustering_df.shape[0]} 条记录")
        
        # 检查必要列
        if 'sub_kmeans_cluster' not in clustering_df.columns:
            self.logger.error("❌ 未找到 'sub_kmeans_cluster' 列")
            raise ValueError("需要先运行亚型聚类分析")
        
        # 合并数据
        merged_df = pd.merge(features_df, clustering_df, on='old_fid', how='inner')
        
        # 筛选超级大陆城市
        self.supercontinent_data = merged_df[merged_df['dbscan_cluster'] == 1].copy()
        self.logger.info(f"✅ 超级大陆城市: {len(self.supercontinent_data)} 个")
        
        # 添加亚型标签
        self.supercontinent_data['subtype_label'] = self.supercontinent_data['sub_kmeans_cluster'].map(self.subtype_mapping)
        
        # 显示亚型分布
        self._display_subtype_distribution()
        
    def _display_subtype_distribution(self):
        """显示亚型分布"""
        self.logger.info("\n📈 超级大陆亚型分布:")
        subtype_counts = self.supercontinent_data['subtype_label'].value_counts().sort_index()
        total = len(self.supercontinent_data)
        
        for subtype, count in subtype_counts.items():
            percentage = (count / total) * 100
            self.logger.info(f"   亚型 {subtype}: {count:,} 个城市 ({percentage:.1f}%)")
    
    def prepare_features(self):
        """准备机器学习特征"""
        self.logger.info("\n🔬 准备机器学习特征...")
        
        # 定义驱动因子特征（排除聚类特征！）
        driver_features = {
            '地形因子': ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std'],
            '区位因子': ['ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT', 'longitude', 'latitude'],
            '气候因子': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
            '人口因子': [
                'landscan_mean_pixel_2000', 'landscan_mean_pixel_2010', 'landscan_mean_pixel_2020',
                'landscan_sum_2000', 'landscan_sum_2010', 'landscan_sum_2020'
            ],
            '夜光因子': ['NTL_2000', 'NTL_2010', 'NTL_2020'],
            '制度环境因子': ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER']  # 新增：国别和宗主国作为制度环境代理变量
            # 注意：移除了形态节律因子（这些是聚类特征，不应用于驱动力分析）
            # 移除的变量：'total_dev', 'gini_coefficient', 'division_index', 'peak_year'
        }
        
        # 合并所有特征
        all_features = []
        self.feature_categories = {}
        
        for category, features in driver_features.items():
            for feature in features:
                if feature in self.supercontinent_data.columns:
                    all_features.append(feature)
                    self.feature_categories[feature] = category
                else:
                    self.logger.warning(f"   ⚠️ 特征 '{feature}' 未找到")
        
        self.feature_names = all_features
        self.logger.info(f"✅ 共选择 {len(all_features)} 个外在驱动因子特征（已排除聚类特征）")
        self.logger.info("📝 已排除的聚类特征：total_dev, gini_coefficient, division_index, peak_year")
        self.logger.info("🆕 新增制度环境因子：COUNTRY_ISO（国别代码）+ FORMER_COLONIAL_POWER（宗主国）")
        
        # 准备特征矩阵和目标变量
        self.X = self.supercontinent_data[all_features].copy()
        self.y = self.supercontinent_data['sub_kmeans_cluster'].copy()  # 使用数值标签
        
        # 处理分类变量：国别编码
        if 'COUNTRY_ISO' in self.X.columns:
            self.logger.info(f"🌍 处理国别特征：发现 {self.X['COUNTRY_ISO'].nunique()} 个国家")
            
            # 显示国家分布
            country_counts = self.X['COUNTRY_ISO'].value_counts()
            self.logger.info(f"   Top 5 国家：{dict(country_counts.head().items())}")
            
            # 使用LabelEncoder进行编码
            self.country_encoder = LabelEncoder()
            self.X['COUNTRY_ISO_encoded'] = self.country_encoder.fit_transform(self.X['COUNTRY_ISO'])
            
            # 更新特征名称和类别
            self.X = self.X.drop('COUNTRY_ISO', axis=1)  # 删除原始国别列
            self.feature_names = [f if f != 'COUNTRY_ISO' else 'COUNTRY_ISO_encoded' for f in self.feature_names]
            self.feature_categories['COUNTRY_ISO_encoded'] = '制度环境因子'
            
            self.logger.info("✅ 国别编码完成：COUNTRY_ISO → COUNTRY_ISO_encoded")
        
        # 处理分类变量：宗主国编码
        if 'FORMER_COLONIAL_POWER' in self.X.columns:
            self.logger.info(f"🏛️ 处理宗主国特征：发现 {self.X['FORMER_COLONIAL_POWER'].nunique()} 个宗主国")
            
            # 显示宗主国分布
            colonial_counts = self.X['FORMER_COLONIAL_POWER'].value_counts()
            self.logger.info(f"   Top 5 宗主国：{dict(colonial_counts.head().items())}")
            
            # 使用LabelEncoder进行编码
            self.colonial_encoder = LabelEncoder()
            self.X['FORMER_COLONIAL_POWER_encoded'] = self.colonial_encoder.fit_transform(self.X['FORMER_COLONIAL_POWER'])
            
            # 更新特征名称和类别
            self.X = self.X.drop('FORMER_COLONIAL_POWER', axis=1)  # 删除原始宗主国列
            self.feature_names = [f if f != 'FORMER_COLONIAL_POWER' else 'FORMER_COLONIAL_POWER_encoded' for f in self.feature_names]
            self.feature_categories['FORMER_COLONIAL_POWER_encoded'] = '制度环境因子'
            
            self.logger.info("✅ 宗主国编码完成：FORMER_COLONIAL_POWER → FORMER_COLONIAL_POWER_encoded")
        
        # 处理缺失值
        self.X = self.X.fillna(self.X.median())
        
        # 检查数据质量
        self.logger.info(f"📊 特征矩阵形状: {self.X.shape}")
        self.logger.info(f"🎯 目标变量分布: {self.y.value_counts().sort_index().to_dict()}")
        
        return self.X, self.y
    
    def train_xgboost_model(self):
        """训练XGBoost分类模型"""
        self.logger.info("\n🤖 训练XGBoost分类模型...")
        
        # 分割训练和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        self.logger.info(f"📊 训练集: {X_train.shape[0]} 样本")
        self.logger.info(f"📊 测试集: {X_test.shape[0]} 样本")
        
        # 配置XGBoost参数
        xgb_params = {
            'objective': 'multi:softprob',
            'num_class': len(self.y.unique()),
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1
        }
        
        # 训练模型
        self.xgb_model = xgb.XGBClassifier(**xgb_params)
        self.xgb_model.fit(X_train, y_train)
        
        # 模型评估
        y_pred = self.xgb_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.logger.info(f"✅ XGBoost模型训练完成")
        self.logger.info(f"🎯 测试集准确率: {accuracy:.4f}")
        
        # 交叉验证评估
        cv_scores = cross_val_score(self.xgb_model, self.X, self.y, cv=5, scoring='accuracy')
        self.logger.info(f"📊 5折交叉验证准确率: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # 存储模型和测试结果
        self.models['xgboost'] = {
            'model': self.xgb_model,
            'X_train': X_train,
            'X_test': X_test, 
            'y_train': y_train,
            'y_test': y_test,
            'y_pred': y_pred,
            'accuracy': accuracy,
            'cv_scores': cv_scores
        }
        
        return self.xgb_model
    
    def compute_shap_values(self):
        """计算SHAP值进行模型解释"""
        self.logger.info("\n🔍 计算SHAP值进行模型解释...")
        
        # 使用TreeExplainer for XGBoost
        explainer = shap.TreeExplainer(self.xgb_model)
        
        # 计算SHAP值（使用全部数据，如果数据量太大可以采样）
        if len(self.X) > 5000:
            # 对于大数据集，随机采样
            sample_indices = np.random.choice(len(self.X), 5000, replace=False)
            X_sample = self.X.iloc[sample_indices]
            self.logger.info(f"📊 数据较大，采样 {len(X_sample)} 个样本计算SHAP值")
        else:
            X_sample = self.X
            self.logger.info(f"📊 使用全部 {len(X_sample)} 个样本计算SHAP值")
        
        # 计算SHAP值
        shap_values = explainer.shap_values(X_sample)
        
        # 存储SHAP结果
        self.shap_values = {
            'explainer': explainer,
            'shap_values': shap_values,
            'X_sample': X_sample,
            'feature_names': self.feature_names
        }
        
        self.logger.info("✅ SHAP值计算完成")
        
        return shap_values
    
    def analyze_feature_importance(self):
        """分析特征重要性"""
        self.logger.info("\n📊 分析特征重要性...")
        
        # 1. XGBoost内置特征重要性
        xgb_importance = self.xgb_model.feature_importances_
        
        # 2. 排列重要性
        perm_importance = permutation_importance(
            self.xgb_model, 
            self.models['xgboost']['X_test'], 
            self.models['xgboost']['y_test'],
            n_repeats=10,
            random_state=42
        )
        
        # 3. SHAP重要性（处理多分类情况）
        shap_values = self.shap_values['shap_values']
        
        # 调试信息
        self.logger.info(f"SHAP值类型: {type(shap_values)}")
        if isinstance(shap_values, list):
            self.logger.info(f"SHAP值列表长度: {len(shap_values)}")
            self.logger.info(f"第一个元素形状: {shap_values[0].shape if len(shap_values) > 0 else 'N/A'}")
        else:
            self.logger.info(f"SHAP值形状: {shap_values.shape}")
        
        # 对于多分类，SHAP值的形状是 [samples, features, classes]
        if shap_values.ndim == 3:
            # 多分类情况：计算所有类别的平均绝对SHAP值
            # shap_values形状: [samples, features, classes]
            # 我们要计算每个特征的平均重要性
            shap_importance = np.abs(shap_values).mean(axis=(0, 2))  # 对样本和类别维度求平均
        elif isinstance(shap_values, list):
            # 列表格式的多分类SHAP值
            shap_importance_by_class = []
            for i, shap_vals in enumerate(shap_values):
                if shap_vals.ndim == 2:  # [samples, features]
                    class_importance = np.abs(shap_vals).mean(axis=0)
                elif shap_vals.ndim == 1:  # [features]
                    class_importance = np.abs(shap_vals)
                else:
                    self.logger.warning(f"SHAP值维度异常: {shap_vals.ndim}")
                    class_importance = np.abs(shap_vals).flatten()[:len(self.feature_names)]
                
                # 确保长度匹配
                if len(class_importance) > len(self.feature_names):
                    class_importance = class_importance[:len(self.feature_names)]
                elif len(class_importance) < len(self.feature_names):
                    class_importance = np.pad(class_importance, (0, len(self.feature_names) - len(class_importance)))
                
                shap_importance_by_class.append(class_importance)
            
            # 计算所有类别的平均重要性
            shap_importance = np.mean(shap_importance_by_class, axis=0)
        else:
            # 二分类或其他情况
            if shap_values.ndim == 2:
                shap_importance = np.abs(shap_values).mean(axis=0)
            else:
                shap_importance = np.abs(shap_values).flatten()[:len(self.feature_names)]
        
        # 确保所有数组都是一维的
        xgb_importance = np.asarray(xgb_importance).flatten()
        perm_imp = np.asarray(perm_importance.importances_mean).flatten()
        shap_importance = np.asarray(shap_importance).flatten()
        
        # 确保所有数组长度一致
        n_features = len(self.feature_names)
        
        # 调整数组长度
        def adjust_array_length(arr, target_length, name):
            if len(arr) != target_length:
                self.logger.warning(f"{name}长度不匹配: {len(arr)} vs {target_length}")
                if len(arr) > target_length:
                    return arr[:target_length]
                else:
                    return np.pad(arr, (0, target_length - len(arr)))
            return arr
        
        xgb_importance = adjust_array_length(xgb_importance, n_features, "XGBoost重要性")
        perm_imp = adjust_array_length(perm_imp, n_features, "排列重要性")
        shap_importance = adjust_array_length(shap_importance, n_features, "SHAP重要性")
        
        # 创建重要性对比DataFrame
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'XGB_Importance': xgb_importance,
            'Permutation_Importance': perm_imp,
            'SHAP_Importance': shap_importance,
            'Category': [self.feature_categories[f] for f in self.feature_names]
        })
        
        # 标准化重要性分数（0-1范围）
        for col in ['XGB_Importance', 'Permutation_Importance', 'SHAP_Importance']:
            max_val = importance_df[col].max()
            if max_val > 0:
                importance_df[f'{col}_Normalized'] = importance_df[col] / max_val
            else:
                importance_df[f'{col}_Normalized'] = 0
        
        # 计算综合重要性分数
        importance_df['Combined_Importance'] = (
            importance_df['XGB_Importance_Normalized'] * 0.3 +
            importance_df['Permutation_Importance_Normalized'] * 0.3 +
            importance_df['SHAP_Importance_Normalized'] * 0.4
        )
        
        # 按综合重要性排序
        importance_df = importance_df.sort_values('Combined_Importance', ascending=False)
        
        # 输出前10个最重要特征
        self.logger.info("🏆 Top 10 最重要的驱动因子:")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            self.logger.info(f"   {i:2d}. {row['Feature']:25s} ({row['Category']:8s}) - 综合分数: {row['Combined_Importance']:.4f}")
        
        self.feature_importance = importance_df
        return importance_df
    
    def create_feature_importance_plots(self):
        """创建特征重要性可视化"""
        self.logger.info("\n📈 创建特征重要性可视化...")
        
        # 选择前15个最重要的特征
        top_features = self.feature_importance.head(15)
        
        # 创建综合重要性图
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        # 1. 综合重要性条形图
        ax1 = axes[0, 0]
        bars = ax1.barh(range(len(top_features)), top_features['Combined_Importance'], 
                       color=plt.cm.viridis(np.linspace(0, 1, len(top_features))))
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features['Feature'])
        ax1.set_xlabel('综合重要性分数')
        ax1.set_title('Top 15 驱动因子综合重要性排名', fontweight='bold', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax1.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center', fontweight='bold')
        
        # 2. 不同方法重要性对比
        ax2 = axes[0, 1]
        methods = ['XGB_Importance_Normalized', 'Permutation_Importance_Normalized', 'SHAP_Importance_Normalized']
        method_labels = ['XGBoost内置', '排列重要性', 'SHAP重要性']
        
        x = np.arange(len(top_features.head(10)))
        width = 0.25
        
        for i, (method, label) in enumerate(zip(methods, method_labels)):
            ax2.bar(x + i*width, top_features.head(10)[method], width, label=label, alpha=0.8)
        
        ax2.set_xlabel('特征')
        ax2.set_ylabel('标准化重要性分数')
        ax2.set_title('Top 10 特征的不同重要性测量方法对比', fontweight='bold', fontsize=14)
        ax2.set_xticks(x + width)
        ax2.set_xticklabels(top_features.head(10)['Feature'], rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 按类别汇总的重要性
        ax3 = axes[1, 0]
        category_importance = self.feature_importance.groupby('Category')['Combined_Importance'].sum().sort_values(ascending=False)
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(category_importance)))
        wedges, texts, autotexts = ax3.pie(category_importance.values, labels=category_importance.index, 
                                          autopct='%1.1f%%', colors=colors, startangle=90)
        ax3.set_title('各类别驱动因子重要性占比', fontweight='bold', fontsize=14)
        
        # 4. 重要性分布箱线图
        ax4 = axes[1, 1]
        category_data = []
        category_labels = []
        
        for category in self.feature_importance['Category'].unique():
            category_scores = self.feature_importance[
                self.feature_importance['Category'] == category
            ]['Combined_Importance']
            category_data.append(category_scores)
            category_labels.append(category)
        
        bp = ax4.boxplot(category_data, labels=category_labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax4.set_ylabel('综合重要性分数')
        ax4.set_title('各类别内部重要性分布', fontweight='bold', fontsize=14)
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图表
        filename = f"{self.output_dir}/特征重要性分析_综合图表.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"   ✅ 保存: {filename}")
    
    def create_shap_visualizations(self):
        """创建SHAP可视化"""
        self.logger.info("\n🎨 创建SHAP可视化...")
        
        # 由于是多分类问题，SHAP值是3D数组 [samples, features, classes]
        shap_values = self.shap_values['shap_values']
        X_sample = self.shap_values['X_sample']
        
        # 1. SHAP Summary Plot (所有类别)
        try:
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, 
                            class_names=[f'亚型{self.subtype_mapping[i]}' for i in range(5)],
                            show=False)
            plt.title('SHAP特征重要性汇总图 - 所有亚型', fontweight='bold', fontsize=14)
            plt.tight_layout()
            
            filename = f"{self.output_dir}/SHAP_汇总图_所有亚型.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            self.logger.info(f"   ✅ 保存: {filename}")
        except Exception as e:
            self.logger.warning(f"   ⚠️ SHAP汇总图创建失败: {str(e)}")
        
        # 2. 为每个亚型创建单独的SHAP图
        for class_idx in range(min(5, shap_values.shape[-1])):  # 确保不超过实际类别数
            try:
                plt.figure(figsize=(12, 8))
                # 对于多分类SHAP值，需要使用正确的索引方式
                if shap_values.ndim == 3:  # [samples, features, classes]
                    class_shap_values = shap_values[:, :, class_idx]
                else:  # 如果是列表格式
                    class_shap_values = shap_values[class_idx]
                
                shap.summary_plot(class_shap_values, X_sample, 
                                feature_names=self.feature_names, show=False)
                plt.title(f'SHAP特征影响分析 - 亚型{self.subtype_mapping[class_idx]}', 
                         fontweight='bold', fontsize=14)
                plt.tight_layout()
                
                filename = f"{self.output_dir}/SHAP_亚型{self.subtype_mapping[class_idx]}_影响分析.png"
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                plt.close()
                self.logger.info(f"   ✅ 保存: {filename}")
            except Exception as e:
                self.logger.warning(f"   ⚠️ 亚型{self.subtype_mapping.get(class_idx, class_idx)} SHAP图创建失败: {str(e)}")
        
        # 3. SHAP特征重要性条形图
        try:
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names,
                            plot_type="bar", class_names=[f'亚型{self.subtype_mapping[i]}' for i in range(5)],
                            show=False)
            plt.title('SHAP特征重要性排名', fontweight='bold', fontsize=14)
            plt.tight_layout()
            
            filename = f"{self.output_dir}/SHAP_特征重要性排名.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            self.logger.info(f"   ✅ 保存: {filename}")
        except Exception as e:
            self.logger.warning(f"   ⚠️ SHAP特征重要性图创建失败: {str(e)}")
    
    def analyze_driving_forces(self):
        """深入分析驱动力机制"""
        self.logger.info("\n🔬 深入分析驱动力机制...")
        
        # 计算每个亚型的平均SHAP值
        shap_values = self.shap_values['shap_values']
        X_sample = self.shap_values['X_sample']
        
        self.logger.info(f"SHAP值形状: {shap_values.shape}")
        
        # 为每个亚型计算驱动力分析
        driving_force_analysis = {}
        
        # 如果SHAP值是3D数组 (samples, features, classes)
        if shap_values.ndim == 3:
            n_samples, n_features, n_classes = shap_values.shape
            
            for class_idx in range(min(n_classes, 5)):  # 最多5个亚型
                subtype = self.subtype_mapping[class_idx]
                
                # 提取该类别的SHAP值 (samples, features)
                class_shap = shap_values[:, :, class_idx]
                
                # 计算该亚型的平均SHAP值
                mean_shap = np.mean(class_shap, axis=0)
                
                # 确保长度匹配特征数量
                if len(mean_shap) > len(self.feature_names):
                    mean_shap = mean_shap[:len(self.feature_names)]
                elif len(mean_shap) < len(self.feature_names):
                    mean_shap = np.pad(mean_shap, (0, len(self.feature_names) - len(mean_shap)))
                
                # 确保是一维数组
                mean_shap = np.asarray(mean_shap).flatten()
                
                # 创建驱动力分析结果
                driving_forces = pd.DataFrame({
                    'Feature': self.feature_names,
                    'Mean_SHAP': mean_shap,
                    'Abs_Mean_SHAP': np.abs(mean_shap),
                    'Category': [self.feature_categories[f] for f in self.feature_names]
                })
                
                # 按绝对SHAP值排序
                driving_forces = driving_forces.sort_values('Abs_Mean_SHAP', ascending=False)
                
                # 标注影响方向
                driving_forces['Impact_Direction'] = driving_forces['Mean_SHAP'].apply(
                    lambda x: '正向促进' if x > 0 else '负向抑制'
                )
                
                driving_force_analysis[subtype] = driving_forces
                
                # 输出该亚型的前5个驱动因子
                self.logger.info(f"\n🎯 亚型{subtype}的Top 5驱动因子:")
                for i, (_, row) in enumerate(driving_forces.head(5).iterrows(), 1):
                    direction = "📈" if row['Mean_SHAP'] > 0 else "📉"
                    self.logger.info(f"   {i}. {row['Feature']:25s} {direction} {row['Impact_Direction']:6s} (SHAP: {row['Mean_SHAP']:+.4f})")
        
        # 如果SHAP值是列表格式
        elif isinstance(shap_values, list):
            for class_idx in range(min(len(shap_values), 5)):
                subtype = self.subtype_mapping[class_idx]
                
                if class_idx < len(shap_values):
                    class_shap = shap_values[class_idx]
                    mean_shap = np.mean(class_shap, axis=0) if class_shap.ndim == 2 else class_shap
                    mean_shap = np.asarray(mean_shap).flatten()
                    
                    # 长度调整
                    if len(mean_shap) > len(self.feature_names):
                        mean_shap = mean_shap[:len(self.feature_names)]
                    elif len(mean_shap) < len(self.feature_names):
                        mean_shap = np.pad(mean_shap, (0, len(self.feature_names) - len(mean_shap)))
                    
                    # 创建分析结果
                    driving_forces = pd.DataFrame({
                        'Feature': self.feature_names,
                        'Mean_SHAP': mean_shap,
                        'Abs_Mean_SHAP': np.abs(mean_shap),
                        'Category': [self.feature_categories[f] for f in self.feature_names]
                    })
                    
                    driving_forces = driving_forces.sort_values('Abs_Mean_SHAP', ascending=False)
                    driving_forces['Impact_Direction'] = driving_forces['Mean_SHAP'].apply(
                        lambda x: '正向促进' if x > 0 else '负向抑制'
                    )
                    
                    driving_force_analysis[subtype] = driving_forces
                    
                    # 输出结果
                    self.logger.info(f"\n🎯 亚型{subtype}的Top 5驱动因子:")
                    for i, (_, row) in enumerate(driving_forces.head(5).iterrows(), 1):
                        direction = "📈" if row['Mean_SHAP'] > 0 else "📉"
                        self.logger.info(f"   {i}. {row['Feature']:25s} {direction} {row['Impact_Direction']:6s} (SHAP: {row['Mean_SHAP']:+.4f})")
                else:
                    self.logger.warning(f"   ⚠️ 亚型{subtype}的SHAP值不可用")
        
        else:
            self.logger.error("SHAP值格式不支持")
            return {}
        
        self.driving_force_analysis = driving_force_analysis
        return driving_force_analysis
    
    def create_driving_force_heatmap(self):
        """创建驱动力热力图"""
        self.logger.info("\n🔥 创建驱动力热力图...")
        
        # 构建热力图数据矩阵
        features = self.feature_names
        subtypes = ['A', 'B', 'C', 'D', 'E']
        
        # 创建SHAP值矩阵
        shap_matrix = np.zeros((len(features), len(subtypes)))
        
        for j, subtype in enumerate(subtypes):
            if subtype in self.driving_force_analysis:
                for i, feature in enumerate(features):
                    feature_data = self.driving_force_analysis[subtype]
                    feature_row = feature_data[feature_data['Feature'] == feature]
                    if not feature_row.empty:
                        shap_matrix[i, j] = feature_row['Mean_SHAP'].iloc[0]
        
        # 创建热力图
        plt.figure(figsize=(12, max(16, len(features) * 0.4)))
        
        # 使用RdBu_r颜色映射，红色表示正向影响，蓝色表示负向影响
        sns.heatmap(shap_matrix, 
                   xticklabels=[f'亚型{s}' for s in subtypes],
                   yticklabels=features,
                   annot=True, 
                   fmt='.3f',
                   cmap='RdBu_r',
                   center=0,
                   cbar_kws={'label': 'SHAP值 (驱动力强度)', 'shrink': 0.8},
                   linewidths=0.5)
        
        plt.title('超级大陆亚型驱动力热力图\n(红色=正向促进, 蓝色=负向抑制)', 
                 fontweight='bold', fontsize=16)
        plt.xlabel('城市发展亚型', fontsize=12)
        plt.ylabel('驱动因子', fontsize=12)
        plt.xticks(rotation=0)
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        # 保存热力图
        filename = f"{self.output_dir}/驱动力热力图_SHAP值.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"   ✅ 保存: {filename}")
    
    def export_results(self):
        """导出所有分析结果"""
        self.logger.info("\n💾 导出分析结果...")
        
        # 1. 导出特征重要性结果
        importance_file = f"{self.output_dir}/特征重要性分析结果.csv"
        self.feature_importance.to_csv(importance_file, index=False, encoding='utf-8-sig')
        self.logger.info(f"   ✅ 特征重要性: {importance_file}")
        
        # 2. 导出各亚型驱动力分析
        for subtype, analysis in self.driving_force_analysis.items():
            subtype_file = f"{self.output_dir}/亚型{subtype}_驱动力分析.csv"
            analysis.to_csv(subtype_file, index=False, encoding='utf-8-sig')
            self.logger.info(f"   ✅ 亚型{subtype}驱动力: {subtype_file}")
        
        # 3. 导出模型性能报告
        performance_file = f"{self.output_dir}/模型性能报告.txt"
        with open(performance_file, 'w', encoding='utf-8') as f:
            f.write("超级大陆亚型驱动力分析 - 模型性能报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"分析日期: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}\n")
            f.write(f"数据规模: {len(self.supercontinent_data):,} 个超级大陆城市\n")
            f.write(f"特征数量: {len(self.feature_names)} 个外在驱动因子\n\n")
            
            # XGBoost性能
            model_info = self.models['xgboost']
            f.write("XGBoost模型性能:\n")
            f.write("-" * 20 + "\n")
            f.write(f"测试集准确率: {model_info['accuracy']:.4f}\n")
            f.write(f"交叉验证准确率: {model_info['cv_scores'].mean():.4f} ± {model_info['cv_scores'].std():.4f}\n\n")
            
            # 特征重要性总结
            f.write("Top 10 最重要驱动因子:\n")
            f.write("-" * 20 + "\n")
            for i, (_, row) in enumerate(self.feature_importance.head(10).iterrows(), 1):
                f.write(f"{i:2d}. {row['Feature']:25s} ({row['Category']:8s}) - {row['Combined_Importance']:.4f}\n")
            
            # 各亚型关键驱动因子
            f.write(f"\n各亚型关键驱动因子 (Top 3):\n")
            f.write("-" * 30 + "\n")
            for subtype, analysis in self.driving_force_analysis.items():
                f.write(f"\n亚型{subtype}:\n")
                for i, (_, row) in enumerate(analysis.head(3).iterrows(), 1):
                    direction = "📈" if row['Mean_SHAP'] > 0 else "📉"
                    f.write(f"  {i}. {row['Feature']} {direction} {row['Impact_Direction']} (SHAP: {row['Mean_SHAP']:+.4f})\n")
        
        self.logger.info(f"   ✅ 模型报告: {performance_file}")
    
    def run_complete_analysis(self):
        """运行完整的驱动力分析"""
        self.logger.info("\n" + "="*60)
        self.logger.info("🎯 开始超级大陆亚型驱动力分析 (XGBoost + SHAP)...")
        self.logger.info("="*60)
        
        try:
            # 数据准备
            self.load_and_prepare_data()
            self.prepare_features()
            
            # 模型训练
            self.train_xgboost_model()
            
            # SHAP分析
            self.compute_shap_values()
            
            # 驱动力分析
            self.analyze_feature_importance()
            self.analyze_driving_forces()
            
            # 可视化
            self.create_feature_importance_plots()
            self.create_shap_visualizations()
            self.create_driving_force_heatmap()
            
            # 导出结果
            self.export_results()
            
            self.logger.info("\n" + "="*60)
            self.logger.info("🎉 超级大陆亚型驱动力分析完成！")
            self.logger.info(f"📁 所有结果已保存至: {self.output_dir}")
            self.logger.info("="*60)
            
        except Exception as e:
            self.logger.error(f"\n❌ 分析过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    # 配置数据路径
    base_data_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\要素提取值_2025.05.21\总共提取到的要素值"
    
    features_path = os.path.join(base_data_path, "final_results_要素合集_updated.csv")
    clustering_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\DBSCAN类比+子类别_7.7\城市四要素_三种聚类对比结果_含子聚类.csv"
    
    # 输出目录
    output_dir = rf"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\Supercontinent_DriverForce_XGBoost_SHAP_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # 创建分析实例并运行
    analyzer = SupercontinentSubtypeDriverForceAnalysis(features_path, clustering_path, output_dir)
    analyzer.run_complete_analysis()

if __name__ == "__main__":
    main() 