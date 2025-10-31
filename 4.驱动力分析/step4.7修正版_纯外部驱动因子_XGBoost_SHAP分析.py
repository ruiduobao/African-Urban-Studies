"""
修正版驱动力分析脚本 - 纯外部驱动因子 XGBoost + SHAP
=========================================================

目的：完全排除数据泄露问题，使用纯外部驱动因子分析城市发展亚型分类的真正驱动力。

⚠️  重要修正：
1. 完全排除与聚类相关的特征（不透水面发展模式特征）
2. 只使用纯外部驱动因子：地形、区位、气候、基础设施、制度环境等
3. 扩展时序特征：尽可能使用更多年份的人口和夜光数据
4. 避免循环预测，确保分析的科学性

核心分析：
1. 预测能力：哪些外部因子能够预测城市发展亚型
2. 影响程度：每个外部因子对分类决策的贡献度  
3. 影响方向：外部因子如何影响亚型归属
4. 因子交互：不同外部因子间的相互作用

作者：锐多宝 (ruiduobao) - GIS & RS 科学家  
日期：2025年7月15日
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import logging
from datetime import datetime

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

warnings.filterwarnings('ignore')

def setup_logging(output_dir):
    """设置日志系统"""
    log_file = os.path.join(output_dir, f"corrected_external_driver_analysis_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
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

class CorrectedExternalDriverAnalysis:
    """修正版纯外部驱动因子分析类 - XGBoost + SHAP"""
    
    def __init__(self, optimized_clustering_path, development_data_path, output_dir):
        """
        初始化修正版驱动力分析系统
        
        Parameters:
        -----------
        optimized_clustering_path : str
            优化聚类结果文件路径（包含optimal_cluster列）
        development_data_path : str
            年度发展数据文件路径（仅用于获取纯外部特征）
        output_dir : str
            结果输出目录
        """
        self.optimized_clustering_path = optimized_clustering_path
        self.development_data_path = development_data_path
        self.output_dir = output_dir
        self.clustering_data = None
        self.X = None  # 特征矩阵
        self.y = None  # 目标变量（优化聚类）
        self.feature_names = None
        self.models = {}  # 存储不同模型
        self.shap_values = {}  # 存储SHAP值
        self.subtype_mapping = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}  # 4个聚类
        self.country_encoder = None  # 国别编码器
        self.colonial_encoder = None  # 宗主国编码器
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置日志
        self.logger = setup_logging(output_dir)
        
        self.logger.info("🚀 初始化修正版纯外部驱动因子分析系统 (XGBoost + SHAP)...")
        self.logger.info("⚠️  重要修正：完全排除数据泄露，只使用纯外部驱动因子")
        self.logger.info(f"📊 优化聚类结果路径: {optimized_clustering_path}")
        self.logger.info(f"📅 年度发展数据路径: {development_data_path}")
        self.logger.info(f"💾 输出目录: {output_dir}")
    
    def load_and_prepare_data(self):
        """加载并准备机器学习数据"""
        self.logger.info("\n📂 正在加载和准备数据...")
        
        # 加载优化聚类结果（这个文件已经包含了合并的特征数据）
        self.clustering_data = pd.read_csv(self.optimized_clustering_path)
        self.logger.info(f"✅ 优化聚类数据加载: {self.clustering_data.shape[0]} 条记录, {self.clustering_data.shape[1]} 个字段")
        
        # 检查必要列
        if 'optimal_cluster' not in self.clustering_data.columns:
            self.logger.error("❌ 未找到 'optimal_cluster' 列")
            raise ValueError("需要先运行聚类优化分析")
        
        # 显示聚类分布
        self._display_cluster_distribution()
    
    def _display_cluster_distribution(self):
        """显示优化聚类分布"""
        self.logger.info("\n📈 优化聚类分布:")
        cluster_counts = self.clustering_data['optimal_cluster'].value_counts().sort_index()
        total = len(self.clustering_data)
        
        for cluster, count in cluster_counts.items():
            percentage = (count / total) * 100
            subtype = self.subtype_mapping.get(cluster, f'Cluster_{cluster}')
            self.logger.info(f"   聚类 {cluster} (亚型{subtype}): {count:,} 个城市 ({percentage:.1f}%)")
    
    def prepare_external_features(self):
        """准备纯外部驱动因子特征（完全排除可能的数据泄露）"""
        self.logger.info("\n🔬 准备纯外部驱动因子特征...")
        self.logger.info("⚠️  严格排除：所有与不透水面发展相关的特征")
        
        # ❌ 完全排除的特征类别（避免数据泄露）
        excluded_features = {
            '不透水面发展特征': [
                'total_dev', 'peak_year', 'gini_coefficient', 'division_index',
                'recent_5yr_pct', 'development_stage', 'years_to_80pct'
            ],
            '年度百分比特征': [f'pct_{year}' for year in range(1985, 2025)],
            '累计发展特征': [f'cum_{year}' for year in range(1985, 2025)],
            '年度增量特征': [f'is_{year}' for year in range(1985, 2025)]
        }
        
        # 记录排除的特征
        all_excluded = []
        for category, features in excluded_features.items():
            excluded_count = len([f for f in features if f in self.clustering_data.columns])
            if excluded_count > 0:
                all_excluded.extend([f for f in features if f in self.clustering_data.columns])
                self.logger.info(f"   ❌ 排除 {category}: {excluded_count} 个特征")
        
        self.logger.info(f"   ❌ 总共排除 {len(all_excluded)} 个可能泄露的特征")
        
        # ✅ 定义纯外部驱动因子特征
        external_driver_features = {
            '地形因子': ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std'],
            '区位因子': ['ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT', 'longitude', 'latitude'],
            '气候因子': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
            '人口因子': self._get_population_features(),
            '夜光因子': self._get_nightlight_features(),
            '制度环境因子': ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER']
        }
        
        # 合并所有纯外部特征
        all_external_features = []
        self.feature_categories = {}
        
        for category, features in external_driver_features.items():
            for feature in features:
                if feature in self.clustering_data.columns:
                    all_external_features.append(feature)
                    self.feature_categories[feature] = category
                else:
                    self.logger.warning(f"   ⚠️ 外部特征 '{feature}' 未找到")
        
        self.feature_names = all_external_features
        self.logger.info(f"✅ 最终选择 {len(all_external_features)} 个纯外部驱动因子特征")
        
        # 准备特征矩阵和目标变量
        self.X = self.clustering_data[all_external_features].copy()
        self.y = self.clustering_data['optimal_cluster'].copy()  # 使用优化聚类结果
        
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
            self.X = self.X.drop('COUNTRY_ISO', axis=1)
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
            self.X = self.X.drop('FORMER_COLONIAL_POWER', axis=1)
            self.feature_names = [f if f != 'FORMER_COLONIAL_POWER' else 'FORMER_COLONIAL_POWER_encoded' for f in self.feature_names]
            self.feature_categories['FORMER_COLONIAL_POWER_encoded'] = '制度环境因子'
            
            self.logger.info("✅ 宗主国编码完成：FORMER_COLONIAL_POWER → FORMER_COLONIAL_POWER_encoded")
        
        # 处理缺失值
        self.X = self.X.fillna(self.X.median())
        
        # 检查数据质量
        self.logger.info(f"📊 纯外部特征矩阵形状: {self.X.shape}")
        self.logger.info(f"🎯 目标变量分布: {self.y.value_counts().sort_index().to_dict()}")
        
        # 按类别统计特征数量
        category_counts = {}
        for feature, category in self.feature_categories.items():
            category_counts[category] = category_counts.get(category, 0) + 1
        
        self.logger.info(f"📋 纯外部特征分类统计:")
        for category, count in category_counts.items():
            self.logger.info(f"   {category}: {count} 个特征")
        
        return self.X, self.y
    
    def _get_population_features(self):
        """获取人口相关特征（尽可能多的年份）"""
        # 基础人口特征
        base_population = [
            'landscan_mean_pixel_2000', 'landscan_mean_pixel_2010', 'landscan_mean_pixel_2020',
            'landscan_sum_2000', 'landscan_sum_2010', 'landscan_sum_2020'
        ]
        
        # 尝试寻找更多年份的人口数据
        potential_years = list(range(1990, 2025, 5))  # 每5年一个
        extended_population = []
        
        for year in potential_years:
            extended_population.extend([
                f'landscan_mean_pixel_{year}',
                f'landscan_sum_{year}'
            ])
        
        # 合并并去重
        all_population = list(set(base_population + extended_population))
        
        # 只返回数据中实际存在的特征
        available_population = [f for f in all_population if f in self.clustering_data.columns]
        
        if len(available_population) > len(base_population):
            self.logger.info(f"   📈 扩展人口特征：从 {len(base_population)} 个增加到 {len(available_population)} 个")
        
        return available_population
    
    def _get_nightlight_features(self):
        """获取夜光相关特征（尽可能多的年份）"""
        # 基础夜光特征
        base_nightlight = ['NTL_2000', 'NTL_2010', 'NTL_2020']
        
        # 尝试寻找更多年份的夜光数据
        potential_years = list(range(1992, 2025))  # 夜光数据从1992年开始
        extended_nightlight = [f'NTL_{year}' for year in potential_years]
        
        # 合并并去重
        all_nightlight = list(set(base_nightlight + extended_nightlight))
        
        # 只返回数据中实际存在的特征
        available_nightlight = [f for f in all_nightlight if f in self.clustering_data.columns]
        
        if len(available_nightlight) > len(base_nightlight):
            self.logger.info(f"   🌟 扩展夜光特征：从 {len(base_nightlight)} 个增加到 {len(available_nightlight)} 个")
        
        return available_nightlight
    
    def train_xgboost_model(self):
        """训练XGBoost分类模型"""
        self.logger.info("\n🤖 训练XGBoost分类模型（纯外部驱动因子）...")
        
        # 分割训练和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        self.logger.info(f"📊 训练集: {X_train.shape[0]} 样本")
        self.logger.info(f"📊 测试集: {X_test.shape[0]} 样本")
        
        # 配置XGBoost参数（针对4分类优化）
        xgb_params = {
            'objective': 'multi:softprob',
            'num_class': 4,  # 4个聚类
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }
        
        # 训练模型
        self.xgb_model = xgb.XGBClassifier(**xgb_params)
        self.xgb_model.fit(X_train, y_train)
        
        # 模型评估
        y_pred = self.xgb_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.logger.info(f"✅ XGBoost模型训练完成（纯外部特征）")
        self.logger.info(f"🎯 测试集准确率: {accuracy:.4f}")
        
        # 交叉验证评估
        cv_scores = cross_val_score(self.xgb_model, self.X, self.y, cv=5, scoring='accuracy')
        self.logger.info(f"📊 5折交叉验证准确率: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # 评估结果分析
        if accuracy < 0.35:  # 随机预测4分类约25%
            self.logger.info("📝 分析结果：外部驱动因子对聚类的预测能力有限")
            self.logger.info("   这表明城市发展亚型可能更多依赖内在发展模式而非外部环境")
        elif accuracy > 0.5:
            self.logger.info("📝 分析结果：外部驱动因子对聚类有较强预测能力")
            self.logger.info("   这表明外部环境确实是城市发展亚型分化的重要驱动力")
        else:
            self.logger.info("📝 分析结果：外部驱动因子对聚类有中等预测能力")
            self.logger.info("   这表明外部环境与内在发展模式共同影响城市发展亚型")
        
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
        self.logger.info("\n🔍 计算SHAP值进行模型解释（纯外部因子）...")
        
        # 使用TreeExplainer for XGBoost
        explainer = shap.TreeExplainer(self.xgb_model)
        
        # 对于大数据集，随机采样计算SHAP值
        if len(self.X) > 5000:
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
        self.logger.info("\n📊 分析外部驱动因子重要性...")
        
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
        
        # 3. SHAP重要性（针对多分类）
        shap_values = self.shap_values['shap_values']
        
        # 处理多分类SHAP值
        if isinstance(shap_values, list) and len(shap_values) == 4:
            # 列表格式：每个类别一个数组
            shap_importance_by_class = []
            for i, shap_vals in enumerate(shap_values):
                class_importance = np.abs(shap_vals).mean(axis=0)
                shap_importance_by_class.append(class_importance)
            
            # 计算所有类别的平均重要性
            shap_importance = np.mean(shap_importance_by_class, axis=0)
            
        elif shap_values.ndim == 3:
            # 3D数组：[samples, features, classes]
            shap_importance = np.abs(shap_values).mean(axis=(0, 2))
        else:
            # 其他格式
            shap_importance = np.abs(shap_values).mean(axis=0) if shap_values.ndim == 2 else np.abs(shap_values)
        
        # 确保所有重要性数组长度一致
        n_features = len(self.feature_names)
        xgb_importance = np.asarray(xgb_importance)[:n_features]
        perm_imp = np.asarray(perm_importance.importances_mean)[:n_features]
        shap_importance = np.asarray(shap_importance)[:n_features]
        
        # 创建重要性对比DataFrame
        importance_df = pd.DataFrame({
            'Feature': self.feature_names[:n_features],
            'XGB_Importance': xgb_importance,
            'Permutation_Importance': perm_imp,
            'SHAP_Importance': shap_importance,
            'Category': [self.feature_categories[f] for f in self.feature_names[:n_features]]
        })
        
        # 标准化重要性分数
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
        self.logger.info("🏆 Top 10 最重要的外部驱动因子:")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            self.logger.info(f"   {i:2d}. {row['Feature']:25s} ({row['Category']:12s}) - 综合分数: {row['Combined_Importance']:.4f}")
        
        # 分析制度环境因子的重要性
        institutional_features = importance_df[importance_df['Category'] == '制度环境因子']
        if not institutional_features.empty:
            self.logger.info("\n🏛️ 制度环境因子重要性分析:")
            for _, row in institutional_features.iterrows():
                self.logger.info(f"   {row['Feature']:25s} - 综合分数: {row['Combined_Importance']:.4f}")
        
        self.feature_importance = importance_df
        return importance_df
    
    def analyze_driving_forces_by_cluster(self):
        """按聚类分析外部驱动力机制"""
        self.logger.info("\n🔬 按聚类分析外部驱动力机制...")
        
        shap_values = self.shap_values['shap_values']
        X_sample = self.shap_values['X_sample']
        
        driving_force_analysis = {}
        
        # 处理多分类SHAP值
        if isinstance(shap_values, list):
            for class_idx in range(len(shap_values)):
                subtype = self.subtype_mapping[class_idx]
                
                class_shap = shap_values[class_idx]
                mean_shap = np.mean(class_shap, axis=0)
                
                # 创建驱动力分析结果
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
                
                # 输出该亚型的前5个外部驱动因子
                self.logger.info(f"\n🎯 亚型{subtype}的Top 5外部驱动因子:")
                for i, (_, row) in enumerate(driving_forces.head(5).iterrows(), 1):
                    direction = "📈" if row['Mean_SHAP'] > 0 else "📉"
                    self.logger.info(f"   {i}. {row['Feature']:25s} {direction} {row['Impact_Direction']:6s} (SHAP: {row['Mean_SHAP']:+.4f})")
        
        self.driving_force_analysis = driving_force_analysis
        return driving_force_analysis
    
    def create_comprehensive_visualizations(self):
        """创建综合可视化"""
        self.logger.info("\n🎨 创建综合可视化...")
        
        # 1. 外部特征重要性图
        self._create_external_feature_importance_plots()
        
        # 2. SHAP可视化
        self._create_shap_visualizations()
        
        # 3. 外部驱动力热力图
        self._create_external_driving_force_heatmap()
        
        # 4. 制度环境因子专项分析
        self._create_institutional_analysis()
    
    def _create_external_feature_importance_plots(self):
        """创建外部特征重要性图表"""
        # 选择前15个最重要的特征
        top_features = self.feature_importance.head(15)
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        # 1. 综合重要性条形图
        ax1 = axes[0, 0]
        bars = ax1.barh(range(len(top_features)), top_features['Combined_Importance'], 
                       color=plt.cm.viridis(np.linspace(0, 1, len(top_features))))
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features['Feature'])
        ax1.set_xlabel('综合重要性分数')
        ax1.set_title('Top 15 外部驱动因子综合重要性排名\n(纯外部因子，排除数据泄露)', fontweight='bold', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # 2. 按类别汇总的重要性
        ax2 = axes[0, 1]
        category_importance = self.feature_importance.groupby('Category')['Combined_Importance'].sum().sort_values(ascending=False)
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(category_importance)))
        wedges, texts, autotexts = ax2.pie(category_importance.values, labels=category_importance.index, 
                                          autopct='%1.1f%%', colors=colors, startangle=90)
        ax2.set_title('各类别外部驱动因子重要性占比', fontweight='bold', fontsize=14)
        
        # 3. 制度环境因子重要性
        ax3 = axes[1, 0]
        institutional_features = self.feature_importance[self.feature_importance['Category'] == '制度环境因子']
        if not institutional_features.empty:
            ax3.bar(range(len(institutional_features)), institutional_features['Combined_Importance'])
            ax3.set_xticks(range(len(institutional_features)))
            ax3.set_xticklabels(institutional_features['Feature'], rotation=45, ha='right')
            ax3.set_ylabel('综合重要性分数')
            ax3.set_title('制度环境因子重要性', fontweight='bold', fontsize=14)
            ax3.grid(True, alpha=0.3)
        
        # 4. 不同方法重要性对比
        ax4 = axes[1, 1]
        methods = ['XGB_Importance_Normalized', 'Permutation_Importance_Normalized', 'SHAP_Importance_Normalized']
        method_labels = ['XGBoost内置', '排列重要性', 'SHAP重要性']
        
        x = np.arange(len(top_features.head(8)))
        width = 0.25
        
        for i, (method, label) in enumerate(zip(methods, method_labels)):
            ax4.bar(x + i*width, top_features.head(8)[method], width, label=label, alpha=0.8)
        
        ax4.set_xlabel('特征')
        ax4.set_ylabel('标准化重要性分数')
        ax4.set_title('Top 8 外部特征的不同重要性测量方法对比', fontweight='bold', fontsize=14)
        ax4.set_xticks(x + width)
        ax4.set_xticklabels(top_features.head(8)['Feature'], rotation=45, ha='right')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = f"{self.output_dir}/外部特征重要性综合分析_修正版.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"   ✅ 保存: {filename}")
    
    def _create_shap_visualizations(self):
        """创建SHAP可视化"""
        shap_values = self.shap_values['shap_values']
        X_sample = self.shap_values['X_sample']
        
        # 1. SHAP Summary Plot (所有类别)
        try:
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names, 
                            class_names=[f'亚型{self.subtype_mapping[i]}' for i in range(4)],
                            show=False)
            plt.title('SHAP外部驱动因子重要性汇总图 - 修正版（4个亚型）', fontweight='bold', fontsize=14)
            plt.tight_layout()
            
            filename = f"{self.output_dir}/SHAP_外部驱动因子_汇总图_修正版.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            self.logger.info(f"   ✅ 保存: {filename}")
        except Exception as e:
            self.logger.warning(f"   ⚠️ SHAP汇总图创建失败: {str(e)}")
        
        # 2. 为每个亚型创建单独的SHAP图
        if isinstance(shap_values, list):
            for class_idx in range(len(shap_values)):
                try:
                    plt.figure(figsize=(12, 8))
                    shap.summary_plot(shap_values[class_idx], X_sample, 
                                    feature_names=self.feature_names, show=False)
                    plt.title(f'SHAP外部驱动因子影响分析 - 亚型{self.subtype_mapping[class_idx]}（修正版）', 
                             fontweight='bold', fontsize=14)
                    plt.tight_layout()
                    
                    filename = f"{self.output_dir}/SHAP_亚型{self.subtype_mapping[class_idx]}_外部驱动因子_修正版.png"
                    plt.savefig(filename, dpi=300, bbox_inches='tight')
                    plt.close()
                    self.logger.info(f"   ✅ 保存: {filename}")
                except Exception as e:
                    self.logger.warning(f"   ⚠️ 亚型{self.subtype_mapping[class_idx]} SHAP图创建失败: {str(e)}")
    
    def _create_external_driving_force_heatmap(self):
        """创建外部驱动力热力图"""
        # 构建热力图数据矩阵
        features = self.feature_names
        subtypes = ['A', 'B', 'C', 'D']  # 4个聚类
        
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
        plt.figure(figsize=(10, max(16, len(features) * 0.3)))
        
        sns.heatmap(shap_matrix, 
                   xticklabels=[f'亚型{s}' for s in subtypes],
                   yticklabels=features,
                   annot=True, 
                   fmt='.3f',
                   cmap='RdBu_r',
                   center=0,
                   cbar_kws={'label': 'SHAP值 (外部驱动力强度)', 'shrink': 0.8},
                   linewidths=0.5)
        
        plt.title('外部驱动力热力图（修正版 - 4个亚型）\n(红色=正向促进, 蓝色=负向抑制)', 
                 fontweight='bold', fontsize=16)
        plt.xlabel('城市发展亚型', fontsize=12)
        plt.ylabel('外部驱动因子', fontsize=12)
        plt.xticks(rotation=0)
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        filename = f"{self.output_dir}/外部驱动力热力图_修正版_SHAP值.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"   ✅ 保存: {filename}")
    
    def _create_institutional_analysis(self):
        """创建制度环境因子专项分析"""
        institutional_features = [f for f in self.feature_names if 'encoded' in f]
        
        if not institutional_features:
            self.logger.info("   ⚠️ 未发现制度环境特征，跳过制度环境分析")
            return
        
        # 制度环境因子在各亚型中的SHAP值变化
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for idx, subtype in enumerate(['A', 'B', 'C', 'D']):
            if subtype in self.driving_force_analysis:
                ax = axes[idx]
                
                # 获取该亚型的制度环境特征SHAP值
                subtype_data = self.driving_force_analysis[subtype]
                institutional_data = subtype_data[subtype_data['Feature'].isin(institutional_features)]
                
                if not institutional_data.empty:
                    # 绘制
                    colors = ['red' if v > 0 else 'blue' for v in institutional_data['Mean_SHAP']]
                    ax.bar(range(len(institutional_data)), institutional_data['Mean_SHAP'], color=colors, alpha=0.7)
                    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
                    ax.set_title(f'亚型{subtype} - 制度环境因子SHAP值', fontweight='bold')
                    ax.set_xticks(range(len(institutional_data)))
                    ax.set_xticklabels(institutional_data['Feature'], rotation=45, ha='right')
                    ax.set_ylabel('SHAP值')
                    ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = f"{self.output_dir}/制度环境因子专项分析_修正版.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"   ✅ 保存: {filename}")
    
    def export_comprehensive_results(self):
        """导出全面的分析结果"""
        self.logger.info("\n💾 导出全面分析结果...")
        
        # 1. 导出外部特征重要性结果
        importance_file = f"{self.output_dir}/外部特征重要性分析结果_修正版.csv"
        self.feature_importance.to_csv(importance_file, index=False, encoding='utf-8-sig')
        self.logger.info(f"   ✅ 外部特征重要性: {importance_file}")
        
        # 2. 导出各亚型外部驱动力分析
        for subtype, analysis in self.driving_force_analysis.items():
            subtype_file = f"{self.output_dir}/亚型{subtype}_外部驱动力分析_修正版.csv"
            analysis.to_csv(subtype_file, index=False, encoding='utf-8-sig')
            self.logger.info(f"   ✅ 亚型{subtype}外部驱动力: {subtype_file}")
        
        # 3. 导出模型性能报告
        self._create_corrected_performance_report()
    
    def _create_corrected_performance_report(self):
        """创建修正版性能报告"""
        performance_file = f"{self.output_dir}/模型性能报告_修正版.txt"
        with open(performance_file, 'w', encoding='utf-8') as f:
            f.write("修正版纯外部驱动因子分析 - 模型性能报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"分析日期: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}\n")
            f.write(f"数据规模: {len(self.clustering_data):,} 个超级大陆城市\n")
            f.write(f"聚类数量: 4个（基于优化聚类结果）\n")
            f.write(f"外部特征数量: {len(self.feature_names)} 个纯外部驱动因子\n\n")
            
            # 重要修正说明
            f.write("重要修正说明:\n")
            f.write("-" * 30 + "\n")
            f.write("✅ 完全排除数据泄露：所有与不透水面发展相关的特征\n")
            f.write("✅ 只使用纯外部驱动因子：地形、区位、气候、基础设施、制度环境\n")
            f.write("✅ 避免循环预测：不用发展模式特征预测发展亚型\n")
            f.write("✅ 扩展时序特征：尽可能使用更多年份的人口和夜光数据\n\n")
            
            # 聚类分布
            f.write("聚类分布:\n")
            f.write("-" * 20 + "\n")
            cluster_counts = self.clustering_data['optimal_cluster'].value_counts().sort_index()
            total = len(self.clustering_data)
            for cluster, count in cluster_counts.items():
                pct = count / total * 100
                subtype = self.subtype_mapping.get(cluster, f'Cluster_{cluster}')
                f.write(f"亚型{subtype}: {count:,} 个城市 ({pct:.1f}%)\n")
            
            # XGBoost性能
            model_info = self.models['xgboost']
            f.write(f"\nXGBoost模型性能（纯外部特征）:\n")
            f.write("-" * 30 + "\n")
            f.write(f"测试集准确率: {model_info['accuracy']:.4f}\n")
            f.write(f"交叉验证准确率: {model_info['cv_scores'].mean():.4f} ± {model_info['cv_scores'].std():.4f}\n")
            
            # 结果解释
            accuracy = model_info['accuracy']
            if accuracy < 0.35:
                f.write(f"\n结果解释:\n")
                f.write("外部驱动因子对城市发展亚型的预测能力有限，这表明:\n")
                f.write("- 城市发展亚型更多依赖内在发展模式和历史路径\n")
                f.write("- 外部环境因素对城市发展亚型分化的影响相对较小\n")
                f.write("- 城市内部动力学可能是决定发展亚型的主要因素\n")
            elif accuracy > 0.5:
                f.write(f"\n结果解释:\n")
                f.write("外部驱动因子对城市发展亚型具有较强的预测能力，这表明:\n")
                f.write("- 外部环境确实是城市发展亚型分化的重要驱动力\n")
                f.write("- 地理位置、气候、制度环境等外部因素发挥关键作用\n")
                f.write("- 城市发展受到外部约束和机遇的显著影响\n")
            else:
                f.write(f"\n结果解释:\n")
                f.write("外部驱动因子对城市发展亚型具有中等预测能力，这表明:\n")
                f.write("- 外部环境与内在发展模式共同影响城市发展亚型\n")
                f.write("- 需要综合考虑外部条件和内部动力学\n")
                f.write("- 城市发展是内外因素相互作用的结果\n")
            
            # 外部特征重要性总结
            f.write(f"\nTop 10 最重要外部驱动因子:\n")
            f.write("-" * 30 + "\n")
            for i, (_, row) in enumerate(self.feature_importance.head(10).iterrows(), 1):
                f.write(f"{i:2d}. {row['Feature']:25s} ({row['Category']:12s}) - {row['Combined_Importance']:.4f}\n")
            
            # 制度环境因子分析
            institutional_features = self.feature_importance[
                self.feature_importance['Category'] == '制度环境因子'
            ]
            if not institutional_features.empty:
                f.write(f"\n制度环境因子分析:\n")
                f.write("-" * 20 + "\n")
                f.write(f"包含 {len(institutional_features)} 个制度环境特征\n")
                f.write("制度环境因子重要性排名:\n")
                for i, (_, row) in enumerate(institutional_features.sort_values('Combined_Importance', ascending=False).iterrows(), 1):
                    f.write(f"  {i}. {row['Feature']} - {row['Combined_Importance']:.4f}\n")
            
            # 各亚型关键外部驱动因子
            f.write(f"\n各亚型关键外部驱动因子 (Top 3):\n")
            f.write("-" * 35 + "\n")
            for subtype, analysis in self.driving_force_analysis.items():
                f.write(f"\n亚型{subtype}:\n")
                for i, (_, row) in enumerate(analysis.head(3).iterrows(), 1):
                    direction = "📈" if row['Mean_SHAP'] > 0 else "📉"
                    f.write(f"  {i}. {row['Feature']} {direction} {row['Impact_Direction']} (SHAP: {row['Mean_SHAP']:+.4f})\n")
            
            # 按类别汇总各亚型的驱动机制
            f.write(f"\n按类别汇总的驱动机制:\n")
            f.write("-" * 30 + "\n")
            for subtype, analysis in self.driving_force_analysis.items():
                f.write(f"\n亚型{subtype}主要外部驱动机制:\n")
                category_summary = analysis.groupby('Category')['Mean_SHAP'].agg(['mean', 'count']).sort_values('mean', ascending=False)
                for category, (mean_shap, count) in category_summary.iterrows():
                    direction = "正向" if mean_shap > 0 else "负向"
                    f.write(f"  - {category}: {direction}影响 (平均SHAP: {mean_shap:+.4f}, {count}个特征)\n")
        
        self.logger.info(f"   ✅ 修正版模型报告: {performance_file}")
    
    def run_complete_analysis(self):
        """运行完整的修正版驱动力分析"""
        self.logger.info("\n" + "="*70)
        self.logger.info("🎯 开始修正版纯外部驱动因子分析 (XGBoost + SHAP)...")
        self.logger.info("⚠️  重要：完全排除数据泄露，只使用纯外部驱动因子")
        self.logger.info("="*70)
        
        try:
            # 数据准备
            self.load_and_prepare_data()
            self.prepare_external_features()
            
            # 模型训练
            self.train_xgboost_model()
            
            # SHAP分析
            self.compute_shap_values()
            
            # 驱动力分析
            self.analyze_feature_importance()
            self.analyze_driving_forces_by_cluster()
            
            # 可视化
            self.create_comprehensive_visualizations()
            
            # 导出结果
            self.export_comprehensive_results()
            
            self.logger.info("\n" + "="*70)
            self.logger.info("🎉 修正版纯外部驱动因子分析完成！")
            self.logger.info(f"📁 所有结果已保存至: {self.output_dir}")
            
            # 总结分析结果
            accuracy = self.models['xgboost']['accuracy']
            self.logger.info(f"📊 外部因子预测准确率: {accuracy:.4f}")
            
            if accuracy < 0.35:
                self.logger.info("🔍 结论: 外部驱动因子对城市发展亚型预测能力有限")
                self.logger.info("    这表明城市发展亚型更多依赖内在发展模式")
            elif accuracy > 0.5:
                self.logger.info("🔍 结论: 外部驱动因子对城市发展亚型具有较强预测能力")
                self.logger.info("    这表明外部环境是城市发展亚型分化的重要驱动力")
            else:
                self.logger.info("🔍 结论: 外部环境与内在发展模式共同影响城市发展亚型")
            
            self.logger.info("✨ 修正版分析确保了科学性，避免了数据泄露问题")
            self.logger.info("="*70)
            
        except Exception as e:
            self.logger.error(f"\n❌ 分析过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    print("\n" + "="*70)
    print("🚀 修正版纯外部驱动因子XGBoost+SHAP分析")
    print("⚠️  重要修正：完全排除数据泄露，确保分析科学性")
    print("="*70)
    
    # 配置数据路径
    optimized_clustering_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\FastClustering_WithTemporal_20250715_102030\超级大陆_优化聚类结果.csv"
    
    development_data_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\要素提取值_2025.05.21\不透水面统计_添加上了DEM_统计夜光_添加上经纬度信息_海洋距离_统计聚集度_找到增加最多的区间\development_patterns_with_peak_5yr_period.csv"
    
    # 输出目录
    output_dir = rf"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\CorrectedExternalDriver_XGBoost_SHAP_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    print(f"📊 优化聚类结果: {optimized_clustering_path}")
    print(f"📅 年度发展数据: {development_data_path}")
    print(f"💾 输出目录: {output_dir}")
    print()
    
    # 检查输入文件是否存在
    if not os.path.exists(optimized_clustering_path):
        print(f"❌ 错误：优化聚类结果文件不存在")
        print(f"   路径: {optimized_clustering_path}")
        return
    
    if not os.path.exists(development_data_path):
        print(f"❌ 错误：年度发展数据文件不存在")
        print(f"   路径: {development_data_path}")
        return
    
    # 创建分析实例并运行
    try:
        analyzer = CorrectedExternalDriverAnalysis(
            optimized_clustering_path, 
            development_data_path, 
            output_dir
        )
        analyzer.run_complete_analysis()
        
        print("\n🎊 修正版分析完成！请查看输出目录中的结果文件。")
        
    except Exception as e:
        print(f"\n❌ 程序运行出错: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()