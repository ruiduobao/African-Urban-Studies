# -*- coding: utf-8 -*-
"""
最终测试cumulative_expansion的模型性能
验证数据泄露问题是否已解决
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入配置和数据处理模块
from config import config
from data_processor import DataProcessor

def test_cumulative_expansion_performance():
    """测试cumulative_expansion的模型性能"""
    print("开始测试cumulative_expansion模型性能...")
    
    # 初始化数据处理器
    data_processor = DataProcessor(config)
    
    # 加载数据
    print("加载数据...")
    data = data_processor.load_data()
    
    if data is None or data.empty:
        print("错误：数据加载失败")
        return
    
    print(f"原始数据形状: {data.shape}")
    
    # 数据预处理
    print("数据预处理...")
    processed_data = data_processor.process_data(data)
    
    if processed_data is None or processed_data.empty:
        print("错误：数据预处理失败")
        return
    
    print(f"预处理后数据形状: {processed_data.shape}")
    
    # 检查cumulative_expansion列是否存在
    if 'cumulative_expansion' not in processed_data.columns:
        print("错误：cumulative_expansion列不存在")
        print("可用列：", [col for col in processed_data.columns if 'expansion' in col.lower()])
        return
    
    # 检查cumulative_expansion的基本统计信息
    cumulative_expansion = processed_data['cumulative_expansion'].dropna()
    print(f"\ncumulative_expansion统计信息:")
    print(f"样本数: {len(cumulative_expansion)}")
    print(f"最小值: {cumulative_expansion.min():.4f}")
    print(f"最大值: {cumulative_expansion.max():.4f}")
    print(f"平均值: {cumulative_expansion.mean():.4f}")
    print(f"标准差: {cumulative_expansion.std():.4f}")
    
    # 准备特征和目标变量
    target = 'cumulative_expansion'
    
    # 排除所有expansion相关变量和ID列
    exclude_cols = [
        target, 'City_ID', 'city_id', 'Year', 'year', 'fid_1', 'ORIG_FID', 'old_fid',
        'expansion', 'log_expansion', 'expansion_normalized', 'expansion_95',
        'expansion_95_percentile', 'standardized_expansion'
    ]
    
    # 还要排除任何包含expansion的列
    expansion_cols = [col for col in processed_data.columns if 'expansion' in col.lower()]
    exclude_cols.extend(expansion_cols)
    exclude_cols = list(set(exclude_cols))  # 去重
    
    # 获取特征列
    feature_cols = [col for col in processed_data.columns 
                   if col not in exclude_cols and 
                   processed_data[col].dtype in ['int64', 'float64']]
    
    print(f"\n排除的列: {exclude_cols}")
    print(f"使用的特征数量: {len(feature_cols)}")
    print(f"前10个特征: {feature_cols[:10]}")
    
    # 准备数据
    valid_data = processed_data.dropna(subset=[target])
    X = valid_data[feature_cols]
    y = valid_data[target]
    
    # 进一步清理数据
    X = X.fillna(0)  # 填充缺失值
    
    print(f"\n最终数据形状: X={X.shape}, y={y.shape}")
    
    if len(X) == 0 or len(y) == 0:
        print("错误：没有有效数据")
        return
    
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 训练XGBoost模型
    print("\n训练XGBoost模型...")
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # 预测
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # 计算性能指标
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # 交叉验证
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    cv_r2_mean = cv_scores.mean()
    cv_r2_std = cv_scores.std()
    
    # 输出结果
    print(f"\n=== cumulative_expansion 模型性能结果 ===")
    print(f"训练集R²: {train_r2:.4f}")
    print(f"测试集R²: {test_r2:.4f}")
    print(f"训练集RMSE: {train_rmse:.4f}")
    print(f"测试集RMSE: {test_rmse:.4f}")
    print(f"交叉验证R²: {cv_r2_mean:.4f} ± {cv_r2_std:.4f}")
    
    # 判断是否存在数据泄露
    if test_r2 > 0.95:
        print(f"\n⚠️  警告：测试集R²过高 ({test_r2:.4f})，可能存在数据泄露！")
        print("建议检查特征选择和数据预处理逻辑。")
        
        # 显示最重要的特征
        feature_importance = model.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        print("\n前10个最重要特征:")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            print(f"  {i}. {row['feature']}: {row['importance']:.4f}")
        
        return False
    elif test_r2 < 0.3:
        print(f"\n⚠️  警告：测试集R²过低 ({test_r2:.4f})，模型性能较差。")
        return False
    else:
        print(f"\n✅ 模型性能正常：测试集R² = {test_r2:.4f}，在合理范围内。")
        return True

if __name__ == "__main__":
    success = test_cumulative_expansion_performance()
    
    if success:
        print("\n🎉 cumulative_expansion模型测试通过！数据泄露问题已解决。")
    else:
        print("\n❌ cumulative_expansion模型仍存在问题，需要进一步调试。")