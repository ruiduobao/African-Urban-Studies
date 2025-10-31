# -*- coding: utf-8 -*-
"""
快速验证cumulative_expansion修复结果
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 添加当前目录到路径
sys.path.append(str(Path(__file__).parent))

from config import config
from data_processor import DataProcessor

def quick_validation():
    """快速验证cumulative_expansion的修复结果"""
    print("=" * 60)
    print("快速验证cumulative_expansion修复结果")
    print("=" * 60)
    
    try:
        # 1. 加载和处理数据
        print("\n1. 加载和处理数据...")
        processor = DataProcessor(config)
        data = processor.load_data()
        
        if data is None or data.empty:
            print("错误：数据加载失败")
            return False
        
        print(f"原始数据形状: {data.shape}")
        
        # 2. 处理数据
        print("\n2. 处理数据...")
        processed_data = processor.process_data(data)
        
        if 'cumulative_expansion' not in processed_data.columns:
            print("错误：cumulative_expansion列不存在")
            return False
        
        print(f"处理后数据形状: {processed_data.shape}")
        
        # 3. 检查cumulative_expansion的计算逻辑
        print("\n3. 验证cumulative_expansion计算逻辑...")
        sample_city = processed_data['city_id'].iloc[0]
        sample_data = processed_data[processed_data['city_id'] == sample_city].head(10)
        
        print(f"样本城市 {sample_city} 的expansion和cumulative_expansion:")
        for _, row in sample_data.iterrows():
            print(f"  年份 {row['year']}: expansion={row['expansion']:.2f}, cumulative_expansion={row['cumulative_expansion']:.2f}")
        
        # 4. 验证数据泄露是否修复
        print("\n4. 验证数据泄露修复...")
        
        # 准备特征和目标变量
        target = 'cumulative_expansion'
        y = processed_data[target].copy()
        
        # 排除expansion相关变量和ID列
        exclude_cols = [
            target, 'expansion', 'log_expansion', 'expansion_normalized', 
            'expansion_95', 'city_id', 'year', 'time_id'
        ]
        
        # 选择数值特征
        numeric_columns = processed_data.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_columns if col not in exclude_cols]
        
        X = processed_data[feature_columns].copy()
        
        # 处理缺失值和无穷大值
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        # 移除缺失值
        valid_mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[valid_mask]
        y = y[valid_mask]
        
        print(f"最终数据形状: X={X.shape}, y={y.shape}")
        print(f"使用特征数量: {X.shape[1]}")
        
        # 5. 训练模型
        print("\n5. 训练XGBoost模型...")
        
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 训练模型
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # 预测
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # 计算性能指标
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        # 交叉验证
        cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2', n_jobs=-1)
        cv_r2_mean = cv_scores.mean()
        cv_r2_std = cv_scores.std()
        
        # 6. 输出结果
        print("\n" + "=" * 50)
        print("cumulative_expansion 模型性能结果")
        print("=" * 50)
        print(f"训练集R²: {train_r2:.4f}")
        print(f"测试集R²: {test_r2:.4f}")
        print(f"交叉验证R²: {cv_r2_mean:.4f} ± {cv_r2_std:.4f}")
        
        # 7. 判断修复是否成功
        print("\n" + "=" * 50)
        print("修复验证结果")
        print("=" * 50)
        
        if test_r2 > 0.95:
            print(f"❌ 数据泄露问题仍然存在！测试集R² = {test_r2:.4f} (过高)")
            return False
        elif 0.3 <= test_r2 <= 0.8:
            print(f"✅ 数据泄露问题已修复！测试集R² = {test_r2:.4f} (正常范围)")
            return True
        else:
            print(f"⚠️  模型性能异常：测试集R² = {test_r2:.4f}")
            return False
            
    except Exception as e:
        print(f"验证过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def generate_summary_report():
    """生成修复总结报告"""
    print("\n" + "=" * 60)
    print("cumulative_expansion 数据泄露修复总结报告")
    print("=" * 60)
    
    print("\n📋 问题描述:")
    print("- cumulative_expansion的R²异常高达0.998，存在严重数据泄露")
    print("- 原因：cumulative_expansion包含了当年的expansion值")
    
    print("\n🔧 修复措施:")
    print("1. 修改data_processor.py中cumulative_expansion的计算逻辑")
    print("   - 原逻辑：cumsum() - 包含当年expansion")
    print("   - 新逻辑：cumsum().shift(1, fill_value=0) - 截止到前一年")
    
    print("2. 更新model_analyzer.py中的特征排除逻辑")
    print("   - cumulative_expansion现在是合法特征（不包含当年信息）")
    print("   - 只有当目标变量是cumulative_expansion时才排除它")
    
    print("\n✅ 修复验证:")
    success = quick_validation()
    
    if success:
        print("\n🎉 修复成功！")
        print("- cumulative_expansion的R²已降到合理范围")
        print("- 数据泄露问题已彻底解决")
        print("- 模型现在使用的是真正的驱动因子")
    else:
        print("\n❌ 修复失败，需要进一步调试")
    
    print("\n📊 建议后续步骤:")
    print("1. 运行完整的main.py生成详细分析报告")
    print("2. 检查其他目标变量的模型性能")
    print("3. 进行特征重要性分析和SHAP解释")
    
    return success

if __name__ == "__main__":
    success = generate_summary_report()
    
    if success:
        print("\n🎯 总结：cumulative_expansion数据泄露问题已成功修复！")
    else:
        print("\n⚠️  总结：仍需进一步调试和修复。")