"""
LightGBMモデルによるローン返済予測
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """データの読み込み"""
    print("データを読み込んでいます...")
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')
    print(f"学習データ: {train.shape}, テストデータ: {test.shape}")
    return train, test

def preprocess_data(train, test):
    """データの前処理"""
    print("\n前処理を実行しています...")
    
    # ターゲット変数の分離
    y_train = train['loan_paid_back'].values
    
    # idとターゲットを除外
    X_train = train.drop(['id', 'loan_paid_back'], axis=1)
    X_test = test.drop(['id'], axis=1)
    
    # カテゴリ変数のリスト
    categorical_cols = ['gender', 'marital_status', 'education_level', 
                       'employment_status', 'loan_purpose', 'grade_subgrade']
    
    # Label Encoding
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        # 学習データとテストデータを結合してエンコーディング
        combined = pd.concat([X_train[col], X_test[col]], axis=0)
        le.fit(combined)
        X_train[col] = le.transform(X_train[col])
        X_test[col] = le.transform(X_test[col])
        label_encoders[col] = le
    
    print(f"前処理完了。特徴量数: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, test['id']

def train_lgbm_model(X_train, y_train, X_test, test_ids):
    """LightGBMモデルの学習と予測"""
    print("\nLightGBMモデルを学習しています...")
    
    # LightGBMのパラメータ設定
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42,
        'force_col_wise': True
    }
    
    # カテゴリ変数のインデックス
    categorical_features = ['gender', 'marital_status', 'education_level', 
                           'employment_status', 'loan_purpose', 'grade_subgrade']
    categorical_indices = [X_train.columns.get_loc(col) for col in categorical_features]
    
    # クロスバリデーション
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    oof_predictions = np.zeros(len(X_train))
    test_predictions = np.zeros(len(X_test))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        print(f"\nFold {fold + 1}/{n_folds}...")
        
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        # LightGBMデータセットの作成
        train_data = lgb.Dataset(X_tr, label=y_tr, categorical_feature=categorical_indices)
        val_data = lgb.Dataset(X_val, label=y_val, categorical_feature=categorical_indices, reference=train_data)
        
        # モデルの学習
        model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'eval'],
            num_boost_round=1000,
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=100)
            ]
        )
        
        # OOF予測
        oof_predictions[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
        
        # テストデータの予測
        test_pred = model.predict(X_test, num_iteration=model.best_iteration)
        test_predictions += test_pred / n_folds
        
        # 特徴量重要度の表示（最初のfoldのみ）
        if fold == 0:
            print("\n特徴量重要度 (Top 10):")
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.feature_importance(importance_type='gain')
            }).sort_values('importance', ascending=False)
            print(feature_importance.head(10))
    
    # OOF AUCの計算
    from sklearn.metrics import roc_auc_score
    oof_auc = roc_auc_score(y_train, oof_predictions)
    print(f"\nOOF AUC Score: {oof_auc:.6f}")
    
    return test_predictions

def create_submission(test_ids, predictions, filename='submission.csv'):
    """提出用ファイルの作成"""
    print(f"\n提出用ファイルを作成しています: {filename}")
    
    submission = pd.DataFrame({
        'id': test_ids,
        'loan_paid_back': predictions
    })
    
    submission.to_csv(filename, index=False)
    print(f"提出ファイルを保存しました: {filename}")
    print(f"\n提出ファイルの統計:")
    print(f"  行数: {len(submission):,}")
    print(f"  予測確率の範囲: [{submission['loan_paid_back'].min():.6f}, {submission['loan_paid_back'].max():.6f}]")
    print(f"  予測確率の平均: {submission['loan_paid_back'].mean():.6f}")
    print(f"\n提出ファイルの最初の5行:")
    print(submission.head())
    
    return submission

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("LightGBMモデルによるローン返済予測")
    print("=" * 80)
    
    # データ読み込み
    train, test = load_data()
    
    # 前処理
    X_train, X_test, y_train, test_ids = preprocess_data(train, test)
    
    # モデル学習と予測
    predictions = train_lgbm_model(X_train, y_train, X_test, test_ids)
    
    # 提出ファイルの作成
    submission = create_submission(test_ids, predictions)
    
    print("\n" + "=" * 80)
    print("完了！")
    print("=" * 80)

if __name__ == "__main__":
    main()
