"""
ローン返済予測のExploratory Data Analysis (EDA)

基本分析1-5を実行します。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# グラフのスタイル設定
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['font.family'] = 'DejaVu Sans'

def load_data():
    """データの読み込み"""
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')
    return train, test

def basic_info(train, test):
    """1. データの基本情報"""
    print("=" * 80)
    print("1. データの基本情報")
    print("=" * 80)
    
    print(f"\n【学習データ】")
    print(f"  行数: {train.shape[0]:,}")
    print(f"  列数: {train.shape[1]}")
    
    print(f"\n【テストデータ】")
    print(f"  行数: {test.shape[0]:,}")
    print(f"  列数: {test.shape[1]}")
    
    print(f"\n【列名】")
    print(f"  学習: {', '.join(train.columns.tolist())}")
    print(f"  テスト: {', '.join(test.columns.tolist())}")
    
    print(f"\n【各列のデータ型】")
    print(train.dtypes)
    
    print(f"\n【欠損値】")
    missing_train = train.isnull().sum()
    missing_test = test.isnull().sum()
    missing_df = pd.DataFrame({
        'Train_Missing': missing_train,
        'Test_Missing': missing_test
    })
    print(missing_df[missing_df['Train_Missing'] > 0])
    
    print(f"\n【重複行】")
    print(f"  学習データの重複: {train.duplicated().sum()}")
    print(f"  テストデータの重複: {test.duplicated().sum()}")

def target_distribution(train):
    """2. ターゲット変数の分布"""
    print("\n" + "=" * 80)
    print("2. ターゲット変数の分布")
    print("=" * 80)
    
    target_counts = train['loan_paid_back'].value_counts()
    target_props = train['loan_paid_back'].value_counts(normalize=True)
    
    print(f"\n【返済状況】")
    print(f"  返済あり (1): {target_counts[1]:,} ({target_props[1]*100:.2f}%)")
    print(f"  返済なし (0): {target_counts[0]:,} ({target_props[0]*100:.2f}%)")
    
    # 可視化
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    colors = ['#ff6b6b', '#4ecdc4']
    bars = plt.bar(['No (0)', 'Yes (1)'], target_counts.values, color=colors)
    plt.title('Target Distribution (Count)', fontsize=14, fontweight='bold')
    plt.xlabel('Loan Paid Back', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    # 値を棒の上に表示
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=11)
    
    plt.subplot(1, 2, 2)
    bars = plt.bar(['No (0)', 'Yes (1)'], target_props.values * 100, color=colors)
    plt.title('Target Distribution (Proportion)', fontsize=14, fontweight='bold')
    plt.xlabel('Loan Paid Back', fontsize=12)
    plt.ylabel('Proportion (%)', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    # 値を棒の上に表示
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('1_target_distribution.png', dpi=300, bbox_inches='tight')
    print("\n  [OK] グラフを '1_target_distribution.png' に保存しました")
    plt.close()

def numerical_analysis(train):
    """3. 数値変数の統計的分析"""
    print("\n" + "=" * 80)
    print("3. 数値変数の統計的分析")
    print("=" * 80)
    
    numerical_cols = [
        'annual_income', 'debt_to_income_ratio', 'credit_score', 
        'loan_amount', 'interest_rate'
    ]
    
    print("\n【基本統計量】")
    print(train[numerical_cols].describe())
    
    print("\n【ターゲット別の統計】")
    print(train.groupby('loan_paid_back')[numerical_cols].mean())
    
    # ヒストグラム
    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    axes = axes.flatten()
    
    for idx, col in enumerate(numerical_cols):
        ax = axes[idx]
        
        # 返済済みと未返済で色分け
        train[train['loan_paid_back'] == 1][col].hist(
            bins=50, alpha=0.7, label='Paid (1)', color='#4ecdc4', ax=ax
        )
        train[train['loan_paid_back'] == 0][col].hist(
            bins=50, alpha=0.7, label='Not Paid (0)', color='#ff6b6b', ax=ax
        )
        
        ax.set_title(f'{col}', fontsize=12, fontweight='bold')
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    
    # 最後のサブプロットを削除
    axes[5].remove()
    
    plt.tight_layout()
    plt.savefig('2_numerical_distributions.png', dpi=300, bbox_inches='tight')
    print("\n  [OK] グラフを '2_numerical_distributions.png' に保存しました")
    plt.close()
    
    # ボックスプロット
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, col in enumerate(numerical_cols):
        ax = axes[idx]
        box_plot = sns.boxplot(data=train, x='loan_paid_back', y=col, ax=ax)
        ax.set_title(f'{col} by Target', fontsize=12, fontweight='bold')
        ax.set_xlabel('Loan Paid Back', fontsize=10)
        ax.set_ylabel(col, fontsize=10)
        ax.set_xticklabels(['No (0)', 'Yes (1)'])
        ax.grid(alpha=0.3)
    
    axes[5].remove()
    plt.tight_layout()
    plt.savefig('3_numerical_boxplots.png', dpi=300, bbox_inches='tight')
    print("  [OK] グラフを '3_numerical_boxplots.png' に保存しました")
    plt.close()
    
    # 外れ値の分析（IQR法）
    print("\n【外れ値の数（IQR法）】")
    print("  計算方法: Q1 - 1.5*IQR 以下、または Q3 + 1.5*IQR 以上")
    for col in numerical_cols:
        Q1 = train[col].quantile(0.25)
        Q3 = train[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = train[(train[col] < lower_bound) | (train[col] > upper_bound)]
        print(f"  {col}: {len(outliers):,} ({len(outliers)/len(train)*100:.2f}%)")
        print(f"    範囲: [{lower_bound:.2f}, {upper_bound:.2f}]")

def categorical_analysis(train):
    """4. カテゴリ変数の分析"""
    print("\n" + "=" * 80)
    print("4. カテゴリ変数の分析")
    print("=" * 80)
    
    categorical_cols = [
        'gender', 'marital_status', 'education_level', 
        'employment_status', 'loan_purpose', 'grade_subgrade'
    ]
    
    # 各カテゴリ変数の分析
    for col in categorical_cols:
        print(f"\n【{col}】")
        counts = train[col].value_counts()
        print(f"  ユニーク数: {counts.size}")
        print(f"  分布:")
        for cat, count in counts.items():
            print(f"    {cat}: {count:,} ({count/len(train)*100:.2f}%)")
        
        # ターゲット別の分布
        crosstab = pd.crosstab(train[col], train['loan_paid_back'], normalize='index')
        print(f"\n  ターゲット別の返済率:")
        for category in counts.index:
            if category in crosstab.index:
                paid_rate = crosstab.loc[category, 1.0] * 100
                print(f"    {category}: {paid_rate:.2f}%")
    
    # 可視化: 返済率
    fig, axes = plt.subplots(3, 2, figsize=(18, 22))
    axes = axes.flatten()
    
    for idx, col in enumerate(categorical_cols):
        ax = axes[idx]
        
        # 返済率の計算
        paid_rate = train.groupby(col)['loan_paid_back'].mean() * 100
        paid_rate = paid_rate.sort_values(ascending=False)
        
        # 棒グラフ
        colors_list = plt.cm.RdYlGn(paid_rate.values / 100)
        bars = ax.bar(range(len(paid_rate)), paid_rate.values, color=colors_list)
        ax.set_title(f'{col} - Paid Back Rate', fontsize=12, fontweight='bold')
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel('Paid Back Rate (%)', fontsize=10)
        ax.set_xticks(range(len(paid_rate)))
        ax.set_xticklabels(paid_rate.index, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # 値を棒の上に表示
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('4_categorical_paid_rates.png', dpi=300, bbox_inches='tight')
    print("\n  [OK] グラフを '4_categorical_paid_rates.png' に保存しました")
    plt.close()

def correlation_analysis(train):
    """5. 相関分析"""
    print("\n" + "=" * 80)
    print("5. 相関分析")
    print("=" * 80)
    
    numerical_cols = [
        'annual_income', 'debt_to_income_ratio', 'credit_score', 
        'loan_amount', 'interest_rate', 'loan_paid_back'
    ]
    
    corr_matrix = train[numerical_cols].corr()
    
    print("\n【相関行列】")
    print(corr_matrix)
    
    # ヒートマップ
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1)
    plt.title('Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('5_correlation_matrix.png', dpi=300, bbox_inches='tight')
    print("\n  [OK] グラフを '5_correlation_matrix.png' に保存しました")
    plt.close()
    
    # ターゲットとの相関
    print("\n【ターゲット変数との相関（絶対値でソート）】")
    target_corr = corr_matrix['loan_paid_back'].drop('loan_paid_back').sort_values(key=abs, ascending=False)
    for feature, corr in target_corr.items():
        direction = "正の相関" if corr > 0 else "負の相関"
        print(f"  {feature}: {corr:.4f} ({direction})")

def overall_correlation_heatmap(train):
    """6. 全体の相関ヒートマップ"""
    print("\n" + "=" * 80)
    print("6. 全体の相関ヒートマップ")
    print("=" * 80)
    
    # 数値変数のみを対象
    numerical_cols = [
        'annual_income', 'debt_to_income_ratio', 'credit_score', 
        'loan_amount', 'interest_rate', 'loan_paid_back'
    ]
    
    # 相関行列の計算
    corr_matrix = train[numerical_cols].corr()
    
    # ヒートマップ（マスクなし、全要素表示）
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, 
                vmin=-1, vmax=1, cbar_kws={"shrink": 0.8})
    plt.title('Overall Correlation Heatmap - All Numerical Variables', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('6_overall_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("\n  [OK] グラフを '6_overall_correlation_heatmap.png' に保存しました")
    plt.close()
    
    print("\n【相関行列（全体）】")
    print(corr_matrix)

def summary_insights(train):
    """分析のまとめ"""
    print("\n" + "=" * 80)
    print("主な洞察のまとめ")
    print("=" * 80)
    
    insights = []
    
    # ターゲットの分布
    target_rate = train['loan_paid_back'].mean() * 100
    insights.append(f"[INFO] 全体の返済率: {target_rate:.2f}%")
    
    # 高リスクカテゴリ
    risk_groups = train.groupby('grade_subgrade')['loan_paid_back'].mean()
    low_risk = risk_groups.nlargest(3)
    high_risk = risk_groups.nsmallest(3)
    
    insights.append(f"\n[INFO] 返済率が高いグループ（Top 3）:")
    for group, rate in low_risk.items():
        insights.append(f"    - {group}: {rate*100:.2f}%")
    
    insights.append(f"\n[INFO] 返済率が低いグループ（Bottom 3）:")
    for group, rate in high_risk.items():
        insights.append(f"    - {group}: {rate*100:.2f}%")
    
    # 雇用状況
    employment = train.groupby('employment_status')['loan_paid_back'].mean()
    insights.append(f"\n[INFO] 雇用状況別返済率:")
    for emp, rate in employment.items():
        insights.append(f"    - {emp}: {rate*100:.2f}%")
    
    # 相関
    corr_matrix = train[['annual_income', 'debt_to_income_ratio', 'credit_score', 
                        'loan_amount', 'interest_rate', 'loan_paid_back']].corr()
    target_corr = corr_matrix['loan_paid_back'].drop('loan_paid_back').sort_values(key=abs, ascending=False)
    insights.append(f"\n[INFO] ターゲットとの相関（Top 3）:")
    for feat, corr in target_corr.head(3).items():
        insights.append(f"    - {feat}: {corr:.4f}")
    
    print("\n" + "\n".join(insights))
    
    print("\n" + "=" * 80)
    print("EDA完了！")
    print("=" * 80)

def main():
    """メイン実行関数"""
    print("\n" + "=" * 80)
    print("ローン返済予測 - Exploratory Data Analysis (EDA)")
    print("基本分析 1-6 を実行します")
    print("=" * 80)
    
    # データ読み込み
    train, test = load_data()
    
    # 各分析の実行
    basic_info(train, test)
    target_distribution(train)
    numerical_analysis(train)
    categorical_analysis(train)
    correlation_analysis(train)
    overall_correlation_heatmap(train)
    summary_insights(train)
    
    print("\nすべてのグラフが生成されました。次のステップ:")
    print("  1. 生成されたグラフを確認")
    print("  2. 特徴量エンジニアリングを実施")
    print("  3. モデル学習を開始")

if __name__ == "__main__":
    main()
