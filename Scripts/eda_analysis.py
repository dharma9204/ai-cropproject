# Scripts/eda_analysis.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "axes.titlesize": 13})

TARGET = 'yeild'
# New soil-nutrient columns that didn't exist before
NUTRIENT_COLS = ['N', 'P', 'K', 'pH']


def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print(f"[INFO] Loaded: {filepath}  |  Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"[ERROR] File not found: {filepath}")
        return None


def print_summary(df):
    print("\n===== BASIC STATISTICS =====")
    print(df.describe().round(2))
    print("\n--- Skewness ---")
    print(df.select_dtypes(include='number').skew().round(3))
    print("\n--- Nulls ---")
    nulls = df.isnull().sum()
    print(nulls[nulls > 0] if nulls.any() else "No missing values.")
    print("============================\n")


def plot_target_distribution(df, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df[TARGET], kde=True, ax=axes[0], color='steelblue')
    axes[0].set_title(f'Distribution of {TARGET}')
    sns.boxplot(y=df[TARGET], ax=axes[1], color='lightcoral')
    axes[1].set_title(f'Box-plot of {TARGET}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'target_distribution.png'))
    plt.close()
    print("[INFO] Saved: target_distribution.png")


def plot_correlation_heatmap(df, output_dir):
    numeric_df = df.select_dtypes(include='number')
    plt.figure(figsize=(11, 9))
    sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f',
                cmap='coolwarm', linewidths=0.5, square=True)
    plt.title('Correlation Heatmap (includes N, P, K, pH)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()
    print("[INFO] Saved: correlation_heatmap.png")


def plot_nutrient_vs_yield(df, output_dir):
    """Scatter plots of each soil nutrient vs Yield — key for this dataset."""
    available = [c for c in NUTRIENT_COLS if c in df.columns]
    if not available:
        print("[WARN] No nutrient columns found to plot.")
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4))
    if len(available) == 1:
        axes = [axes]

    for ax, col in zip(axes, available):
        ax.scatter(df[col], df[TARGET], alpha=0.3, s=10, color='teal')
        ax.set_xlabel(col)
        ax.set_ylabel(TARGET)
        ax.set_title(f'{col} vs Yield')
        # Add correlation annotation
        corr = df[col].corr(df[TARGET])
        ax.annotate(f'r = {corr:.3f}', xy=(0.05, 0.92),
                    xycoords='axes fraction', fontsize=10,
                    color='darkred', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'nutrients_vs_yield.png'))
    plt.close()
    print("[INFO] Saved: nutrients_vs_yield.png")


def plot_numeric_distributions(df, output_dir):
    numeric_cols = df.select_dtypes(include='number').columns
    for col in numeric_cols:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        sns.histplot(df[col], kde=True, ax=axes[0], color='mediumseagreen')
        axes[0].set_title(f'Distribution of {col}')
        sns.boxplot(y=df[col], ax=axes[1], color='lightsalmon')
        axes[1].set_title(f'Box-plot of {col}')
        plt.tight_layout()
        safe = col.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '').replace('°', '')
        plt.savefig(os.path.join(output_dir, f'{safe}_distribution.png'))
        plt.close()
    print(f"[INFO] Saved distribution plots for {len(numeric_cols)} numeric columns")


def plot_categorical_counts(df, output_dir):
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        plt.figure(figsize=(8, 4))
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, palette='pastel')
        plt.title(f'Value Counts — {col}')
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        safe = col.replace(' ', '_')
        plt.savefig(os.path.join(output_dir, f'{safe}_counts.png'))
        plt.close()
    print(f"[INFO] Saved count plots for {len(cat_cols)} categorical columns")


def plot_yield_by_category(df, output_dir):
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        plt.figure(figsize=(9, 5))
        order = df.groupby(col)[TARGET].median().sort_values(ascending=False).index
        sns.boxplot(data=df, x=col, y=TARGET, order=order, palette='Set2')
        plt.title(f'{TARGET} by {col}')
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        safe = col.replace(' ', '_')
        plt.savefig(os.path.join(output_dir, f'yield_by_{safe}.png'))
        plt.close()
    print(f"[INFO] Saved yield-by-category plots for {len(cat_cols)} columns")


def plot_npk_pairplot(df, output_dir):
    """Pairplot of N, P, K, pH vs yield — unique to this nutrient-rich dataset."""
    cols = [c for c in NUTRIENT_COLS if c in df.columns] + [TARGET]
    if len(cols) < 3:
        return
    sample = df[cols].sample(min(500, len(df)), random_state=42)
    sns.pairplot(sample, diag_kind='kde', plot_kws={'alpha': 0.3})
    plt.suptitle('Soil Nutrients Pair Plot', y=1.02)
    plt.savefig(os.path.join(output_dir, 'nutrient_pairplot.png'))
    plt.close()
    print("[INFO] Saved: nutrient_pairplot.png")


def perform_eda(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print_summary(df)

    print(f"[INFO] Target column: '{TARGET}'\n")

    plot_target_distribution(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    plot_nutrient_vs_yield(df, output_dir)
    plot_numeric_distributions(df, output_dir)

    print(f"\n[INFO] All EDA plots saved to: {output_dir}")


if __name__ == "__main__":
    BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH  = os.path.join(BASE_DIR, 'Data', 'cleaned_data', 'cleaned_data.csv')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'Data', 'eda_results')

    df = load_data(DATA_PATH)
    if df is not None:
        perform_eda(df, OUTPUT_DIR)