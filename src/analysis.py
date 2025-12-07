import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

def run_t_test(df, col_pre, col_post):
    """
    Performs a paired T-test to check if there is a significant difference
    between pre-tweet and post-tweet metrics.
    """
    t_stat, p_val = stats.ttest_rel(df[col_pre], df[col_post])
    return t_stat, p_val

def run_regression(df, target_col='volatility_change', feature_cols=['sentiment']):
    """
    Runs a simple linear regression to predict the change in a market metric
    based on tweet features.
    """
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, mse, r2

def plot_correlations(df, cols, filename='correlation_heatmap.png'):
    """
    Generates a heatmap of correlations between specified columns.
    """
    # Filter cols that exist
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return
        
    corr = df[cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Correlation heatmap saved to {filename}")
    plt.close()

def plot_regression(y_test, y_pred, filename='regression_plot.png'):
    """Plots actual vs predicted values."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Regression: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Regression plot saved to {filename}")
    plt.close()

def analyze_volume(df):
    """
    Analyzes volume changes if volume data is available.
    """
    if 'pre_volume' in df.columns and 'post_volume' in df.columns:
        t_stat, p_val = run_t_test(df, 'pre_volume', 'post_volume')
        return t_stat, p_val
    return None, None

if __name__ == "__main__":
    # Mock usage
    # Create some dummy merged data if running standalone
    pass
