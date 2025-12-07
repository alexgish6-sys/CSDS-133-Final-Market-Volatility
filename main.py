import pandas as pd
from src.data_loader import load_stock_data, load_tweet_data
from src.preprocessing import filter_market_hours, merge_tweets_with_market
from src.analysis import run_t_test, run_regression, plot_correlations, analyze_volume

def main():
    print("--- Market Volatility Analysis ---")
    
    # 1. Load Data
    print("\n[1] Loading Data...")
    
    # Check for real files
    import os
    import glob
    
    # Stock Data
    stock_path = 'data/spy_1min_2008_2021_cleaned.csv'
    if not os.path.exists(stock_path):
        # Fallback to generic name or search
        potential_stocks = glob.glob('data/spy*.csv')
        stock_path = potential_stocks[0] if potential_stocks else None
        
    # Tweet Data
    tweet_paths = []
    if os.path.exists('data/Tweets-Obama.csv'):
        tweet_paths.append('data/Tweets-Obama.csv')
    if os.path.exists('data/Tweets-BarackObama.csv'):
        tweet_paths.append('data/Tweets-BarackObama.csv')
        
    # Fallback search
    if not tweet_paths:
        tweet_paths = glob.glob('data/Tweets*.csv')
    
    print(f"    Stock File: {stock_path}")
    print(f"    Tweet Files: {tweet_paths}")
    
    stocks = load_stock_data(filepath=stock_path) 
    tweets = load_tweet_data(filepaths=tweet_paths)
    
    # 2. Preprocessing
    print("\n[2] Preprocessing...")
    stocks_market = filter_market_hours(stocks)
    print(f"    Filtered stock data to market hours: {len(stocks)} -> {len(stocks_market)} rows")
    
    merged_df = merge_tweets_with_market(tweets, stocks_market)
    print(f"    Merged {len(merged_df)} tweet events with market data.")
    
    if len(merged_df) < 5:
        print("    Not enough data to proceed with analysis. (Mock data might be too sparse or real data mismatch)")
        if not stock_path and not tweet_path:
             print("    -> Try adding more mock tweets or providing real data.")
        return

    # Save processed data for Person 2
    output_path = 'data/processed_tweet_market_data.csv'
    merged_df.to_csv(output_path, index=False)
    print(f"    [EXPORT] Saved processed data to {output_path}")

    # 3. Analysis
    print("\n[3] Analysis...")
    
    # T-Test for Volatility
    t_stat, p_val = run_t_test(merged_df, 'pre_volatility', 'post_volatility')
    print(f"    T-Test (Volatility): t-stat={t_stat:.4f}, p-value={p_val:.4f}")
    if p_val < 0.05:
        print("    -> Significant difference in volatility detected!")
    else:
        print("    -> No significant difference in volatility detected.")

    # T-Test for Volume
    t_stat_vol, p_val_vol = analyze_volume(merged_df)
    if t_stat_vol is not None:
        print(f"    T-Test (Volume): t-stat={t_stat_vol:.4f}, p-value={p_val_vol:.4f}")
        
    # Regression
    print("    Running Regression (Volatility Change ~ Sentiment)...")
    model, mse, r2 = run_regression(merged_df, target_col='volatility_change', feature_cols=['sentiment'])
    print(f"    MSE: {mse:.4f}, R2: {r2:.4f}")
    print(f"    Coefficient (Sentiment): {model.coef_[0]:.4f}")
    
    # Correlations
    print("    Generating Correlation Heatmap...")
    cols_to_plot = ['sentiment', 'pre_volatility', 'post_volatility', 'volatility_change', 'return_change', 'volume_change']
    plot_correlations(merged_df, cols_to_plot, filename='correlation_heatmap.png')
    
    print("\n--- Analysis Complete ---")
    print("Check 'correlation_heatmap.png' for visualization.")

if __name__ == "__main__":
    main()
