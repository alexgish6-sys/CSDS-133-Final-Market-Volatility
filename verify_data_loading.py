import pandas as pd
from src.data_loader import load_stock_data, load_tweet_data
from src.preprocessing import filter_market_hours, merge_tweets_with_market
import os
import glob

def verify():
    print("--- Verification Run ---")
    
    # 1. Load Data (Sample)
    print("\n[1] Loading Data...")
    
    # Stock Data
    stock_path = 'data/spy_1min_2008_2021_cleaned.csv'
    if not os.path.exists(stock_path):
        print(f"Stock file not found: {stock_path}")
        return
        
    print(f"Loading stock data from {stock_path} (first 10000 rows)...")
    # Load only first 10000 rows for speed
    stocks = pd.read_csv(stock_path, nrows=10000)
    # Apply same logic as data_loader but manually for the sample
    stocks.columns = [c.lower() for c in stocks.columns]
    if 'date' in stocks.columns:
        stocks.rename(columns={'date': 'timestamp'}, inplace=True)
    stocks['timestamp'] = pd.to_datetime(stocks['timestamp'])
    stocks['returns'] = stocks['close'].pct_change()
    stocks['volatility'] = stocks['returns'].rolling(window=60).std()
    stocks = stocks.dropna()
    print(f"Loaded {len(stocks)} stock rows.")

    # Tweet Data
    tweet_paths = []
    if os.path.exists('data/Tweets-Obama.csv'):
        tweet_paths.append('data/Tweets-Obama.csv')
    if os.path.exists('data/Tweets-BarackObama.csv'):
        tweet_paths.append('data/Tweets-BarackObama.csv')
    
    if not tweet_paths:
        print("No tweet files found.")
        return

    print(f"Loading tweet data from {tweet_paths}...")
    tweets = load_tweet_data(filepaths=tweet_paths)
    # Sample tweets to avoid long sentiment calc if it wasn't cached/fast
    tweets = tweets.head(100) 
    print(f"Loaded {len(tweets)} tweets (sampled).")
    
    # 2. Preprocessing
    print("\n[2] Preprocessing...")
    
    # Force overlap for verification purposes
    if len(tweets) > 0:
        print("    Generating mock stock data around first tweet to force merge...")
        first_tweet_time = tweets.iloc[0]['timestamp']
        # Create 120 minutes of data around the tweet
        times = [first_tweet_time + pd.Timedelta(minutes=i) for i in range(-60, 61)]
        stocks_market = pd.DataFrame({
            'timestamp': times,
            'open': 100, 'high': 101, 'low': 99, 'close': 100, 'volume': 1000,
            'returns': 0.0, 'volatility': 0.01
        })
        # Ensure timezone match
        if first_tweet_time.tzinfo:
             stocks_market['timestamp'] = stocks_market['timestamp'].dt.tz_convert(first_tweet_time.tzinfo)
    else:
        stocks_market = filter_market_hours(stocks)
        print(f"    Filtered stock data to market hours: {len(stocks)} -> {len(stocks_market)} rows")
    
    # Merge
    # Note: Timestamps might not overlap if we only took first 10000 stock rows (2008) and tweets are 2012+
    # So this merge might yield 0 events, but it verifies the code runs.
    # To get a match, we'd need to read the *end* of the stock file or random sample.
    # But for code verification, ensuring no crash is good enough.
    
    merged_df = merge_tweets_with_market(tweets, stocks_market)
    print(f"    Merged data: {len(merged_df)} events found")
    
    if len(merged_df) > 0:
        print(f"    Columns: {merged_df.columns.tolist()}")
        if 'category' in merged_df.columns:
            print(f"    Categories found: {merged_df['category'].unique()}")
        else:
            print("    [ERROR] 'category' column missing!")
    
    print("\nVerification Complete.")

if __name__ == "__main__":
    verify()
