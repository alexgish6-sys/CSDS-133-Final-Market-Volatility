import pandas as pd
from datetime import timedelta

def filter_market_hours(df, timestamp_col='timestamp'):
    """
    Filters data to only include US market hours (9:30 AM - 4:00 PM ET).
    Handles timezone conversion if possible.
    """
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    
    # Attempt to localize to US/Eastern if tz-naive
    if df[timestamp_col].dt.tz is None:
        # For SPY data, it is typically already in US/Eastern (market time).
        # For Tweets, it is typically UTC.
        # We need a way to distinguish or just assume based on context.
        # Since this function is generic, let's try to infer or default to ET for market data.
        # If the data starts with 9:30, it's likely ET.
        # Let's assume the input to this function is STOCK data, which is usually ET.
        try:
            df[timestamp_col] = df[timestamp_col].dt.tz_localize('US/Eastern')
        except Exception:
            pass 
    else:
        df[timestamp_col] = df[timestamp_col].dt.tz_convert('US/Eastern')

    # Extract time components
    hours = df[timestamp_col].dt.hour
    minutes = df[timestamp_col].dt.minute
    
    # 9:30 AM = 9*60 + 30 = 570 minutes
    # 4:00 PM = 16*60 = 960 minutes
    minutes_of_day = hours * 60 + minutes
    
    mask = (minutes_of_day >= 570) & (minutes_of_day <= 960)
    return df[mask]

def merge_tweets_with_market(tweets, stocks, window_minutes=60):
    """
    Merges tweets with stock data by finding the market window 
    before and after each tweet.
    Optimized using binary search (searchsorted) for performance.
    """
    merged_data = []
    
    # Ensure stocks are sorted by timestamp
    stocks = stocks.sort_values('timestamp').reset_index(drop=True)
    stock_times = stocks['timestamp'].values
    
    # Pre-calculate indices for efficiency
    # We will use searchsorted to find the insertion points for window start/end
    
    from tqdm import tqdm
    
    # Iterate through tweets with progress bar
    for _, tweet in tqdm(tweets.iterrows(), total=len(tweets), desc="Merging Data"):
        tweet_time = tweet['timestamp']
        
        # Ensure tweet_time matches stock timezone
        if stocks['timestamp'].dt.tz is not None:
            if tweet_time.tzinfo is None:
                try:
                    tweet_time = tweet_time.tz_localize('UTC').tz_convert(stocks['timestamp'].dt.tz)
                except:
                    # Fallback if conversion fails, try direct localize
                    tweet_time = tweet_time.tz_localize(stocks['timestamp'].dt.tz)
            else:
                tweet_time = tweet_time.tz_convert(stocks['timestamp'].dt.tz)
        
        # Define windows
        pre_window_start = tweet_time - timedelta(minutes=window_minutes)
        post_window_end = tweet_time + timedelta(minutes=window_minutes)
        
        # Use binary search to find indices
        # searchsorted returns the index where the value would be inserted to maintain order
        # Ensure we search with np.datetime64 to match .values array
        import numpy as np
        
        # Convert to numpy datetime64, ensuring timezone handling is compatible or stripped if values are UTC
        # The stock_times from .values are typically numpy.datetime64[ns] which are UTC-like (naive but absolute)
        # We need to be careful. Let's try converting to the same type.
        
        # Best way: ensure stock_times is DatetimeIndex? No, .values is faster.
        # Just cast the search keys.
        
        t_start = np.datetime64(pre_window_start)
        t_tweet = np.datetime64(tweet_time)
        t_end = np.datetime64(post_window_end)
        
        idx_start = stock_times.searchsorted(t_start)
        idx_tweet = stock_times.searchsorted(t_tweet)
        idx_end = stock_times.searchsorted(t_end)
        
        # Get slices
        # pre_data: [pre_window_start, tweet_time)
        # post_data: (tweet_time, post_window_end]
        
        # Note: idx_tweet points to where tweet_time is or would be. 
        # If exact match, we exclude it from pre, exclude from post?
        # Let's stick to: pre < tweet_time, post > tweet_time
        
        pre_data = stocks.iloc[idx_start:idx_tweet]
        post_data = stocks.iloc[idx_tweet:idx_end]
        
        # Filter strictly if searchsorted included exact boundaries we don't want?
        # searchsorted(side='left') (default) gives first index >= value.
        # So idx_start is first row >= pre_window_start. Correct.
        # idx_tweet is first row >= tweet_time. 
        # So pre_data (idx_start:idx_tweet) is [>= pre_window, < tweet_time). Correct.
        
        # For post_data: we want > tweet_time.
        # If idx_tweet is exact match, we want to start after it.
        # If idx_tweet is not exact match (tweet time not in stock data), it points to next value > tweet_time.
        # So we need to check if we should increment idx_tweet for post_data start.
        
        start_post = idx_tweet
        if start_post < len(stocks) and stocks.iloc[start_post]['timestamp'] <= tweet_time:
             start_post += 1
             
        post_data = stocks.iloc[start_post:idx_end]
        
        if len(pre_data) > 0 and len(post_data) > 0:
            # Calculate metrics
            pre_volatility = pre_data['volatility'].mean()
            post_volatility = post_data['volatility'].mean()
            
            pre_return = pre_data['returns'].mean() 
            post_return = post_data['returns'].mean()
            
            # Volume metrics
            pre_volume = pre_data['volume'].mean() if 'volume' in pre_data.columns else 0
            post_volume = post_data['volume'].mean() if 'volume' in post_data.columns else 0
            
            # Categorize tweet
            text_lower = str(tweet['text']).lower()
            keywords = ['economy', 'jobs', 'stock', 'market', 'trade', 'tariff', 'gdp', 'inflation', 'tax', 'unemployment', 'fed', 'interest rate']
            category = 'Economic' if any(k in text_lower for k in keywords) else 'Other'

            merged_data.append({
                'tweet_id': tweet.name if hasattr(tweet, 'name') else None,
                'tweet_time': tweet_time,
                'sentiment': tweet['sentiment'],
                'category': category,
                'pre_volatility': pre_volatility,
                'post_volatility': post_volatility,
                'volatility_change': post_volatility - pre_volatility,
                'pre_return': pre_return,
                'post_return': post_return,
                'return_change': post_return - pre_return,
                'pre_volume': pre_volume,
                'post_volume': post_volume,
                'volume_change': post_volume - pre_volume,
                'president': tweet['president'] if 'president' in tweet else 'Unknown'
            })
            
    return pd.DataFrame(merged_data)

if __name__ == "__main__":
    # Test preprocessing
    from data_loader import load_stock_data, load_tweet_data
    
    print("Generating data...")
    stocks = load_stock_data()
    tweets = load_tweet_data()
    
    print("Filtering market hours...")
    stocks_market = filter_market_hours(stocks)
    print(f"Stocks rows: {len(stocks)} -> {len(stocks_market)}")
    
    print("Merging data...")
    merged = merge_tweets_with_market(tweets, stocks_market)
    print("Merged Data Head:")
    print(merged.head())
