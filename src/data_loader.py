import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_mock_stock_data(start_date='2020-01-01', end_date='2020-01-31', freq='1min'):
    """Generates mock 1-minute stock data for SPY."""
    dates = pd.date_range(start=start_date, end=end_date, freq=freq)
    n = len(dates)
    
    # Simulate random walk for price
    price = 300 + np.cumsum(np.random.randn(n))
    volume = np.random.randint(1000, 100000, n)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'price': price,
        'volume': volume
    })
    
    # Calculate volatility (rolling std dev of returns)
    df['returns'] = df['price'].pct_change()
    df['volatility'] = df['returns'].rolling(window=60).std() # 1 hour rolling volatility
    
    return df.dropna()

def generate_mock_tweet_data(start_date='2020-01-01', end_date='2020-01-31', num_tweets=50):
    """Generates mock presidential tweets."""
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    
    random_dates = [start + (end - start) * np.random.rand() for _ in range(num_tweets)]
    
    df = pd.DataFrame({
        'timestamp': sorted(random_dates),
        'text': [f"Mock tweet content {i}" for i in range(num_tweets)],
        'sentiment': np.random.uniform(-1, 1, num_tweets), # -1 to 1 sentiment score
        'retweets': np.random.randint(0, 10000, num_tweets)
    })
    
    return df

def load_stock_data(filepath=None, use_yfinance=False, ticker='SPY', start='2016-01-01', end='2021-01-01'):
    """
    Loads stock data from CSV, yfinance, or generates mock data.
    Specifically handles 'spy_1min_2008_2021_cleaned.csv'.
    """
    if filepath:
        try:
            print(f"Loading stock data from {filepath}...")
            df = pd.read_csv(filepath)
            # Standardize column names
            df.columns = [c.lower() for c in df.columns]
            
            # Rename common variations to 'timestamp'
            if 'date' in df.columns:
                df.rename(columns={'date': 'timestamp'}, inplace=True)
            if 'datetime' in df.columns:
                df.rename(columns={'datetime': 'timestamp'}, inplace=True)
                
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Calculate returns and volatility if not present
            if 'returns' not in df.columns and 'close' in df.columns:
                df['returns'] = df['close'].pct_change()
            if 'volatility' not in df.columns and 'returns' in df.columns:
                df['volatility'] = df['returns'].rolling(window=60).std()
                
            return df.dropna()
        except Exception as e:
            print(f"Error loading stock CSV: {e}")
            
    if use_yfinance:
        try:
            import yfinance as yf
            print(f"Downloading {ticker} data from yfinance...")
            df = yf.download(ticker, start=start, end=end, interval="1h") 
            df.reset_index(inplace=True)
            df.columns = [c.lower() for c in df.columns]
            df.rename(columns={'date': 'timestamp', 'datetime': 'timestamp'}, inplace=True)
            
            df['returns'] = df['close'].pct_change()
            df['volatility'] = df['returns'].rolling(window=5).std() 
            return df.dropna()
        except ImportError:
            print("yfinance not installed. Install with `pip install yfinance`.")
        except Exception as e:
            print(f"Error downloading from yfinance: {e}")

    print("Generating mock stock data...")
    return generate_mock_stock_data()

def load_tweet_data(filepaths=None):
    """
    Loads tweet data from a list of CSV paths or generates mock data.
    Handles 'Tweets-Obama.csv' (mixed) and 'Tweets-BarackObama.csv'.
    """
    if filepaths:
        dfs = []
        for filepath in filepaths:
            try:
                print(f"Loading tweet data from {filepath}...")
                df = pd.read_csv(filepath)
                
                # Normalize columns
                cols = df.columns
                
                # Schema 1: Tweets-Obama.csv (id,text,isRetweet,isDeleted,device,favorites,retweets,date,isFlagged)
                if 'isRetweet' in cols and 'date' in cols:
                    # Filter retweets
                    df = df[df['isRetweet'] == 'f'].copy()
                    df = df[['date', 'text', 'retweets']].copy()
                    df.rename(columns={'date': 'timestamp'}, inplace=True)
                    
                # Schema 2: Tweets-BarackObama.csv (Date,Username,Tweet-text,Tweet Link,Retweets,Likes,TweetImageUrl,Image)
                elif 'Date' in cols and 'Tweet-text' in cols:
                    df = df[['Date', 'Tweet-text', 'Retweets']].copy()
                    df.rename(columns={'Date': 'timestamp', 'Tweet-text': 'text', 'Retweets': 'retweets'}, inplace=True)
                    # Parse custom date format: 2019/04/10_17:08
                    df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y/%m/%d_%H:%M', errors='coerce')
                
                # Standardize timestamp
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                # Assign President based on date
                # Obama: < Jan 20, 2017
                # Trump: >= Jan 20, 2017
                # Note: Tweets-Obama.csv has mixed data, so we rely on date.
                # Tweets-BarackObama.csv is explicitly Obama, but date check works for both.
                
                dfs.append(df)
            except Exception as e:
                print(f"Error loading tweet CSV {filepath}: {e}")
        
        if dfs:
            full_df = pd.concat(dfs, ignore_index=True)
            full_df.dropna(subset=['timestamp'], inplace=True)
            full_df.sort_values('timestamp', inplace=True)
            
            # Determine president
            # Inauguration: 2017-01-20
            cutoff = pd.Timestamp('2017-01-20')
            full_df['president'] = full_df['timestamp'].apply(lambda x: 'Trump' if x >= cutoff else 'Obama')
            
            # Ensure sentiment
            if 'sentiment' not in full_df.columns:
                try:
                    from textblob import TextBlob
                    from tqdm import tqdm
                    tqdm.pandas(desc="Calculating Sentiment")
                    print("Calculating sentiment using TextBlob (this may take a while)...")
                    full_df['sentiment'] = full_df['text'].progress_apply(lambda x: TextBlob(str(x)).sentiment.polarity)
                except ImportError:
                    print("TextBlob or tqdm not installed. Assigning random sentiment.")
                    full_df['sentiment'] = np.random.uniform(-1, 1, len(full_df))
            
            return full_df

    print("Generating mock tweet data...")
    return generate_mock_tweet_data()

if __name__ == "__main__":
    # Test the mock generation
    stocks = load_stock_data()
    tweets = load_tweet_data()
    print("Stock Data Head:")
    print(stocks.head())
    print("\nTweet Data Head:")
    print(tweets.head())
