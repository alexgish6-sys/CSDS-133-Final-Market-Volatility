# Market Volatility in 280 Characters

## Overview
This project analyzes the impact of U.S. Presidential tweets (Obama and Trump, 2012-2020) on the S&P 500 (SPY) market volatility and returns. It investigates whether presidential social media activity correlates with immediate market fluctuations.

#Note for Prof. Orhan: This GitHub Repository does not include the raw CSVs for the S&p 500 data and tweet data as they were too large to upload. It does however include the cleaned and proccessed CSV (proccessed_tweet_market_data)
## Key Features
*   **Data Ingestion**: Loads real intraday stock data (1-minute intervals) and historical tweet archives.
*   **Sentiment Analysis**: Uses `TextBlob` to calculate the sentiment polarity (positive/negative) of each tweet.
*   **Market Impact Analysis**:
    *   Calculates market volatility and returns in the 60 minutes before and after each tweet.
    *   Performs **T-tests** to verify if volatility significantly changes after tweets.
    *   Runs **Linear Regression** to model the relationship between tweet sentiment and market reaction.
    *   Analyzes **Trading Volume** changes.
*   **Visualization**: Generates a correlation heatmap (`correlation_heatmap.png`) to visualize relationships between variables.

## How to Run
1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    python -m textblob.download_corpora
    ```
    ```
2.  **Run Analysis**:
    *   **Option A: Terminal (Quickest)**
        ```bash
        python main.py
        ```
    *   **Option B: Jupyter Notebook (Interactive)**
        1.  Start Jupyter: `jupyter notebook`
        2.  Open `notebooks/analysis_start.ipynb`
        3.  Run the cells to load and explore the data.
    *   **Option C: IDE (VS Code / PyCharm)**
        1.  Open the *folder* `glacial-blazar` (or the extracted zip folder) as your project root.
        2.  Open `main.py` and click the "Run" button.

    *Note: The analysis processes large datasets and may take a few minutes.*

## Project Structure
*   `data/`: Contains CSV files for tweets and stock data.
*   `src/`: Source code for data loading, preprocessing, and analysis.
*   `main.py`: Entry point for the application.


