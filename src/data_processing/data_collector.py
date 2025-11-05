"""
Data Collection and Processing Pipeline for Multi-Asset Portfolio
Collects data for BTC/USD, GBP/AUD, TSLA, VIX and calculates technical indicators
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import ta
from datetime import datetime, timedelta
import logging
import os

class DataCollector:
    """
    Collects and processes financial data for the trading environment
    """
    
    def __init__(self, 
                 start_date: str = "2020-01-01",
                 end_date: str = "2024-12-31"):
        """
        Initialize data collector
        
        Args:
            start_date: Start date for data collection (YYYY-MM-DD)
            end_date: End date for data collection (YYYY-MM-DD)
        """
        self.start_date = start_date
        self.end_date = end_date
        
        # Asset symbols
        self.symbols = {
            'BTC-USD': 'BTC-USD',      # Bitcoin
            'GBPAUD=X': 'GBPAUD=X',    # GBP/AUD Forex
            'TSLA': 'TSLA',            # Tesla Stock
            'VIX': '^VIX'              # VIX Fear Index
        }
        
        self.logger = logging.getLogger(__name__)
        
    def collect_all_data(self) -> pd.DataFrame:
        """
        Collect all required data and combine into single DataFrame
        
        Returns:
            Combined DataFrame with all assets and indicators
        """
        
        self.logger.info("Starting data collection...")
        
        # Collect raw price data
        raw_data = self._collect_price_data()
        
        # Calculate technical indicators
        processed_data = self._calculate_technical_indicators(raw_data)
        
        # Add placeholder sentiment data (will be replaced by actual sentiment analysis)
        processed_data = self._add_sentiment_placeholders(processed_data)
        
        # Clean and validate data
        processed_data = self._clean_data(processed_data)
        
        self.logger.info(f"Data collection complete. Shape: {processed_data.shape}")
        
        return processed_data
    
    def _collect_price_data(self) -> Dict[str, pd.DataFrame]:
        """
        Collect OHLCV data for all assets
        
        Returns:
            Dictionary of DataFrames for each asset
        """
        
        data = {}
        
        for asset_name, symbol in self.symbols.items():
            try:
                self.logger.info(f"Collecting data for {asset_name} ({symbol})...")
                
                # Download data from Yahoo Finance
                ticker = yf.Ticker(symbol)
                df = ticker.history(start=self.start_date, end=self.end_date)
                # Normalize index to date (naive) to align across assets
                if isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index.date)
                
                if df.empty:
                    self.logger.warning(f"No data found for {symbol}")
                    continue
                
                # Rename columns to include asset name
                df.columns = [f"{asset_name}_{col}" for col in df.columns]
                
                data[asset_name] = df
                
                self.logger.info(f"Collected {len(df)} records for {asset_name}")
                
            except Exception as e:
                self.logger.error(f"Error collecting data for {symbol}: {e}")
                continue
        
        return data
    
    def _calculate_technical_indicators(self, raw_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Calculate technical indicators for each asset
        
        Args:
            raw_data: Dictionary of raw price DataFrames
            
        Returns:
            Combined DataFrame with technical indicators
        """
        
        frames = []
        
        for asset_name, df in raw_data.items():
            if asset_name == 'VIX':
                vix_df = pd.DataFrame(index=df.index)
                vix_df['VIX'] = df[f'{asset_name}_Close']
                frames.append(vix_df)
                continue

            # Create asset-specific DataFrame
            asset_data = pd.DataFrame(index=df.index)
            
            # Basic OHLCV data
            asset_data[f'{asset_name}_Open'] = df[f'{asset_name}_Open']
            asset_data[f'{asset_name}_High'] = df[f'{asset_name}_High']
            asset_data[f'{asset_name}_Low'] = df[f'{asset_name}_Low']
            asset_data[f'{asset_name}_Close'] = df[f'{asset_name}_Close']
            asset_data[f'{asset_name}_Volume'] = df[f'{asset_name}_Volume']
            
            # Technical Indicators
            close_prices = df[f'{asset_name}_Close']
            high_prices = df[f'{asset_name}_High']
            low_prices = df[f'{asset_name}_Low']
            volume = df[f'{asset_name}_Volume']
            
            # RSI
            asset_data[f'{asset_name}_RSI'] = ta.momentum.RSIIndicator(close=close_prices, window=14).rsi()
            
            # MACD
            macd = ta.trend.MACD(close=close_prices, window_fast=12, window_slow=26, window_sign=9)
            asset_data[f'{asset_name}_MACD'] = macd.macd()
            asset_data[f'{asset_name}_MACD_Signal'] = macd.macd_signal()
            asset_data[f'{asset_name}_MACD_Histogram'] = macd.macd_diff()
            
            # Bollinger Bands
            bollinger = ta.volatility.BollingerBands(close=close_prices, window=20, window_dev=2)
            asset_data[f'{asset_name}_BB_Upper'] = bollinger.bollinger_hband()
            asset_data[f'{asset_name}_BB_Lower'] = bollinger.bollinger_lband()
            asset_data[f'{asset_name}_BB_Middle'] = bollinger.bollinger_mavg()
            
            # Stochastic Oscillator
            stoch = ta.momentum.StochasticOscillator(high=high_prices, low=low_prices, close=close_prices, window=14, smooth_window=3)
            asset_data[f'{asset_name}_Stoch_K'] = stoch.stoch()
            asset_data[f'{asset_name}_Stoch_D'] = stoch.stoch_signal()
            
            # ATR
            asset_data[f'{asset_name}_ATR'] = ta.volatility.AverageTrueRange(high=high_prices, low=low_prices, close=close_prices, window=14).average_true_range()
            
            # Volume SMA
            asset_data[f'{asset_name}_Volume_SMA'] = volume.rolling(window=20, min_periods=1).mean()

            frames.append(asset_data)
        
        # Concatenate all frames on common dates
        combined_data = pd.concat(frames, axis=1, join='inner')
        return combined_data
    
    def _add_sentiment_placeholders(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add placeholder sentiment data (will be replaced by actual sentiment analysis)
        
        Args:
            data: DataFrame with price and technical data
            
        Returns:
            DataFrame with sentiment placeholders
        """
        
        # Add placeholder sentiment scores (neutral sentiment)
        data['BTC_Sentiment'] = 0.0  # Will be replaced by actual sentiment analysis
        data['TSLA_Sentiment'] = 0.0  # Will be replaced by actual sentiment analysis
        
        # Add some random variation for testing (remove in production)
        np.random.seed(42)
        data['BTC_Sentiment'] += np.random.normal(0, 0.1, len(data))
        data['TSLA_Sentiment'] += np.random.normal(0, 0.1, len(data))
        
        # Clip sentiment to [-1, 1] range
        data['BTC_Sentiment'] = np.clip(data['BTC_Sentiment'], -1, 1)
        data['TSLA_Sentiment'] = np.clip(data['TSLA_Sentiment'], -1, 1)
        
        return data
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate the data
        
        Args:
            data: Raw combined DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        
        # Remove rows with too many NaN values
        data = data.dropna(thresh=len(data.columns) * 0.7)  # Keep rows with at least 70% non-NaN
        
        # Forward fill remaining NaN values
        data = data.fillna(method='ffill')
        
        # Backward fill any remaining NaN values at the beginning
        data = data.fillna(method='bfill')
        
        # Remove any remaining rows with NaN values
        data = data.dropna()
        
        # Ensure all numeric columns are float32 for memory efficiency
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        data[numeric_columns] = data[numeric_columns].astype(np.float32)
        
        return data
    
    def save_data(self, data: pd.DataFrame, filepath: str):
        """
        Save processed data to file
        
        Args:
            data: Processed DataFrame
            filepath: Path to save the data
        """
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save to CSV
        data.to_csv(filepath)
        self.logger.info(f"Data saved to {filepath}")
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load processed data from file
        
        Args:
            filepath: Path to the data file
            
        Returns:
            Loaded DataFrame
        """
        
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        self.logger.info(f"Data loaded from {filepath}. Shape: {data.shape}")
        
        return data

def main():
    """
    Main function to collect and save data
    """
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Initialize data collector
    collector = DataCollector(start_date="2020-01-01", end_date="2024-12-31")
    
    # Collect data
    data = collector.collect_all_data()
    
    # Save data
    collector.save_data(data, "data/processed/market_data.csv")
    
    print(f"Data collection complete!")
    print(f"Data shape: {data.shape}")
    print(f"Date range: {data.index.min()} to {data.index.max()}")
    print(f"Assets: {[col.split('_')[0] for col in data.columns if '_Close' in col]}")

if __name__ == "__main__":
    main()