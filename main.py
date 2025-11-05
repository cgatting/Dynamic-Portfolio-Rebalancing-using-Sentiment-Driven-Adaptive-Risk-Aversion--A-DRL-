"""
Main script for Adaptive Risk-Averse Deep Reinforcement Learning Portfolio Management
Demonstrates the basic workflow and integration of all components
"""

import os
import sys
import logging
import yaml
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_processing.data_collector import DataCollector
from environment.trading_env import MultiAssetTradingEnv

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/thesis.log'),
            logging.StreamHandler()
        ]
    )

def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as file:
        config = yaml.safe_load(file)
    return config

def collect_data(config):
    """Collect and process market data"""
    
    print("🔄 Collecting market data...")
    
    # Initialize data collector
    collector = DataCollector(
        start_date=config['data']['start_date'],
        end_date=config['data']['end_date']
    )
    
    # Check if data already exists
    data_path = "data/processed/market_data.csv"
    
    if os.path.exists(data_path):
        print("📊 Loading existing data...")
        data = collector.load_data(data_path)
    else:
        print("📈 Collecting new data...")
        data = collector.collect_all_data()
        collector.save_data(data, data_path)
    
    return data

def test_environment(data, config):
    """Test the trading environment with random actions"""
    
    print("🎮 Testing trading environment...")
    
    # Create environment
    env = MultiAssetTradingEnv(
        data=data,
        initial_balance=config['environment']['initial_balance'],
        transaction_cost=config['environment']['transaction_cost'],
        lookback_window=config['environment']['lookback_window'],
        max_steps=100  # Short test
    )
    
    # Reset environment
    state, info = env.reset()
    print(f"Initial state shape: {state.shape}")
    print(f"Action space: {env.action_space}")
    
    # Run a few random steps
    total_reward = 0
    for step in range(10):
        # Random action (will be replaced by trained agent)
        action = env.action_space.sample()
        
        # Normalize action to sum to 1
        action = action / np.sum(action)
        
        # Take step
        state, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        print(f"Step {step + 1}:")
        print(f"  Action: {action}")
        print(f"  Reward: {reward:.4f}")
        print(f"  Portfolio Value: ${info['portfolio_value']:,.2f}")
        print(f"  Total Return: {info['total_return']:.2%}")
        
        if done:
            break
    
    print(f"\n📊 Test Results:")
    print(f"Total Reward: {total_reward:.4f}")
    print(f"Final Portfolio Value: ${info['portfolio_value']:,.2f}")
    print(f"Total Return: {info['total_return']:.2%}")
    
    return env

def analyze_data(data):
    """Perform basic data analysis"""
    
    print("📈 Data Analysis:")
    print(f"Data shape: {data.shape}")
    print(f"Date range: {data.index.min()} to {data.index.max()}")
    print(f"Number of trading days: {len(data)}")
    
    # Asset analysis
    assets = ['BTC-USD', 'GBPAUD=X', 'TSLA']
    
    print("\n💰 Asset Performance:")
    for asset in assets:
        close_col = f"{asset}_Close"
        if close_col in data.columns:
            start_price = data[close_col].iloc[0]
            end_price = data[close_col].iloc[-1]
            total_return = (end_price - start_price) / start_price
            
            print(f"{asset}:")
            print(f"  Start Price: ${start_price:.2f}")
            print(f"  End Price: ${end_price:.2f}")
            print(f"  Total Return: {total_return:.2%}")
    
    # VIX analysis
    if 'VIX' in data.columns:
        vix_mean = data['VIX'].mean()
        vix_max = data['VIX'].max()
        vix_min = data['VIX'].min()
        
        print(f"\n😰 VIX (Fear Index):")
        print(f"  Average: {vix_mean:.2f}")
        print(f"  Maximum: {vix_max:.2f}")
        print(f"  Minimum: {vix_min:.2f}")
    
    # Check for missing data
    missing_data = data.isnull().sum()
    if missing_data.sum() > 0:
        print(f"\n⚠️  Missing Data:")
        for col, missing in missing_data.items():
            if missing > 0:
                print(f"  {col}: {missing} missing values")
    else:
        print(f"\n✅ No missing data found!")

def main():
    """Main execution function"""
    
    print("🚀 Adaptive Risk-Averse DRL Portfolio Management")
    print("=" * 60)
    
    # Setup
    os.makedirs('logs', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    setup_logging()
    
    # Load configuration
    config = load_config()
    print("✅ Configuration loaded")
    
    # Collect data
    data = collect_data(config)
    
    # Analyze data
    analyze_data(data)
    
    # Test environment
    env = test_environment(data, config)
    
    print("\n🎯 Next Steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Implement sentiment analysis module")
    print("3. Develop Risk Aversion Network (RAN)")
    print("4. Implement CVaR calculation")
    print("5. Train DRL agent (SAC/TD3)")
    print("6. Evaluate performance vs benchmarks")
    
    print("\n✨ Foundation setup complete! Ready for thesis development.")

if __name__ == "__main__":
    main()