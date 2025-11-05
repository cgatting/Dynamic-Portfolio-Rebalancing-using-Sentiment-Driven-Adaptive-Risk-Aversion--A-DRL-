"""
Training script for SAC agent on MultiAssetTradingEnv with CVaR-based reward.
"""

import os
import yaml
import logging
import numpy as np
import pandas as pd

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from src.environment.trading_env import MultiAssetTradingEnv
from src.data_processing.data_collector import DataCollector
from src.networks.ran import build_ran_from_config


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/train.log'),
            logging.StreamHandler()
        ]
    )


def load_config(path: str = 'configs/config.yaml') -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_or_collect_data(cfg: dict) -> pd.DataFrame:
    data_path = 'data/processed/market_data.csv'
    os.makedirs('data/processed', exist_ok=True)
    if os.path.exists(data_path):
        dc = DataCollector(cfg['data']['start_date'], cfg['data']['end_date'])
        return dc.load_data(data_path)
    dc = DataCollector(cfg['data']['start_date'], cfg['data']['end_date'])
    df = dc.collect_all_data()
    dc.save_data(df, data_path)
    return df


def make_env(cfg: dict, data: pd.DataFrame, split: str = 'train') -> MultiAssetTradingEnv:
    n = len(data)
    train_end = int(n * cfg['data']['train_split'])
    val_end = train_end + int(n * cfg['data']['validation_split'])
    if split == 'train':
        df = data.iloc[:train_end].copy()
    elif split == 'val':
        df = data.iloc[train_end:val_end].copy()
    else:
        df = data.iloc[val_end:].copy()

    ran = build_ran_from_config(cfg)
    env = MultiAssetTradingEnv(
        data=df,
        initial_balance=cfg['environment']['initial_balance'],
        transaction_cost=cfg['environment']['transaction_cost'],
        lookback_window=cfg['environment']['lookback_window'],
        max_steps=cfg['environment']['max_steps'],
        cvar_confidence=cfg['cvar']['confidence_level'],
        cvar_window=cfg['cvar']['rolling_window'],
        ran=ran,
        lambda_min=cfg['ran']['lambda_min'],
        lambda_max=cfg['ran']['lambda_max'],
    )
    return env


def main():
    setup_logging()
    cfg = load_config()
    data = load_or_collect_data(cfg)

    # Create environments
    train_env = make_env(cfg, data, split='train')
    eval_env = make_env(cfg, data, split='val')

    train_env = Monitor(train_env, filename='logs/train_monitor.csv')
    eval_env = Monitor(eval_env, filename='logs/eval_monitor.csv')

    # Build SAC agent
    model = SAC(
        policy='MlpPolicy',
        env=train_env,
        learning_rate=cfg['agent']['learning_rate'],
        buffer_size=cfg['agent']['buffer_size'],
        batch_size=cfg['agent']['batch_size'],
        gamma=cfg['agent']['gamma'],
        tau=cfg['agent']['tau'],
        gradient_steps=cfg['agent']['gradient_steps'],
        verbose=1,
        tensorboard_log='logs/tensorboard'
    )

    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='models/best_sac',
        log_path='logs/',
        eval_freq=cfg['training']['eval_freq'],
        deterministic=True,
        render=False,
    )

    # Train
    model.learn(total_timesteps=cfg['training']['total_timesteps'], callback=eval_callback, log_interval=cfg['training']['log_interval'])

    # Save
    os.makedirs('models', exist_ok=True)
    model.save('models/sac_model')
    print('Training complete. Model saved to models/sac_model.zip')


if __name__ == '__main__':
    main()