"""
Evaluation script for trained SAC agent on test split.
Computes Sharpe ratio, Max Drawdown, Total Return, and lambda-VIX correlation.
"""

import os
import yaml
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

from src.environment.trading_env import MultiAssetTradingEnv
from src.data_processing.data_collector import DataCollector
from src.networks.ran import build_ran_from_config
from src.utils.risk import sharpe_ratio, max_drawdown


def load_config(path: str = 'configs/config.yaml') -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_data(cfg: dict) -> pd.DataFrame:
    dc = DataCollector(cfg['data']['start_date'], cfg['data']['end_date'])
    return dc.load_data('data/processed/market_data.csv')


def make_env(cfg: dict, data: pd.DataFrame) -> MultiAssetTradingEnv:
    n = len(data)
    train_end = int(n * cfg['data']['train_split'])
    val_end = train_end + int(n * cfg['data']['validation_split'])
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
    cfg = load_config()
    data = load_data(cfg)
    env = make_env(cfg, data)

    model_path = 'models/sac_model.zip'
    if not os.path.exists(model_path):
        print('Model not found at models/sac_model.zip. Train the model first.')
        return

    model = SAC.load(model_path)

    obs, info = env.reset()
    done = False
    returns = []
    vix_series = []
    lambda_series = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        returns.append(env.returns_history[-1] if len(env.returns_history) > 0 else 0.0)
        vix_series.append(env.data.iloc[env.current_step].get('VIX', 0.0))
        lambda_series.append(info.get('lambda_t', 0.0))
        if truncated:
            break

    # Metrics
    sr = sharpe_ratio(returns, risk_free_rate=cfg['evaluation']['risk_free_rate'])
    mdd = max_drawdown(env.portfolio_history)
    total_ret = (env.portfolio_value - env.initial_balance) / env.initial_balance

    # Correlation between lambda_t and VIX
    if len(lambda_series) > 1 and len(vix_series) == len(lambda_series):
        corr = float(np.corrcoef(np.asarray(lambda_series), np.asarray(vix_series))[0, 1])
    else:
        corr = 0.0

    # Report
    print('\nEvaluation Results (Test Split)')
    print('--------------------------------')
    print(f'Sharpe Ratio: {sr:.3f}')
    print(f'Max Drawdown: {mdd:.3%}')
    print(f'Total Return: {total_ret:.2%}')
    print(f'Corr(lambda_t, VIX): {corr:.3f}')


if __name__ == '__main__':
    main()