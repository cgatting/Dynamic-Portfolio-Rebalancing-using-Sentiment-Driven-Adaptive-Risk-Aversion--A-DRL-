import os
import sys
import subprocess
import time
import numpy as np
import pandas as pd
import streamlit as st

# Ensure src is on path
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.join(ROOT, 'src'))

from data_processing.data_collector import DataCollector
from environment.trading_env import MultiAssetTradingEnv
from networks.ran import build_ran_from_config
from utils.risk import sharpe_ratio, max_drawdown
from stable_baselines3 import SAC
import yaml
import psutil


@st.cache_resource
def load_config():
    with open(os.path.join(ROOT, 'configs', 'config.yaml'), 'r') as f:
        return yaml.safe_load(f)


def load_or_collect_data(cfg):
    data_path = os.path.join(ROOT, 'data', 'processed', 'market_data.csv')
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    dc = DataCollector(cfg['data']['start_date'], cfg['data']['end_date'])
    if os.path.exists(data_path):
        data = dc.load_data(data_path)
    else:
        data = dc.collect_all_data()
        dc.save_data(data, data_path)
    return data

def apply_settings(cfg, sidebar_values):
    cfg['training']['total_timesteps'] = int(sidebar_values['total_timesteps'])
    cfg['cvar']['confidence_level'] = float(sidebar_values['cvar_confidence'])
    cfg['cvar']['rolling_window'] = int(sidebar_values['cvar_window'])
    cfg['environment']['transaction_cost'] = float(sidebar_values['tx_cost'])
    cfg['environment']['lookback_window'] = int(sidebar_values['lookback'])
    with open(os.path.join(ROOT, 'configs', 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f)
    return cfg


def page_dashboard(cfg, data):
    st.title('Adaptive Risk-Averse DRL Portfolio Management')
    st.caption('Clear and concise controls to collect data, train, and evaluate.')

    col1, col2, col3 = st.columns(3)
    col1.metric('Rows', len(data))
    col2.metric('Columns', len(data.columns))
    date_range = f"{data.index.min().date()} → {data.index.max().date()}" if len(data) else 'N/A'
    col3.metric('Date Range', date_range)

    st.subheader('Quick Preview')
    assets = ['BTC-USD_Close', 'GBPAUD=X_Close', 'TSLA_Close']
    available = [c for c in assets if c in data.columns]
    if available:
        st.line_chart(data[available])
    else:
        st.info('Price columns not found in data yet. Collect data first.')

    st.subheader('Training Monitor')
    monitor_path = os.path.join(ROOT, 'logs', 'train_monitor.csv')
    if os.path.exists(monitor_path):
        try:
            mon = pd.read_csv(monitor_path)
            st.caption(f"Episodes logged: {len(mon)}")
            if 'r' in mon.columns:
                st.line_chart(mon['r'], height=200)
            if 'l' in mon.columns:
                st.line_chart(mon['l'], height=150)
        except Exception as e:
            st.warning(f'Unable to read training monitor: {e}')
    else:
        st.info('No training monitor yet. Start training to populate.')


def page_data(cfg):
    st.header('Data')
    data_path = os.path.join(ROOT, 'data', 'processed', 'market_data.csv')
    dc = DataCollector(cfg['data']['start_date'], cfg['data']['end_date'])

    colA, colB = st.columns(2)
    if colA.button('Collect/Refresh Data', use_container_width=True):
        with st.spinner('Collecting market data...'):
            data = dc.collect_all_data()
            dc.save_data(data, data_path)
        st.success('Data collected and saved.')

    if os.path.exists(data_path):
        df = dc.load_data(data_path)
        st.caption(f'Data shape: {df.shape}')
        st.dataframe(df.tail(20))
    else:
        st.info('No processed data found. Click Collect/Refresh to generate.')


def start_training(cfg):
    # Launch training as subprocess to avoid blocking the UI
    cmd = [sys.executable, os.path.join(ROOT, 'src', 'agents', 'train_agent.py')]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc


def page_train(cfg):
    st.header('Training')
    st.caption('Launch SAC training with CVaR-based reward and dynamic lambda.')
    log_path = os.path.join(ROOT, 'logs', 'train.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    if st.button('Start Training', type='primary', use_container_width=True):
        proc = start_training(cfg)
        st.session_state['train_proc_pid'] = proc.pid
        st.success(f'Training started (PID {proc.pid}).')

    pid = st.session_state.get('train_proc_pid')
    if pid:
        if st.button('Stop Training', use_container_width=True):
            try:
                p = psutil.Process(pid)
                for child in p.children(recursive=True):
                    child.terminate()
                p.terminate()
                st.success('Training stopped.')
            except Exception as e:
                st.warning(f'Unable to stop training: {e}')

    st.subheader('Live Logs (tail)')
    if os.path.exists(log_path):
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()[-50:]
            st.code(''.join(lines) or '(log is initializing...)')
        except Exception as e:
            st.warning(f'Unable to read logs: {e}')
    else:
        st.info('No logs yet. Start training to see output.')


def run_evaluation(cfg):
    data = load_or_collect_data(cfg)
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

    model_path = os.path.join(ROOT, 'models', 'sac_model.zip')
    if not os.path.exists(model_path):
        return None, 'Model not found. Train first.', 1
    model = SAC.load(model_path)

    obs, info = env.reset()
    done = False
    returns, vix_series, lambda_series = [], [], []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        returns.append(env.returns_history[-1] if len(env.returns_history) > 0 else 0.0)
        vix_series.append(env.data.iloc[env.current_step].get('VIX', 0.0))
        lambda_series.append(info.get('lambda_t', 0.0))
        if truncated:
            break

    sr = sharpe_ratio(returns, risk_free_rate=cfg['evaluation']['risk_free_rate'])
    mdd = max_drawdown(env.portfolio_history)
    total_ret = (env.portfolio_value - env.initial_balance) / env.initial_balance
    corr = float(np.corrcoef(np.asarray(lambda_series), np.asarray(vix_series))[0, 1]) if len(lambda_series) > 1 else 0.0

    results = {
        'sharpe': sr,
        'mdd': mdd,
        'total_return': total_ret,
        'corr_lambda_vix': corr,
        'portfolio_history': env.portfolio_history,
        'returns': returns,
        'vix': vix_series,
        'lambda': lambda_series,
    }
    return results, '', 0


def page_evaluate(cfg):
    st.header('Evaluation')
    st.caption('Run test evaluation and inspect metrics.')
    if st.button('Run Evaluation', use_container_width=True):
        with st.spinner('Evaluating model on test split...'):
            results, stderr, code = run_evaluation(cfg)
        if code == 0 and results is not None:
            st.success('Evaluation complete.')
            c1, c2, c3, c4 = st.columns(4)
            c1.metric('Sharpe', f"{results['sharpe']:.2f}")
            c2.metric('Max Drawdown', f"{results['mdd']:.2%}")
            c3.metric('Total Return', f"{results['total_return']:.2%}")
            c4.metric('Corr(λ, VIX)', f"{results['corr_lambda_vix']:.2f}")

            st.subheader('Portfolio Value')
            pf = pd.Series(results['portfolio_history'])
            st.line_chart(pf)

            st.subheader('λ vs VIX')
            df_scatter = pd.DataFrame({'lambda': results['lambda'], 'vix': results['vix']})
            st.scatter_chart(df_scatter)
        else:
            st.error('Evaluation failed.')
            st.code(stderr or 'No details.')


def simulate_adaptive(cfg, n_steps: int = 200, policy: str = 'heuristic'):
    """Simulate automatic portfolio adapting using dynamic risk-aversion (λ_t).

    policy: 'heuristic' or 'agent' (uses trained SAC if available, falls back to heuristic)
    """
    data = load_or_collect_data(cfg)
    n = len(data)
    train_end = int(n * cfg['data']['train_split'])
    df = data.iloc[train_end:].copy()

    ran = build_ran_from_config(cfg)
    env = MultiAssetTradingEnv(
        data=df,
        initial_balance=cfg['environment']['initial_balance'],
        transaction_cost=cfg['environment']['transaction_cost'],
        lookback_window=cfg['environment']['lookback_window'],
        max_steps=min(cfg['environment']['max_steps'], n_steps + cfg['environment']['lookback_window'] + 2),
        cvar_confidence=cfg['cvar']['confidence_level'],
        cvar_window=cfg['cvar']['rolling_window'],
        ran=ran,
        lambda_min=cfg['ran']['lambda_min'],
        lambda_max=cfg['ran']['lambda_max'],
    )

    obs, info = env.reset()
    portfolio, lambdas, weights, vix_series = [], [], [], []

    # Try to load model if using agent policy
    model = None
    if policy.lower() == 'agent':
        model_path = os.path.join(ROOT, 'models', 'sac_model.zip')
        if os.path.exists(model_path):
            try:
                model = SAC.load(model_path)
            except Exception:
                model = None

    steps = 0
    done = False
    while not done and steps < n_steps:
        # Current adaptive risk coefficient
        try:
            lambda_t = env._compute_lambda_t()
        except Exception:
            lambda_t = 0.5

        # Choose action based on policy
        if model is not None:
            try:
                action, _state = model.predict(obs, deterministic=True)
            except Exception:
                action = None
        else:
            action = None

        if action is None:
            # Heuristic policy: more cash when λ_t is high, more risk when low
            risk_budget = float(max(0.0, 0.7 - 0.5 * lambda_t))
            cash_weight = float(max(0.0, 1.0 - risk_budget))
            per_asset = float(risk_budget / 3.0)
            action = np.array([per_asset, per_asset, per_asset, cash_weight], dtype=np.float32)
            s = float(np.sum(action))
            action = (action if s <= 1e-8 else action / s)

        obs, reward, done, truncated, info = env.step(action)
        portfolio.append(info.get('portfolio_value', env.portfolio_value))
        lambdas.append(info.get('lambda_t', lambda_t))
        weights.append(info.get('weights', action.tolist()))
        vix_series.append(env.data.iloc[env.current_step].get('VIX', 0.0))
        steps += 1
        if truncated:
            break

    mdd = max_drawdown(portfolio)
    total_ret = (portfolio[-1] - portfolio[0]) / portfolio[0] if len(portfolio) > 1 else 0.0

    # Normalize VIX for overlay chart (0-1)
    if len(vix_series) > 1:
        vmin, vmax = float(np.min(vix_series)), float(np.max(vix_series))
        vix_norm = [(v - vmin) / (vmax - vmin + 1e-8) for v in vix_series]
    else:
        vix_norm = vix_series

    return {
        'portfolio': portfolio,
        'lambda': lambdas,
        'weights': weights,
        'vix': vix_series,
        'vix_norm': vix_norm,
        'mdd': mdd,
        'total_return': total_ret,
    }


def page_simulate(cfg):
    st.header('Adaptive Simulation')
    st.caption('Simulate automatic portfolio adapting based on dynamic risk-aversion λ_t.')
    n_steps = st.slider('Simulation Steps', min_value=50, max_value=1000, value=200, step=50)
    policy = st.radio('Policy', ['Heuristic', 'Trained Agent'], horizontal=True)
    save_csv = st.checkbox('Save results to CSV', value=True)
    if st.button('Run Simulation', use_container_width=True):
        with st.spinner('Running adaptive simulation...'):
            res = simulate_adaptive(cfg, n_steps=n_steps, policy='agent' if policy == 'Trained Agent' else 'heuristic')
        st.success('Simulation complete.')
        c1, c2 = st.columns(2)
        c1.metric('Total Return', f"{res['total_return']:.2%}")
        c2.metric('Max Drawdown', f"{res['mdd']:.2%}")

        st.subheader('Portfolio Value')
        st.line_chart(pd.Series(res['portfolio']))

        st.subheader('λ_t and VIX (normalized)')
        overlay_df = pd.DataFrame({'lambda_t': res['lambda'], 'vix_norm': res['vix_norm']})
        st.line_chart(overlay_df)
        st.caption('VIX normalized to [0,1] for visual comparison.')

        st.subheader('Portfolio Weights')
        wdf = pd.DataFrame(res['weights'], columns=['BTC-USD', 'GBPAUD=X', 'TSLA', 'CASH'])
        st.area_chart(wdf)

        # Save and/or offer download
        df_out = pd.DataFrame({
            'step': list(range(len(res['portfolio']))),
            'portfolio_value': res['portfolio'],
            'lambda_t': res['lambda'],
            'vix': res['vix'],
        })
        for i, col in enumerate(['BTC-USD', 'GBPAUD=X', 'TSLA', 'CASH']):
            df_out[col] = wdf[col]

        csv_bytes = df_out.to_csv(index=False).encode('utf-8')
        st.download_button(label='Download Simulation CSV', data=csv_bytes, file_name='simulation_results.csv', mime='text/csv')

        if save_csv:
            out_dir = os.path.join(ROOT, 'data', 'processed')
            os.makedirs(out_dir, exist_ok=True)
            ts = time.strftime('%Y%m%d_%H%M%S')
            out_path = os.path.join(out_dir, f'simulation_{ts}.csv')
            df_out.to_csv(out_path, index=False)
            st.success(f'Results saved to {out_path}')


def main():
    cfg = load_config()
    st.sidebar.title('Controls')
    page = st.sidebar.radio('Go to', ['Dashboard', 'Data', 'Training', 'Evaluation', 'Adaptive Simulation'])
    st.sidebar.subheader('Settings')
    total_timesteps = st.sidebar.number_input('Total Timesteps', min_value=10000, max_value=2000000, step=10000, value=int(cfg['training']['total_timesteps']))
    cvar_confidence = st.sidebar.slider('CVaR Confidence', min_value=0.80, max_value=0.99, value=float(cfg['cvar']['confidence_level']))
    cvar_window = st.sidebar.slider('CVaR Window', min_value=5, max_value=60, value=int(cfg['cvar']['rolling_window']))
    tx_cost = st.sidebar.number_input('Transaction Cost', min_value=0.0, max_value=0.01, step=0.0001, value=float(cfg['environment']['transaction_cost']))
    lookback = st.sidebar.slider('Lookback Window', min_value=10, max_value=120, value=int(cfg['environment']['lookback_window']))
    if st.sidebar.button('Apply Settings'):
        cfg = apply_settings(cfg, {
            'total_timesteps': total_timesteps,
            'cvar_confidence': cvar_confidence,
            'cvar_window': cvar_window,
            'tx_cost': tx_cost,
            'lookback': lookback,
        })
        st.sidebar.success('Settings applied.')
    data = load_or_collect_data(cfg)

    if page == 'Dashboard':
        page_dashboard(cfg, data)
    elif page == 'Data':
        page_data(cfg)
    elif page == 'Training':
        page_train(cfg)
    elif page == 'Evaluation':
        page_evaluate(cfg)
    elif page == 'Adaptive Simulation':
        page_simulate(cfg)


if __name__ == '__main__':
    main()