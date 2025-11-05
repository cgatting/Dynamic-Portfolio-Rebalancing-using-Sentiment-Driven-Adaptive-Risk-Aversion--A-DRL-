import os
import sys
import threading
import subprocess
import time
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import psutil

# Ensure src on path
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(os.path.join(ROOT, 'src'))

from data_processing.data_collector import DataCollector
from environment.trading_env import MultiAssetTradingEnv
from networks.ran import build_ran_from_config
from utils.risk import sharpe_ratio, max_drawdown
from stable_baselines3 import SAC


def load_config():
    with open(os.path.join(ROOT, 'configs', 'config.yaml'), 'r') as f:
        return yaml.safe_load(f)


def save_config(cfg):
    with open(os.path.join(ROOT, 'configs', 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f)


def load_or_collect_data(cfg):
    data_path = os.path.join(ROOT, 'data', 'processed', 'market_data.csv')
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    dc = DataCollector(cfg['data']['start_date'], cfg['data']['end_date'])
    if os.path.exists(data_path):
        return dc.load_data(data_path)
    data = dc.collect_all_data()
    dc.save_data(data, data_path)
    return data


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Adaptive Risk-Averse DRL Portfolio GUI')
        self.geometry('1100x800')
        self.cfg = load_config()
        self.data = load_or_collect_data(self.cfg)
        self.train_thread = None
        self.train_proc = None
        self.train_start_time = None

        self._build_ui()

    def _build_ui(self):
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True)

        self.tab_dashboard = ttk.Frame(nb)
        self.tab_data = ttk.Frame(nb)
        self.tab_training = ttk.Frame(nb)
        self.tab_evaluation = ttk.Frame(nb)
        self.tab_simulation = ttk.Frame(nb)
        self.tab_settings = ttk.Frame(nb)

        nb.add(self.tab_dashboard, text='Dashboard')
        nb.add(self.tab_data, text='Data')
        nb.add(self.tab_training, text='Training')
        nb.add(self.tab_evaluation, text='Evaluation')
        nb.add(self.tab_simulation, text='Adaptive Simulation')
        nb.add(self.tab_settings, text='Settings')

        self._build_dashboard()
        self._build_data_tab()
        self._build_training_tab()
        self._build_evaluation_tab()
        self._build_simulation_tab()
        self._build_settings_tab()

    # -------- Dashboard ---------
    def _build_dashboard(self):
        top = ttk.Frame(self.tab_dashboard)
        top.pack(fill='x', padx=10, pady=10)

        rows = ttk.Label(top, text=f'Rows: {len(self.data)}')
        cols = ttk.Label(top, text=f'Columns: {len(self.data.columns)}')
        date_range = ttk.Label(top, text=f'Date Range: {self.data.index.min()} → {self.data.index.max()}')
        for w in (rows, cols, date_range):
            w.pack(side='left', padx=10)

        chart_frame = ttk.Frame(self.tab_dashboard)
        chart_frame.pack(fill='both', expand=True, padx=10, pady=10)

        fig = Figure(figsize=(10, 4))
        ax = fig.add_subplot(111)
        assets = ['BTC-USD_Close', 'GBPAUD=X_Close', 'TSLA_Close']
        available = [c for c in assets if c in self.data.columns]
        if available:
            self.data[available].plot(ax=ax)
            ax.set_title('Prices')
        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)

    # -------- Data Tab ---------
    def _build_data_tab(self):
        btns = ttk.Frame(self.tab_data)
        btns.pack(fill='x', padx=10, pady=10)
        ttk.Button(btns, text='Collect/Refresh Data', command=self._collect_data).pack(side='left')

        table_frame = ttk.Frame(self.tab_data)
        table_frame.pack(fill='both', expand=True, padx=10, pady=10)
        self.tree = ttk.Treeview(table_frame, columns=list(self.data.columns), show='headings')
        for c in self.data.columns:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=120)
        self.tree.pack(fill='both', expand=True)
        self._refresh_table()

    def _collect_data(self):
        dc = DataCollector(self.cfg['data']['start_date'], self.cfg['data']['end_date'])
        self.data = dc.collect_all_data()
        dc.save_data(self.data, os.path.join(ROOT, 'data', 'processed', 'market_data.csv'))
        messagebox.showinfo('Data', 'Data collected and saved.')
        self._refresh_table()

    def _refresh_table(self):
        # clear
        for i in self.tree.get_children():
            self.tree.delete(i)
        # add last 50 rows
        tail = self.data.tail(50)
        for idx, row in tail.iterrows():
            self.tree.insert('', 'end', values=list(row.values))

    # -------- Training Tab ---------
    def _build_training_tab(self):
        frame = ttk.Frame(self.tab_training)
        frame.pack(fill='x', padx=10, pady=10)

        # Timesteps control
        ttk.Label(frame, text='Total Timesteps:').pack(side='left', padx=5)
        self.timesteps_var = tk.IntVar(value=int(self.cfg['training']['total_timesteps']))
        ttk.Entry(frame, textvariable=self.timesteps_var, width=12).pack(side='left', padx=5)

        ttk.Button(frame, text='Start Training', command=self._start_training).pack(side='left', padx=10)
        ttk.Button(frame, text='Stop Training', command=self._stop_training).pack(side='left', padx=5)

        # Status and progress
        self.train_status = ttk.Label(self.tab_training, text='Status: Idle')
        self.train_status.pack(fill='x', padx=10, pady=5)
        self.train_prog = ttk.Progressbar(self.tab_training, mode='indeterminate')
        self.train_prog.pack(fill='x', padx=10, pady=5)

        self.log_text = tk.Text(self.tab_training, height=25)
        self.log_text.pack(fill='both', expand=True, padx=10, pady=10)
        self._tail_logs_periodic()

    def _start_training(self):
        if self.train_thread and self.train_thread.is_alive():
            messagebox.showinfo('Training', 'Training is already running.')
            return
        # Apply timesteps to config before starting
        try:
            self.cfg['training']['total_timesteps'] = int(self.timesteps_var.get())
            save_config(self.cfg)
        except Exception:
            pass
        def run():
            # Launch via module to ensure imports like `from src...` resolve correctly
            self.train_proc = subprocess.Popen([sys.executable, '-m', 'src.agents.train_agent'], cwd=ROOT)
            self.train_proc.wait()
        self.train_thread = threading.Thread(target=run, daemon=True)
        self.train_thread.start()
        self.train_start_time = time.time()
        self.train_status.config(text='Status: Running')
        try:
            self.train_prog.start(10)
        except Exception:
            pass
        messagebox.showinfo('Training', 'Training started.')

    def _stop_training(self):
        try:
            if self.train_proc:
                # Graceful terminate, then kill if needed
                self.train_proc.terminate()
                try:
                    self.train_proc.wait(timeout=5)
                except Exception:
                    self.train_proc.kill()
                self.train_proc = None
                self.train_status.config(text='Status: Idle')
                try:
                    self.train_prog.stop()
                except Exception:
                    pass
                messagebox.showinfo('Training', 'Training stopped.')
        except Exception as e:
            messagebox.showwarning('Training', f'Unable to stop training: {e}')

    def _tail_logs_periodic(self):
        log_path = os.path.join(ROOT, 'logs', 'train.log')
        try:
            if os.path.exists(log_path):
                with open(log_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()[-100:]
                self.log_text.delete('1.0', tk.END)
                self.log_text.insert(tk.END, ''.join(lines))
        except Exception:
            pass
        # Update status
        try:
            if self.train_proc and self.train_proc.poll() is None:
                # Running
                elapsed = int(time.time() - (self.train_start_time or time.time()))
                mins, secs = divmod(elapsed, 60)
                self.train_status.config(text=f'Status: Running (PID {self.train_proc.pid}) Elapsed {mins:02d}:{secs:02d}')
            else:
                self.train_status.config(text='Status: Idle')
                try:
                    self.train_prog.stop()
                except Exception:
                    pass
        except Exception:
            pass
        self.after(2000, self._tail_logs_periodic)

    # -------- Evaluation Tab ---------
    def _build_evaluation_tab(self):
        frame = ttk.Frame(self.tab_evaluation)
        frame.pack(fill='x', padx=10, pady=10)
        ttk.Button(frame, text='Run Evaluation', command=self._run_evaluation).pack(side='left')

        self.eval_metrics = ttk.Label(self.tab_evaluation, text='Metrics will appear here.')
        self.eval_metrics.pack(fill='x', padx=10, pady=10)

        self.eval_fig = Figure(figsize=(10, 4))
        self.eval_ax = self.eval_fig.add_subplot(111)
        self.eval_canvas = FigureCanvasTkAgg(self.eval_fig, master=self.tab_evaluation)
        self.eval_canvas.draw()
        self.eval_canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)

    def _run_evaluation(self):
        # Build env on test split
        n = len(self.data)
        train_end = int(n * self.cfg['data']['train_split'])
        val_end = train_end + int(self.cfg['data']['validation_split'] * n)
        df = self.data.iloc[val_end:].copy()

        ran = build_ran_from_config(self.cfg)
        env = MultiAssetTradingEnv(
            data=df,
            initial_balance=self.cfg['environment']['initial_balance'],
            transaction_cost=self.cfg['environment']['transaction_cost'],
            lookback_window=self.cfg['environment']['lookback_window'],
            max_steps=self.cfg['environment']['max_steps'],
            cvar_confidence=self.cfg['cvar']['confidence_level'],
            cvar_window=self.cfg['cvar']['rolling_window'],
            ran=ran,
            lambda_min=self.cfg['ran']['lambda_min'],
            lambda_max=self.cfg['ran']['lambda_max'],
        )

        model_path = os.path.join(ROOT, 'models', 'sac_model.zip')
        if not os.path.exists(model_path):
            messagebox.showwarning('Evaluation', 'Model not found. Train first.')
            return
        model = SAC.load(model_path)

        obs, info = env.reset()
        done = False
        returns = []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            returns.append(env.returns_history[-1] if len(env.returns_history) > 0 else 0.0)
            if truncated:
                break

        sr = sharpe_ratio(returns, risk_free_rate=self.cfg['evaluation']['risk_free_rate'])
        mdd = max_drawdown(env.portfolio_history)
        total_ret = (env.portfolio_value - env.initial_balance) / env.initial_balance

        self.eval_metrics.config(text=f'Sharpe: {sr:.2f} | Max Drawdown: {mdd:.2%} | Total Return: {total_ret:.2%}')
        self.eval_ax.clear()
        self.eval_ax.plot(env.portfolio_history)
        self.eval_ax.set_title('Portfolio Value')
        self.eval_canvas.draw()

    # -------- Simulation Tab ---------
    def _build_simulation_tab(self):
        controls = ttk.Frame(self.tab_simulation)
        controls.pack(fill='x', padx=10, pady=10)
        ttk.Label(controls, text='Steps:').pack(side='left')
        self.sim_steps_var = tk.IntVar(value=200)
        ttk.Spinbox(controls, from_=50, to=1000, increment=50, textvariable=self.sim_steps_var, width=7).pack(side='left', padx=5)
        self.policy_var = tk.StringVar(value='heuristic')
        ttk.Radiobutton(controls, text='Heuristic', variable=self.policy_var, value='heuristic').pack(side='left', padx=5)
        ttk.Radiobutton(controls, text='Agent', variable=self.policy_var, value='agent').pack(side='left', padx=5)
        ttk.Button(controls, text='Run Simulation', command=self._run_simulation).pack(side='left', padx=10)

        self.sim_metrics = ttk.Label(self.tab_simulation, text='Simulation metrics will appear here.')
        self.sim_metrics.pack(fill='x', padx=10, pady=10)

        self.sim_fig1 = Figure(figsize=(10, 3))
        self.sim_ax1 = self.sim_fig1.add_subplot(111)
        self.sim_canvas1 = FigureCanvasTkAgg(self.sim_fig1, master=self.tab_simulation)
        self.sim_canvas1.draw()
        self.sim_canvas1.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=5)

        self.sim_fig2 = Figure(figsize=(10, 3))
        self.sim_ax2 = self.sim_fig2.add_subplot(111)
        self.sim_canvas2 = FigureCanvasTkAgg(self.sim_fig2, master=self.tab_simulation)
        self.sim_canvas2.draw()
        self.sim_canvas2.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=5)

        self.sim_fig3 = Figure(figsize=(10, 3))
        self.sim_ax3 = self.sim_fig3.add_subplot(111)
        self.sim_canvas3 = FigureCanvasTkAgg(self.sim_fig3, master=self.tab_simulation)
        self.sim_canvas3.draw()
        self.sim_canvas3.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=5)

    def _run_simulation(self):
        n_steps = int(self.sim_steps_var.get())
        policy = self.policy_var.get()

        # Build env
        n = len(self.data)
        train_end = int(n * self.cfg['data']['train_split'])
        df = self.data.iloc[train_end:].copy()
        ran = build_ran_from_config(self.cfg)
        env = MultiAssetTradingEnv(
            data=df,
            initial_balance=self.cfg['environment']['initial_balance'],
            transaction_cost=self.cfg['environment']['transaction_cost'],
            lookback_window=self.cfg['environment']['lookback_window'],
            max_steps=min(self.cfg['environment']['max_steps'], n_steps + self.cfg['environment']['lookback_window'] + 2),
            cvar_confidence=self.cfg['cvar']['confidence_level'],
            cvar_window=self.cfg['cvar']['rolling_window'],
            ran=ran,
            lambda_min=self.cfg['ran']['lambda_min'],
            lambda_max=self.cfg['ran']['lambda_max'],
        )

        obs, info = env.reset()
        portfolio, lambdas, vix_series, weights = [], [], [], []

        model = None
        if policy == 'agent':
            model_path = os.path.join(ROOT, 'models', 'sac_model.zip')
            if os.path.exists(model_path):
                try:
                    model = SAC.load(model_path)
                except Exception:
                    model = None

        steps = 0
        done = False
        while not done and steps < n_steps:
            try:
                lambda_t = env._compute_lambda_t()
            except Exception:
                lambda_t = 0.5

            if model is not None:
                try:
                    action, _ = model.predict(obs, deterministic=True)
                except Exception:
                    action = None
            else:
                action = None

            if action is None:
                risk_budget = float(max(0.0, 0.7 - 0.5 * lambda_t))
                cash_weight = float(max(0.0, 1.0 - risk_budget))
                per_asset = float(risk_budget / 3.0)
                action = np.array([per_asset, per_asset, per_asset, cash_weight], dtype=np.float32)
                s = float(np.sum(action))
                action = (action if s <= 1e-8 else action / s)

            obs, reward, done, truncated, info = env.step(action)
            portfolio.append(info.get('portfolio_value', env.portfolio_value))
            lambdas.append(info.get('lambda_t', lambda_t))
            vix_series.append(env.data.iloc[env.current_step].get('VIX', 0.0))
            weights.append(info.get('weights', action.tolist()))
            steps += 1
            if truncated:
                break

        mdd = max_drawdown(portfolio)
        total_ret = (portfolio[-1] - portfolio[0]) / portfolio[0] if len(portfolio) > 1 else 0.0
        self.sim_metrics.config(text=f'Total Return: {total_ret:.2%} | Max Drawdown: {mdd:.2%}')

        # Plot portfolio
        self.sim_ax1.clear()
        self.sim_ax1.plot(portfolio)
        self.sim_ax1.set_title('Portfolio Value')
        self.sim_canvas1.draw()

        # Plot lambda and normalized VIX overlay
        self.sim_ax2.clear()
        vmin, vmax = (float(np.min(vix_series)), float(np.max(vix_series))) if len(vix_series) > 1 else (0.0, 1.0)
        vix_norm = [(v - vmin) / (vmax - vmin + 1e-8) for v in vix_series] if len(vix_series) > 1 else vix_series
        self.sim_ax2.plot(lambdas, label='lambda_t')
        self.sim_ax2.plot(vix_norm, label='VIX (norm)')
        self.sim_ax2.legend()
        self.sim_ax2.set_title('λ_t vs VIX')
        self.sim_canvas2.draw()

        # Plot weights stacked area
        self.sim_ax3.clear()
        wdf = pd.DataFrame(weights, columns=['BTC-USD', 'GBPAUD=X', 'TSLA', 'CASH'])
        x = np.arange(len(wdf))
        self.sim_ax3.stackplot(x, wdf['BTC-USD'], wdf['GBPAUD=X'], wdf['TSLA'], wdf['CASH'], labels=['BTC-USD', 'GBPAUD=X', 'TSLA', 'CASH'])
        self.sim_ax3.legend(loc='upper right')
        self.sim_ax3.set_title('Portfolio Weights')
        self.sim_canvas3.draw()

        # Offer CSV save
        out_dir = os.path.join(ROOT, 'data', 'processed')
        os.makedirs(out_dir, exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S')
        out_path = os.path.join(out_dir, f'simulation_{ts}_tk.csv')
        df_out = pd.DataFrame({'portfolio_value': portfolio, 'lambda_t': lambdas, 'vix': vix_series})
        for i, col in enumerate(['BTC-USD', 'GBPAUD=X', 'TSLA', 'CASH']):
            df_out[col] = wdf[col]
        df_out.to_csv(out_path, index=False)
        messagebox.showinfo('Simulation', f'Results saved to {out_path}')

    # -------- Settings Tab ---------
    def _build_settings_tab(self):
        f = ttk.Frame(self.tab_settings)
        f.pack(fill='x', padx=10, pady=10)

        # Entries
        self.var_timesteps = tk.IntVar(value=int(self.cfg['training']['total_timesteps']))
        self.var_cvar_conf = tk.DoubleVar(value=float(self.cfg['cvar']['confidence_level']))
        self.var_cvar_win = tk.IntVar(value=int(self.cfg['cvar']['rolling_window']))
        self.var_tx_cost = tk.DoubleVar(value=float(self.cfg['environment']['transaction_cost']))
        self.var_lookback = tk.IntVar(value=int(self.cfg['environment']['lookback_window']))

        rows = [
            ('Total Timesteps', self.var_timesteps),
            ('CVaR Confidence', self.var_cvar_conf),
            ('CVaR Window', self.var_cvar_win),
            ('Transaction Cost', self.var_tx_cost),
            ('Lookback Window', self.var_lookback),
        ]
        for i, (label, var) in enumerate(rows):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky='w', padx=5, pady=5)
            ttk.Entry(f, textvariable=var).grid(row=i, column=1, sticky='w', padx=5, pady=5)

        ttk.Button(f, text='Apply Settings', command=self._apply_settings).grid(row=len(rows), column=0, columnspan=2, pady=10)

    def _apply_settings(self):
        self.cfg['training']['total_timesteps'] = int(self.var_timesteps.get())
        self.cfg['cvar']['confidence_level'] = float(self.var_cvar_conf.get())
        self.cfg['cvar']['rolling_window'] = int(self.var_cvar_win.get())
        self.cfg['environment']['transaction_cost'] = float(self.var_tx_cost.get())
        self.cfg['environment']['lookback_window'] = int(self.var_lookback.get())
        save_config(self.cfg)
        messagebox.showinfo('Settings', 'Settings applied and saved.')


if __name__ == '__main__':
    app = App()
    app.mainloop()