"""
Custom OpenAI Gym Trading Environment for Multi-Asset Portfolio Management
Supports BTC/USD, GBP/AUD, TSLA, and Cash with realistic transaction costs
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging

# Optional torch import for RAN integration
try:
    import torch
    from torch import Tensor
except Exception:
    torch = None
    Tensor = None

try:
    from src.utils.risk import compute_cvar
except Exception:
    # Fallback simple CVaR implementation if import path differs
    def compute_cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
        if losses is None or len(losses) == 0:
            return 0.0
        q = np.quantile(losses, alpha)
        tail = losses[losses >= q]
        return float(np.mean(tail)) if len(tail) > 0 else 0.0

class MultiAssetTradingEnv(gym.Env):
    """
    Custom trading environment for adaptive risk-averse portfolio management
    
    State Space:
    - Price features (OHLCV) for each asset
    - Technical indicators (RSI, MACD, Bollinger Bands)
    - Portfolio weights and cash balance
    - VIX index (market fear)
    - Sentiment scores for BTC and TSLA
    - Current portfolio drawdown
    
    Action Space:
    - Continuous allocation weights for [BTC, GBP/AUD, TSLA, Cash]
    - Actions are normalized to sum to 1.0
    """
    
    metadata = {'render.modes': ['human']}
    
    def __init__(self, 
                 data: pd.DataFrame,
                 initial_balance: float = 100000,
                 transaction_cost: float = 0.001,
                 lookback_window: int = 30,
                 max_steps: int = 1000,
                 cvar_confidence: float = 0.95,
                 cvar_window: int = 20,
                 ran: Optional[object] = None,
                 lambda_min: float = 0.0,
                 lambda_max: float = 2.0):
        """
        Initialize the trading environment
        
        Args:
            data: DataFrame with OHLCV data for all assets + VIX + sentiment
            initial_balance: Starting portfolio value
            transaction_cost: Proportional transaction cost (0.001 = 0.1%)
            lookback_window: Number of historical steps to include in state
            max_steps: Maximum steps per episode
        """
        super(MultiAssetTradingEnv, self).__init__()
        
        self.data = data
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.lookback_window = lookback_window
        self.max_steps = max_steps
        self.cvar_confidence = cvar_confidence
        self.cvar_window = cvar_window
        self.ran = ran
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        
        # Asset configuration
        self.assets = ['BTC-USD', 'GBPAUD=X', 'TSLA']
        self.n_assets = len(self.assets) + 1  # +1 for cash
        
        # State space dimensions
        self.price_features = 5  # OHLCV
        self.technical_features = 6  # RSI, MACD, Signal, Histogram, BB_upper, BB_lower
        self.portfolio_features = 4  # Current weights
        self.risk_features = 4  # VIX, BTC_sentiment, TSLA_sentiment, drawdown
        
        state_dim = (
            len(self.assets) * (self.price_features + self.technical_features) * self.lookback_window +
            self.portfolio_features + self.risk_features
        )
        
        # Define action and observation spaces
        self.action_space = spaces.Box(
            low=0.0, high=1.0, 
            shape=(self.n_assets,), 
            dtype=np.float32
        )
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )
        
        # Initialize environment state
        self.reset()
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        # Reset portfolio state
        self.current_step = self.lookback_window
        self.balance = self.initial_balance
        self.portfolio_value = self.initial_balance
        self.max_portfolio_value = self.initial_balance
        
        # Initialize equal weight portfolio (25% each asset including cash)
        self.weights = np.array([0.25, 0.25, 0.25, 0.25])
        self.shares = np.zeros(len(self.assets))
        
        # Performance tracking
        self.portfolio_history = [self.initial_balance]
        self.returns_history = []
        self.actions_history = []
        self.lambda_history = []
        
        # Get initial state
        state = self._get_state()
        info = self._get_info()
        
        return state, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one trading step"""
        
        # Normalize action to ensure weights sum to 1
        action = np.clip(action, 0, 1)
        s = float(np.sum(action))
        if s <= 1e-8:
            action = np.ones_like(action, dtype=np.float32) / len(action)
        else:
            action = action / s
        
        # Calculate portfolio rebalancing
        old_weights = self.weights.copy()
        new_weights = action
        
        # Execute trades and calculate transaction costs
        transaction_cost = self._calculate_transaction_costs(old_weights, new_weights)
        
        # Update portfolio
        self.weights = new_weights
        self._update_portfolio()
        
        # Calculate reward using CVaR penalty with dynamic lambda_t
        reward = self._calculate_reward(transaction_cost)
        
        # Update step
        self.current_step += 1
        self.actions_history.append(action)
        
        # Check if episode is done
        done = (self.current_step >= len(self.data) - 1) or (self.current_step >= self.max_steps)
        truncated = False
        
        # Get next state and info
        state = self._get_state()
        info = self._get_info()
        
        return state, reward, done, truncated, info
    
    def _get_state(self) -> np.ndarray:
        """Construct the current state vector"""
        
        # Historical price and technical features
        historical_features = []
        
        for asset in self.assets:
            # Get lookback window of data
            start_idx = max(0, self.current_step - self.lookback_window)
            end_idx = self.current_step

            # Select asset-specific columns by prefix
            price_cols = [f'{asset}_Open', f'{asset}_High', f'{asset}_Low', f'{asset}_Close', f'{asset}_Volume']
            tech_cols = [
                f'{asset}_RSI', f'{asset}_MACD', f'{asset}_MACD_Signal', f'{asset}_MACD_Histogram', f'{asset}_BB_Upper', f'{asset}_BB_Lower'
            ]

            # Slice the window
            window_df = self.data.iloc[start_idx:end_idx]
            
            # Price features (OHLCV) - normalized
            price_features = window_df[price_cols].values if set(price_cols).issubset(window_df.columns) else np.zeros((0, 5))
            
            # Normalize prices by current close price
            if len(price_features) > 0:
                current_close = price_features[-1, 3]  # Close price
                price_features[:, :4] = price_features[:, :4] / current_close
                vol = price_features[:, 4]
                mean_vol = np.nanmean(vol) if vol.size > 0 else np.nan
                if np.isfinite(mean_vol) and mean_vol > 1e-8:
                    price_features[:, 4] = np.where(np.isfinite(vol), vol / mean_vol, 0.0)
                else:
                    price_features[:, 4] = np.where(np.isfinite(vol), vol, 0.0)
            
            # Technical indicators
            tech_features = window_df[tech_cols].values if set(tech_cols).issubset(window_df.columns) else np.zeros((0, 6))
            
            # Pad if necessary
            if len(price_features) < self.lookback_window:
                padding = np.zeros((self.lookback_window - len(price_features), len(price_cols)))
                price_features = np.vstack([padding, price_features])
                
            if len(tech_features) < self.lookback_window:
                padding = np.zeros((self.lookback_window - len(tech_features), len(tech_cols)))
                tech_features = np.vstack([padding, tech_features])
            
            # Flatten and add to historical features
            historical_features.extend(price_features.flatten())
            historical_features.extend(tech_features.flatten())
        
        # Current portfolio weights
        portfolio_features = self.weights.tolist()
        
        # Risk features
        current_data = self.data.iloc[self.current_step]
        vix = current_data.get('VIX', 20.0)  # Default VIX if missing
        btc_sentiment = current_data.get('BTC_Sentiment', 0.0)
        tsla_sentiment = current_data.get('TSLA_Sentiment', 0.0)
        
        # Calculate current drawdown
        drawdown = (self.max_portfolio_value - self.portfolio_value) / self.max_portfolio_value
        
        risk_features = [vix / 100.0, btc_sentiment, tsla_sentiment, drawdown]
        
        # Combine all features
        state = np.array(historical_features + portfolio_features + risk_features, dtype=np.float32)
        
        return state
    
    def _update_portfolio(self):
        """Update portfolio value based on current weights and market prices"""
        
        # Get current prices
        current_prices = []
        for asset in self.assets:
            price = float(self.data.iloc[self.current_step][f'{asset}_Close'])
            current_prices.append(price)
        
        # Calculate portfolio value (excluding cash which maintains value)
        asset_values = []
        for i, asset in enumerate(self.assets):
            asset_values.append(self.weights[i] * self.portfolio_value)
        
        # Cash value
        cash_value = self.weights[-1] * self.portfolio_value
        
        # Calculate returns for each asset
        if self.current_step > 0:
            returns = []
            for i, asset in enumerate(self.assets):
                prev_price = float(self.data.iloc[self.current_step - 1][f'{asset}_Close'])
                curr_price = float(self.data.iloc[self.current_step][f'{asset}_Close'])
                returns.append((curr_price - prev_price) / prev_price)
            
            # Update portfolio value
            new_portfolio_value = cash_value  # Cash maintains value
            for i, ret in enumerate(returns):
                new_portfolio_value += asset_values[i] * (1 + ret)
            
            self.portfolio_value = new_portfolio_value
            
            # Update max portfolio value for drawdown calculation
            self.max_portfolio_value = max(self.max_portfolio_value, self.portfolio_value)
            
            # Track history
            self.portfolio_history.append(self.portfolio_value)
            
            # Calculate period return
            period_return = (self.portfolio_value - self.portfolio_history[-2]) / self.portfolio_history[-2]
            self.returns_history.append(period_return)
    
    def _calculate_transaction_costs(self, old_weights: np.ndarray, new_weights: np.ndarray) -> float:
        """Calculate proportional transaction costs"""
        
        # Calculate weight changes
        weight_changes = np.abs(new_weights - old_weights)
        
        # Transaction cost is proportional to the amount traded
        total_traded = np.sum(weight_changes) / 2  # Divide by 2 to avoid double counting
        transaction_cost = total_traded * self.transaction_cost * self.portfolio_value
        
        return transaction_cost
    
    def _calculate_reward(self, transaction_cost: float) -> float:
        """
        Risk-adjusted reward using dynamic lambda_t and CVaR penalty.
        R_t = Return_t - cost_penalty - lambda_t * CVaR_alpha(rolling losses)
        """

        if len(self.returns_history) == 0:
            self.lambda_history.append(0.0)
            return 0.0

        # Current period return
        period_return = self.returns_history[-1]

        # Transaction cost penalty
        cost_penalty = transaction_cost / max(self.portfolio_value, 1e-8)

        # Compute rolling losses (negative returns)
        window = min(self.cvar_window, len(self.returns_history))
        recent_returns = np.array(self.returns_history[-window:])
        losses = -recent_returns
        cvar = compute_cvar(losses, alpha=self.cvar_confidence)

        # Compute lambda_t via RAN or heuristic
        lambda_t = self._compute_lambda_t()
        self.lambda_history.append(lambda_t)

        # Risk-adjusted reward
        reward = float(period_return - cost_penalty - lambda_t * cvar)
        return reward

    def _compute_lambda_t(self) -> float:
        """Compute dynamic risk aversion coefficient lambda_t."""
        current_data = self.data.iloc[self.current_step]
        vix = float(current_data.get('VIX', 20.0))
        btc_sent = float(current_data.get('BTC_Sentiment', 0.0))
        tsla_sent = float(current_data.get('TSLA_Sentiment', 0.0))
        drawdown = (self.max_portfolio_value - self.portfolio_value) / max(self.max_portfolio_value, 1e-8)

        if self.ran is not None and torch is not None:
            with torch.no_grad():
                x = torch.tensor([vix / 100.0, btc_sent, tsla_sent, drawdown], dtype=torch.float32).unsqueeze(0)
                lam = float(self.ran(x).item())
        else:
            # Heuristic: higher VIX, more negative sentiment, larger drawdown => larger lambda
            neg_sent = -0.5 * (btc_sent + tsla_sent)  # penalize negative sentiment
            base = 0.5 * (vix / 50.0) + 0.3 * max(0.0, neg_sent) + 0.2 * drawdown
            lam = base
        # Clamp to [lambda_min, lambda_max]
        lam = float(np.clip(lam, self.lambda_min, self.lambda_max))
        return lam
    
    def _get_info(self) -> Dict:
        """Get additional information about current state"""
        
        info = {
            'portfolio_value': self.portfolio_value,
            'weights': self.weights.copy(),
            'step': self.current_step,
            'total_return': (self.portfolio_value - self.initial_balance) / self.initial_balance,
            'max_drawdown': (self.max_portfolio_value - self.portfolio_value) / self.max_portfolio_value,
            'lambda_t': self.lambda_history[-1] if len(self.lambda_history) > 0 else 0.0
        }
        
        if len(self.returns_history) > 0:
            returns_array = np.array(self.returns_history)
            info['sharpe_ratio'] = np.mean(returns_array) / (np.std(returns_array) + 1e-8) * np.sqrt(252)
            info['volatility'] = np.std(returns_array) * np.sqrt(252)
        
        return info
    
    def render(self, mode='human'):
        """Render the environment state"""
        
        if mode == 'human':
            print(f"Step: {self.current_step}")
            print(f"Portfolio Value: ${self.portfolio_value:,.2f}")
            print(f"Weights: {self.weights}")
            print(f"Total Return: {((self.portfolio_value - self.initial_balance) / self.initial_balance) * 100:.2f}%")
            print("-" * 50)