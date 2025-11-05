# Adaptive Risk-Averse Deep Reinforcement Learning for Portfolio Management

## Project Overview

This repository contains the implementation of **Dynamic Portfolio Rebalancing using Sentiment-Driven Adaptive Risk Aversion (A-DRL)** - a BSc thesis project that introduces a novel two-layer adaptive architecture for portfolio management.

### Core Innovation
- **Dynamic Risk Parameter (λₜ)**: Unlike traditional DRL agents with fixed risk aversion, this system adapts risk tolerance in real-time
- **Sentiment Integration**: Uses market sentiment and VIX data to modulate risk behavior
- **CVaR-Based Risk Management**: Implements Conditional Value-at-Risk for superior tail risk control

## Project Structure

```
├── src/                    # Source code
│   ├── environment/        # Custom OpenAI Gym trading environment
│   ├── agents/            # DRL agents (SAC/TD3)
│   ├── networks/          # Neural networks (RAN, Actor, Critic)
│   ├── data_processing/   # Market data pipeline
│   ├── sentiment/         # NLP sentiment analysis
│   └── utils/             # Utility functions
├── data/                  # Raw and processed data
├── models/                # Trained model checkpoints
├── logs/                  # Training logs and tensorboard
├── notebooks/             # Jupyter notebooks for analysis
├── tests/                 # Unit tests
├── configs/               # Configuration files
└── requirements.txt       # Python dependencies
```

## Assets & Data
- **BTC/USD** (Cryptocurrency)
- **GBP/AUD** (Forex)
- **TSLA** (Stock)
- **VIX Index** (Market fear indicator)
- **News/Social Media** (Sentiment data)

## Key Components

### 1. Risk Aversion Network (RAN)
- Input: [VIX, BTC Sentiment, TSLA Sentiment, Portfolio Drawdown]
- Output: Dynamic risk coefficient λₜ

### 2. Custom Trading Environment
- Multi-asset portfolio simulation
- Realistic transaction costs
- Continuous action space for asset allocation

### 3. CVaR-Enhanced Reward Function
```
R_t = Return_t - λ_t × CVaR_α(Rolling_Losses)
```

## Evaluation Metrics
- **Sharpe Ratio** (Primary)
- **Maximum Drawdown** (Risk)
- **Total Return**
- **λₜ Correlation Analysis**

## Getting Started

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run data collection:
```bash
python src/data_processing/collect_data.py
```

3. Train the model:
```bash
python src/agents/train_agent.py
```

4. Launch the GUI (Tkinter):
```bash
python src/ui/tk_app.py
```

Optional: Streamlit GUI
```bash
python -m streamlit run src/ui/app.py
```

## Thesis Hypothesis
*An A-DRL agent with sentiment-driven dynamic risk parameter will achieve significantly higher risk-adjusted returns and lower maximum drawdown compared to static-risk DRL agents and passive benchmarks.*