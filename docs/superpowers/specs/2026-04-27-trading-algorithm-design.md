# Trading Algorithm Design — NIFTY 50 Weekly ML Strategy

**Date:** 2026-04-27
**Asset Class:** Indian Equities — NIFTY 50 constituents
**Frequency:** Weekly (position held ~1 week)
**Direction:** Long only (delivery-based)

---

## 1. Objective

Build a Jupyter notebook that:
1. Implements an algorithmic trading strategy combining technical indicators, financial metrics, and classical ML
2. Explains how the strategy works at each step
3. Identifies and quantifies risks
4. Backtests on 10 years of NIFTY 50 data (2015–2025)
5. Models the full Indian cost stack (brokerage, STT, exchange charges, SEBI fee, GST, stamp duty)
6. Demonstrates superior risk-adjusted returns vs. indicator-only and buy-and-hold benchmarks

---

## 2. Notebook Structure

```
Section 0  — Setup & Imports
Section 1  — Data Acquisition
Section 2  — Technical Indicators & Financial Metrics
Section 3  — Baseline: Indicator-Only Strategy
Section 4  — ML Layer: Signal Generation, Filtering & Position Sizing
Section 5  — Vectorized Backtesting
Section 6  — Real-World Cost Model
Section 7  — Results Comparison & Discussion
```

Each section maps directly to an assignment question. Markdown cells explain the "why" before each code cell.

---

## 3. Data Layer

**Source:** `yfinance` Python library
- Weekly OHLCV for all 50 NIFTY constituents: 2015-01-01 to 2025-12-31
- Index data: `^NSEI` weekly close (used as market-regime filter)
- Financial metrics: `yfinance` `.info` dict per ticker (P/E, EPS growth, D/E ratio, ROE)

**Universe:** NIFTY 50 tickers as of April 2026. Survivorship bias is acknowledged as a limitation.

**Data cleaning:**
- Forward-fill missing weekly bars (holidays, trading halts)
- Drop any ticker with >10% missing bars over the full period
- Align all tickers to the same weekly date index

---

## 4. Feature Engineering

### 4.1 Technical Indicators (computed per ticker, per week)

| Feature | Parameters | Rationale |
|---------|-----------|-----------|
| RSI | 14-period | Momentum, overbought/oversold |
| MACD line | 12/26 EMA | Trend direction |
| MACD signal | 9-period EMA of MACD | Crossover signal |
| MACD histogram | MACD − signal | Momentum acceleration |
| Bollinger %B | 20-period, 2σ | Price position in volatility band |
| ATR | 14-period | Absolute volatility |
| ATR % | ATR / close | Normalised volatility |
| ADX | 14-period | Trend strength (filter choppy markets) |
| OBV | cumulative | Volume-price confirmation |
| EMA 20 | — | Short-term trend |
| EMA 50 | — | Medium-term trend |
| EMA cross | EMA20 > EMA50 | Binary trend direction |
| 52w high % | (close / 52w high) − 1 | Breakout proximity |
| Weekly return | (close / prev_close) − 1 | Raw momentum |

All indicators computed with `pandas-ta` or `ta` library to avoid manual errors.

### 4.2 Financial Metrics (per ticker, static per quarter)

| Feature | Source |
|---------|--------|
| P/E ratio | yfinance .info |
| EPS growth YoY | yfinance .info |
| Debt/Equity ratio | yfinance .info |
| Return on Equity (ROE) | yfinance .info |

Financial metrics are merged into the weekly feature table and forward-filled between quarterly updates.

### 4.3 Target Label

```
y = 1  if next_week_close > this_week_close * 1.005  (>0.5% gain)
y = 0  otherwise
```

The 0.5% threshold filters noise and avoids labelling negligible moves as signals.

---

## 5. ML Architecture

Three models operate in sequence each week:

### Model 1 — Random Forest Classifier (Signal Generation)
- **Input:** All indicator + financial features (normalised)
- **Output:** `signal` ∈ {0, 1} + `rf_proba` (probability of class 1)
- **Purpose:** Primary buy signal per stock
- **Hyperparams:** n_estimators=200, max_depth=6, class_weight='balanced'

### Model 2 — XGBoost Classifier (Signal Filtering)
- **Input:** All features + `rf_proba`
- **Output:** `filtered_signal` ∈ {0, 1} + `xgb_proba`
- **Purpose:** Meta-filter — only passes signals where both models agree with high confidence (threshold: `xgb_proba > 0.60`)
- **Hyperparams:** n_estimators=200, max_depth=4, learning_rate=0.05

### Model 3 — XGBoost Regressor (Position Sizing)
- **Input:** All features (for stocks where `filtered_signal = 1`)
- **Output:** `expected_return` (continuous, next-week return estimate)
- **Purpose:** Rank filtered stocks; allocate more capital to higher-confidence picks
- **Position sizing:** Softmax of expected returns across selected stocks, capped at 10% per stock, max 5 stocks per week

### Walk-Forward Split (no lookahead bias)
- Train: 2015–2021 (7 years)
- Test: 2022–2025 (3 years)
- Models are retrained annually on expanding window

---

## 6. Baseline Strategy (Indicator-Only)

For direct comparison, a rule-based strategy using indicators alone:
- **Buy signal:** RSI < 60 AND MACD histogram > 0 AND ADX > 20 AND EMA20 > EMA50
- **Position sizing:** Equal weight across all triggered stocks (max 5)
- Same weekly rebalancing cadence as ML strategy

This establishes the benchmark the ML strategy must beat.

---

## 7. Vectorized Backtesting

**Engine:** Pandas/NumPy vectorized — no loop-based order simulation.

**Mechanics:**
- Start capital: ₹10,00,000
- Each week: enter top-5 filtered stocks at Monday open, exit following Monday open
- Portfolio weights updated weekly
- Transaction costs applied on every entry and exit
- No margin, no shorting, no leverage

**Performance Metrics:**
| Metric | Formula |
|--------|---------|
| CAGR | `(final_value / initial_value)^(1/years) - 1` |
| Sharpe Ratio | `mean(weekly_returns) / std(weekly_returns) * sqrt(52)` |
| Max Drawdown | `max((peak - trough) / peak)` |
| Win Rate | `weeks_positive / total_weeks` |
| Calmar Ratio | `CAGR / abs(Max Drawdown)` |

Three equity curves plotted on one chart:
1. Buy & Hold NIFTY 50 (^NSEI)
2. Indicator-Only Strategy
3. ML-Enhanced Strategy (cost-adjusted)

---

## 8. Real-World Cost Model

Full Indian cost stack applied on **every buy and every sell**:

| Cost Component | Rate | Applied On |
|---------------|------|-----------|
| Brokerage | ₹20 flat per order | Each order |
| STT | 0.1% | Total turnover (delivery) |
| NSE Exchange charges | 0.00322% | Total turnover |
| SEBI turnover fee | 0.0001% | Total turnover |
| GST | 18% | Brokerage + exchange charges |
| Stamp duty | 0.015% | Buy-side turnover only |

**Effective round-trip cost:** ~0.25–0.30% per trade.

The notebook plots:
- Cost-naive vs. cost-adjusted equity curves
- Total cost paid over backtest period
- Cost drag on CAGR (cost-naive CAGR minus cost-adjusted CAGR)

---

## 9. Risk Analysis (What Can Go Wrong)

Addressed explicitly in notebook markdown:

1. **Survivorship bias** — using current NIFTY 50 constituents; delisted stocks excluded
2. **Overfitting** — walk-forward split used; SHAP feature importances shown to check for spurious features
3. **Lookahead bias** — all features computed using only data available at signal time
4. **Market regime change** — strategy may underperform in prolonged bear markets (2020 crash test shown)
5. **Liquidity risk** — NIFTY 50 stocks are large-cap, liquidity is high; slippage assumed minimal
6. **Cost underestimation** — actual brokerage may vary; sensitivity analysis with 2× costs shown
7. **Label noise** — 0.5% threshold chosen to reduce but not eliminate noisy labels
8. **Data quality** — corporate actions (splits, dividends) handled via yfinance adjusted prices

---

## 10. Why Better Than Public Indicators

The notebook directly answers this with:
1. **Sharpe ratio comparison table** — ML vs. indicator-only vs. buy-and-hold
2. **ADX filter test** — show that adding ML on top of ADX > 20 filter alone improves win rate by X%
3. **SHAP values plot** — shows which features the model actually uses (often non-obvious combinations)
4. **Drawdown comparison** — ML's position sizing reduces max drawdown vs. equal-weight indicator strategy

---

## 11. Libraries

```
yfinance         — data download
pandas, numpy    — data manipulation
pandas-ta        — technical indicators
scikit-learn     — Random Forest, preprocessing, metrics
xgboost          — XGBoost classifier and regressor
shap             — model explainability
matplotlib, seaborn — visualisation
jupyter          — notebook runtime
```

---

## 12. Risks & Limitations Summary

| Risk | Mitigation in Notebook |
|------|----------------------|
| Survivorship bias | Documented; marked as acknowledged limitation |
| Overfitting | Walk-forward split, SHAP review |
| Transaction cost underestimation | Sensitivity analysis at 2× costs |
| Regime change | 2020 crash period highlighted in results |
| Lookahead bias | Strict temporal feature construction |
