# Portfolio Risk Analytics Dashboard

A professional-grade portfolio risk analysis tool built with Python and Streamlit.
Designed to demonstrate institutional-quality risk modelling for roles in banking,
asset management, and quantitative finance.

**Live layout:** Fully static — all controls (assets, weights, parameters) are
visible inline on the page. No collapsible sidebar.

---

## What This Dashboard Does

| Feature | Detail |
|---|---|
| **Data** | Historical daily adjusted prices via Yahoo Finance (yfinance) |
| **Assets** | Canadian ETFs · Canadian bank stocks · US ETFs and equities |
| **Risk Metrics** | Historical VaR, Parametric VaR, Max Drawdown, Rolling Volatility, Sharpe, Sortino, Calmar |
| **Simulation** | Bootstrapped Monte Carlo with P5/P25/P50/P75/P95 fan chart |
| **Correlation** | Pairwise Pearson matrix heatmap |
| **Export** | CSV (full time-series + stats) · PDF summary report |

---

## Methodology

### 1. Daily Returns
Simple percentage change on adjusted close prices:
```
r_t = (P_t − P_{t-1}) / P_{t-1}
```

### 2. Portfolio Returns
Weighted sum of asset returns using user-defined weights (normalised to 1):
```
r_portfolio = Σ w_i · r_i
```

### 3. Historical Value at Risk (VaR)
Non-parametric method — no distributional assumptions. Sort the empirical
daily return distribution; VaR at confidence *c* is the loss at the (1−c) quantile:
```
VaR_hist(c) = −Quantile(r_portfolio, 1−c)
```
Interpretation: "With 95% confidence, we do not expect to lose more than X%
on any given trading day."

### 4. Parametric VaR (Variance-Covariance)
Assumes returns are normally distributed:
```
VaR_para(c) = −(μ + z_c · σ)
```
where μ = mean daily return, σ = daily standard deviation,
z_c = standard normal quantile at confidence c (e.g. −1.645 for 95%).

### 5. Component VaR
Marginal contribution of each asset to total portfolio VaR:
```
CVaR_i = w_i · (Σw)_i / σ_p · (−z_c)
```
Sum of component VaRs equals total parametric VaR.

### 6. Maximum Drawdown
Peak-to-trough percentage decline over the full history:
```
DD_t   = (NAV_t − Peak_t) / Peak_t
MaxDD  = min(DD_t)
```

### 7. Rolling Volatility
Annualised standard deviation over a rolling window of W days:
```
σ_roll(t) = std(r_{t-W:t}) × √252
```

### 8. Monte Carlo Simulation (Bootstrapped)
Resamples with replacement from the historical return series, preserving
empirical fat tails and skewness without a parametric assumption.
```
NAV_t = NAV_0 × Π(1 + r̃_s)    for s = 1..t
```
where each r̃_s is drawn independently from the historical return pool.

---

## Project Structure

```
risk_dashboard/
│
├── app.py                      ← Main Streamlit app (entry point)
│
├── utils/
│   ├── data_loader.py          ← yfinance download + caching
│   ├── risk_metrics.py         ← VaR, drawdown, vol, Sharpe, Sortino, Calmar
│   ├── monte_carlo.py          ← Bootstrapped Monte Carlo engine
│   └── export.py               ← CSV + PDF report generation
│
├── components/
│   ├── charts.py               ← All Plotly visualisations
│   └── __init__.py
│
├── .streamlit/
│   └── config.toml             ← Dark theme configuration
│
├── requirements.txt
└── README.md
```

---

## Preloaded Example Portfolio

| Ticker | Name | Weight |
|---|---|---|
| XEQT.TO | iShares Core Equity ETF Portfolio | 25% |
| VFV.TO  | Vanguard S&P 500 ETF (CAD)         | 20% |
| XIU.TO  | iShares S&P/TSX 60 ETF             | 15% |
| ZEB.TO  | BMO Equal Weight Banks ETF         | 15% |
| TD.TO   | Toronto-Dominion Bank              | 15% |
| RY.TO   | Royal Bank of Canada               | 10% |

---

## Running Locally

### Prerequisites
- Python 3.10 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/risk-dashboard.git
cd risk-dashboard

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Deploying to Streamlit Cloud (Free, ~5 minutes)

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit — Risk Analytics Dashboard"

# Create a new repo on github.com then:
git remote add origin https://github.com/YOUR_USERNAME/risk-dashboard.git
git branch -M main
git push -u origin main
```

### Step 2 — Sign up / log in to Streamlit Cloud

Go to **https://share.streamlit.io** and sign in with GitHub.

### Step 3 — Deploy

1. Click **"New app"**
2. Fill in:
   - **Repository:** `YOUR_USERNAME/risk-dashboard`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Click **"Deploy!"**

Streamlit Cloud auto-detects `requirements.txt`, installs dependencies,
and publishes your app at:
```
https://YOUR_USERNAME-risk-dashboard-app-XXXXX.streamlit.app
```

### Step 4 — Add to your résumé / LinkedIn

Your app is publicly accessible. Paste the URL directly into your profile.

> **Note:** The free tier supports unlimited public apps. Data fetches are
> cached for 1 hour per session — no API keys required.

---

## Customisation Guide

### Adding new assets
Edit `utils/data_loader.py` → `ASSET_UNIVERSE`:
```python
"ENB.TO": "Enbridge Inc.",
"SU.TO":  "Suncor Energy",
```

### Changing the default portfolio
Edit `app.py` → `DEFAULT_ASSETS` and `DEFAULT_WEIGHTS`.

### Adding a new risk metric
1. Write a pure function in `utils/risk_metrics.py`
2. Import and call it in `app.py`
3. Display it in the KPI strip or metrics table section

### Switching Monte Carlo to GBM (parametric)
Replace the bootstrapping in `utils/monte_carlo.py` with:
```python
mu    = port_returns.mean()
sigma = port_returns.std()
draws = rng.normal(mu, sigma, size=(horizon, n_simulations))
```

---

## Dependencies

| Library | Purpose |
|---|---|
| streamlit  | Web framework / UI |
| yfinance   | Historical price data |
| pandas     | Data manipulation |
| numpy      | Numerical calculations |
| scipy      | Statistical functions |
| plotly     | Interactive charts |
| reportlab  | PDF report generation |

---

## Limitations & Disclaimer

- **Historical data only** — past performance does not predict future results.
- **VaR limitations** — VaR does not capture losses beyond the threshold (tail risk).
  Use alongside CVaR / Expected Shortfall for a fuller picture.
- **No transaction costs** — returns do not account for bid-ask spreads or commissions.
- **For illustrative purposes only** — this tool does not constitute investment advice.

---

## Résumé Talking Points

> "Built a full-stack portfolio risk analytics dashboard in Python/Streamlit that
> calculates historical and parametric Value at Risk at 95% and 99% confidence,
> maximum drawdown, rolling volatility, Sharpe/Sortino/Calmar ratios, and
> bootstrapped Monte Carlo simulations across a multi-asset Canadian equity
> portfolio. Deployed publicly on Streamlit Cloud."

**Skills demonstrated:** Python · pandas · numpy · scipy · Plotly · risk modelling ·
VaR methodology · Monte Carlo simulation · data visualisation · Streamlit · yfinance
