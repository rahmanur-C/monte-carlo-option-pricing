# Monte Carlo Option Pricing

A Python project that simulates stock prices with geometric Brownian motion (GBM), prices a European call option by Monte Carlo, checks the result against the exact Black-Scholes formula, and tests whether real stock returns follow the model's normality assumption.

It is a learning project. The results below were produced on 18 October 2026 from five years of daily Apple (AAPL) prices downloaded with `yfinance`, so numbers that depend on live data will shift slightly if you rerun it.

## Model

$$S_{t+\Delta t} = S_t \exp\left[\left(\mu - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right], \quad Z \sim N(0,1)$$

## Scripts

| Script | What it does |
|---|---|
| `mc_step1_paths.py` | Simulates 20 example price paths |
| `mc_step2_calibrate.py` | Estimates volatility from AAPL data, simulates 100,000 paths and checks the results against theory |
| `mc_step3_option.py` | Prices a European call by Monte Carlo, compares it with Black-Scholes and measures how the error shrinks as paths increase |
| `mc_step4_normality.py` | Tests the model's normality assumption on real AAPL returns |

## Results

| Check | Result |
|---|---|
| Estimated annual volatility (AAPL, 5 years) | 0.2794 |
| Simulated vs theoretical price after 1 year (100,000 paths) | Mean 368.61 ± 0.33 vs 368.36; median 354.22 vs 354.26 |
| European call (S0 = K = 100, r = 4%, σ = 28%, T = 1 year) | Monte Carlo 12.9916 ± 0.0206 (1,000,000 paths) vs Black-Scholes 12.9867, 0.24 standard errors apart |
| Error vs number of paths | Log-log slope −0.495 (theory: −0.5) |
| Normality of AAPL daily returns (1,254 returns) | Skewness 0.166, excess kurtosis 5.71, Jarque-Bera p-value ≈ 0 |
| Extreme days | 1.20% of days beyond 3 standard deviations, vs 0.27% for a normal distribution |
| Largest move | +15.3% on 9 April 2025 (8.1 standard deviations) |

![Simulated price paths](paths.png)
![Simulated terminal prices vs theory](terminal_dist.png)
![Monte Carlo error vs number of paths](convergence.png)
![Real returns vs the normal distribution](returns_vs_normal.png)

## Limitations

- The model assumes constant volatility and normally distributed shocks. Stage 4 shows real returns have fat tails, and the largest move in the sample (9 April 2025) followed an unusually volatile few days around a policy announcement, so the model understates extreme moves.
- Stage 3 checks the Monte Carlo method against the formula within the same model. It does not test the model against real option prices.
- The drift (mu = 7%) is assumed, because it cannot be estimated reliably from a few years of data. Option pricing uses the risk-free rate instead.
- One stock only, no jumps, no stochastic volatility, and the option parameters are illustrative.

## Run

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python3 mc_step1_paths.py

Replace the last script name with any of the other three to run them.
