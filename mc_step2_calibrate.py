import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

ticker = "AAPL"
data = yf.Ticker(ticker).history(period="5y")
close = data["Close"]

# Log return = ln(today's price / yesterday's price). 
log_ret = np.log(close / close.shift(1)).dropna()

sigma_daily = log_ret.std()              # spread of the daily log returns
sigma = sigma_daily * np.sqrt(252)       # annualise: variance, spread grows as sqrt(time)

print(f"Estimated daily volatility:  {sigma_daily:.4f}")
print(f"Estimated annual volatility: {sigma:.4f}")

# assume a drift.
mu = 0.07

S0 = float(close.iloc[-1])   # start from Apple's latest real price
T = 1.0                      # one year
steps = 252
n_paths = 100_000
dt = T / steps

rng = np.random.default_rng(42)

S = np.full(n_paths, S0)
for _ in range(steps):
    Z = rng.standard_normal(n_paths)
    S = S * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
# After the loop, S holds the 100,000 simulated prices one year from now.

theory_mean = S0 * np.exp(mu * T)                        # expected price
theory_median = S0 * np.exp((mu - 0.5 * sigma**2) * T)   # middle price
theory_logsd = sigma * np.sqrt(T)                        # spread of ln(S_T / S0)

sim_mean = S.mean()
std_error = S.std(ddof=1) / np.sqrt(n_paths)   # how uncertain the simulated mean is

print()
print(f"Mean price:     simulated {sim_mean:.2f} +/- {std_error:.2f}   theory {theory_mean:.2f}")
print(f"Median price:   simulated {np.median(S):.2f}   theory {theory_median:.2f}")
print(f"SD of ln(S/S0): simulated {np.log(S / S0).std():.4f}   theory {theory_logsd:.4f}")

x = np.linspace(S.min(), np.percentile(S, 99.9), 500)
mean_log = np.log(S0) + (mu - 0.5 * sigma**2) * T
sd_log = sigma * np.sqrt(T)
pdf = np.exp(-(np.log(x) - mean_log) ** 2 / (2 * sd_log**2)) / (x * sd_log * np.sqrt(2 * np.pi))

plt.figure(figsize=(9, 5))
plt.hist(S, bins=150, range=(x[0], x[-1]), density=True, alpha=0.6, label="100,000 simulated prices")
plt.plot(x, pdf, color="red", linewidth=2, label="theory (lognormal)")
plt.xlabel("Price after 1 year")
plt.ylabel("Density")
plt.title("Simulated terminal prices vs theory")
plt.legend()
plt.savefig("terminal_dist.png", dpi=150)
print("\nSaved plot to terminal_dist.png")