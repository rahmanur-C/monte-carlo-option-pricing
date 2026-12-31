import math
import numpy as np
import matplotlib.pyplot as plt

S0 = 100.0     # current stock price
K = 100.0      # strike
r = 0.04       # risk free interest rate
sigma = 0.28   # volatility Apple, approx
T = 1.0        # time option expires , YEArs


def norm_cdf(x):

    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes_call(S0, K, r, sigma, T):
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def mc_call(n_paths, rng):
    Z = rng.standard_normal(n_paths)
    S_T = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.maximum(S_T - K, 0.0)             
    discounted = math.exp(-r * T) * payoff        
    price = discounted.mean()
    std_error = discounted.std(ddof=1) / np.sqrt(n_paths)
    return price, std_error



exact = black_scholes_call(S0, K, r, sigma, T)
rng = np.random.default_rng(42)
price, se = mc_call(1_000_000, rng)

print(f"Black-Scholes (exact): {exact:.4f}")
print(f"Monte Carlo:           {price:.4f} +/- {se:.4f}")
print(f"Difference:            {abs(price - exact):.4f}  ({abs(price - exact) / se:.2f} standard errors)")


sizes = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
repeats = 200
rms_errors = []
for n in sizes:
    errors = [mc_call(n, rng)[0] - exact for _ in range(repeats)]
    rms_errors.append(np.sqrt(np.mean(np.square(errors))))

slope, intercept = np.polyfit(np.log(sizes), np.log(rms_errors), 1)
print(f"\nFitted slope of log(error) vs log(N): {slope:.3f}   (theory: -0.5)")

plt.figure(figsize=(8, 5))
plt.loglog(sizes, rms_errors, "o-", label="measured error")
plt.loglog(sizes, rms_errors[0] * np.sqrt(sizes[0] / np.array(sizes)), "--", label=r"$1/\sqrt{N}$ reference")
plt.xlabel("Number of paths N")
plt.ylabel("Typical error in option price")
plt.title("Monte Carlo error vs number of paths")
plt.legend()
plt.savefig("convergence.png", dpi=150)
print("Saved plot to convergence.png")
