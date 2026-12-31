import numpy as np
import matplotlib.pyplot as plt

S0 = 100.0       # starting price
mu = 0.07        # expected annual return 
sigma = 0.25     # annual volatility 
T = 1.0          # 1 year
steps = 252      # trading days per anum
n_paths = 20     # n random futures 

dt = T / steps   

rng = np.random.default_rng(42)

# Z is  Z~X(0,1)
Z = rng.standard_normal((n_paths, steps))

# model:  S(t+Δt) = S(t) · exp[ (μ − ½σ²)Δt + σ√Δt · Z ],   Z ~ N(0, 1)
#   (mu - 0.5*sigma**2)*dt   -> drift with correction 
#   sigma*sqrt(dt)*Z         -> prop volatility
log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

paths = S0 * np.exp(np.cumsum(log_returns, axis=1))

paths = np.hstack([np.full((n_paths, 1), S0), paths])

print("Shape of paths (paths x days+1):", paths.shape)
print("Final prices of the first 5 paths:", np.round(paths[:5, -1], 2))

plt.figure(figsize=(9, 5))
plt.plot(paths.T, linewidth=0.8)   
plt.xlabel("Trading day")
plt.ylabel("Price")
plt.title("20 simulated price paths (geometric Brownian motion)")
plt.text(0.02, 0.96,
         r"$S_{t+\Delta t} = S_t \, \exp\left[\left(\mu - \frac{1}{2}\sigma^2\right)\Delta t + \sigma \sqrt{\Delta t} \, Z\right]$",
         transform=plt.gca().transAxes, fontsize=12, va="top")
plt.savefig("paths.png", dpi=150)
print("Saved plot to paths.png")
