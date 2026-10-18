import math
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

ticker = "AAPL"
data = yf.Ticker(ticker).history(period="5y")
close = data["Close"]
log_ret = np.log(close / close.shift(1)).dropna()   
r = log_ret.to_numpy()                              
n = len(r)

# Standardise
z = (r - r.mean()) / r.std(ddof=1)


skew = np.mean(z**3)                  
excess_kurtosis = np.mean(z**4) - 3  

# Jarque-Bera test
jb = n / 6 * (skew**2 + excess_kurtosis**2 / 4)
p_value = math.exp(-jb / 2)           # chi^2 , F=2=deg of freedom


def tail_prob(x):
    return math.erfc(x / math.sqrt(2))


observed_3sd = np.mean(np.abs(z) > 3)
normal_3sd = tail_prob(3)

biggest_idx = np.argmax(np.abs(z))           # position of the most extreme day
biggest = abs(z[biggest_idx])
biggest_date = log_ret.index[biggest_idx]    # the date of that day
biggest_move = np.expm1(r[biggest_idx])      # the ordinary percentage change that day
years_between = 1 / (tail_prob(biggest) * 252)

print(f"Number of daily returns:     {n}")
print(f"Skewness:                    {skew:.3f}   (normal: 0)")
print(f"Excess kurtosis:             {excess_kurtosis:.3f}   (normal: 0)")
print(f"Jarque-Bera statistic:       {jb:.1f}   p-value: {p_value:.2e}")
print()
print(f"Days beyond 3 standard deviations:  observed {observed_3sd:.2%}   normal model predicts {normal_3sd:.2%}")
print(f"Biggest single-day move:     {biggest:.1f} standard deviations, on {biggest_date.date()} ({biggest_move:+.1%})")
print(f"A normal model would produce a day that extreme about once every {years_between:.2e} years")

# Plot real returns vs the normal curve
x = np.linspace(-8, 8, 400)
normal_pdf = np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

plt.figure(figsize=(9, 5))
plt.hist(z, bins=80, range=(-8, 8), density=True, alpha=0.6, label="AAPL daily returns (standardised)")
plt.plot(x, normal_pdf, color="red", linewidth=2, label="normal distribution")
plt.yscale("log")
plt.ylim(1e-4, 1)
plt.xlabel("Standard deviations from the mean")
plt.ylabel("Density (log scale)")
plt.title("Do real returns follow a normal distribution?")
plt.legend()
plt.savefig("returns_vs_normal.png", dpi=150)
print("\nSaved plot to returns_vs_normal.png")