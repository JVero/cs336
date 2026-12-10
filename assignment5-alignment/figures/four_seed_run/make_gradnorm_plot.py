from matplotlib import pyplot as plt
import pandas as pd


df = pd.read_csv("figures/four_seed_run/gradnorm.csv")
plt.plot(df["Step"], df["Mean"])
plt.fill_between(df["Step"], df["LoCI"], df["HiCI"], alpha=0.2)
plt.title("GradNorm with 95% confidence intervals")
plt.xlabel("Step")
plt.show()
