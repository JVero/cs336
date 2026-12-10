import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
import matplotlib.colors
df = pd.read_excel("figures/lr_sweep/val_history_by_run.xlsx")

label = lambda lr, seed: f"{lr}_{seed}"

sns.lineplot(data=df, x="step", y="val/reward", hue=df["lr"].astype(str))
plt.savefig("figures/lr_sweep/val_rewards")
plt.gcf().clear()
df = pd.read_excel("figures/lr_sweep/final_val_by_run.xlsx")
sns.scatterplot(data=df, x="final_val_reward", y="final_val_format", hue=df["lr"].astype(str))
plt.xlabel("Final validation reward")
plt.ylabel("Final validation format")
plt.savefig("figures/lr_sweep/scatter")

plt.gcf().clear()
sns.scatterplot(data=df, x="lr", y="final_val_reward", hue=df["lr"].astype(str)).semilogx()
plt.xlabel("Learning rate")
plt.ylabel("Final validation reward")
plt.savefig("figures/lr_sweep/lr_vs_val")
