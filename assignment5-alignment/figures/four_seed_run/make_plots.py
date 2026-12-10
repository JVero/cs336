from matplotlib import pyplot as plt
import pandas as pd
from pathlib import Path
def make_plot(fpath: str, data_name: str, plotfname):
    plt.gcf().clear()
    df = pd.read_excel(Path("figures/four_seed_run/") / fpath)
    plt.plot(df["Step"], df["Mean"])
    plt.fill_between(df["Step"], df["LoCI"], df["HiCI"], alpha=0.2)
    plt.title(f"{data_name} with 95% confidence intervals")
    plt.xlabel("Step")
    plt.savefig(Path("figures/four_seed_run/") / plotfname)

if __name__ == "__main__":
    files = [
        ("train_entropy.xlsx", "Entropy"),
        ("train_gradnorm.xlsx", "GradNorm"),
        ("train_loss.xlsx", "Training Loss"),
        ("train_reward_format.xlsx", "Training Format - Reward"),
        ("train_reward.xlsx", "Training Reward"),
        ("val_average_response_length.xlsx", "Average Response Length"),
        ("val_format_reward.xlsx", "Val Format - Reward"),
        ("val_rewards.xlsx", "Val Reward"),
    ]
    for path, title in files:
        of_name = title.lower().replace(" ", "_").replace("-", "_")
        make_plot(path, title, of_name)