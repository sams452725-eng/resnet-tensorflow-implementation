"""Plot training error of PlainNet vs ResNet (paper Fig. 6) from CSVLogger outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--models", nargs="+", default=["plain20", "plain56", "resnet20", "resnet56"])
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--out", default="degradation.png")
    a = p.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for m in a.models:
        csv = Path(a.runs) / f"{m}_{a.dataset}" / "history.csv"
        if not csv.exists():
            print(f"skip {m}: {csv} not found")
            continue
        h = pd.read_csv(csv)
        ax = axes[0] if m.startswith("plain") else axes[1]
        ax.plot(h["epoch"], 100 * (1 - h["accuracy"]), "--", label=f"{m} train")
        ax.plot(h["epoch"], 100 * (1 - h["val_accuracy"]), "-", label=f"{m} val")
    for ax, title in zip(axes, ["Plain Net", "ResNet"]):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    axes[0].set_ylabel("error (%)")
    plt.tight_layout()
    plt.savefig(a.out, dpi=150)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
