
"""
eda.py - Exploratory Data Analysis for FraudLens.

EDA means looking at data before building a machine learning model.
We analyze class balance, transaction amounts, time and correlations.
"""

import os
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data_loader import load_data


# Folder where charts will be saved
FIG_DIR = os.path.join("reports", "figures")


def make_fig_folder():
    """Create the figures folder if it does not exist."""
    os.makedirs(FIG_DIR, exist_ok=True)


# 1. Class Balance Chart
def plot_class_balance(df):
    """Show legitimate and fraud transaction counts."""

    counts = df["Class"].value_counts().sort_index()

    labels = ["Legitimate (0)", "Fraud (1)"]

    plt.figure(figsize=(6, 4))

    plt.bar(
        labels,
        counts.values,
        color=["steelblue", "firebrick"]
    )

    plt.title("Class Distribution")
    plt.ylabel("Number of transactions")

    for i, value in enumerate(counts.values):
        plt.text(i, value, str(value), ha="center", va="bottom")

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIG_DIR, "class_balance.png"),
        dpi=120
    )

    plt.close()


# 2. Transaction Amount Distribution
def plot_amount_distribution(df):
    """Compare normal and fraud transaction amounts."""

    normal = df[df["Class"] == 0]["Amount"]
    fraud = df[df["Class"] == 1]["Amount"]

    plt.figure(figsize=(8, 4))

    plt.hist(
        normal[normal < 500],
        bins=50,
        alpha=0.6,
        label="Legitimate",
        color="steelblue",
        density=True
    )

    plt.hist(
        fraud[fraud < 500],
        bins=50,
        alpha=0.6,
        label="Fraud",
        color="firebrick",
        density=True
    )

    plt.title("Transaction Amount (amounts under 500)")
    plt.xlabel("Amount")
    plt.ylabel("Density")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIG_DIR, "amount_distribution.png"),
        dpi=120
    )

    plt.close()


# 3. Time Distribution Chart
def plot_time_distribution(df):
    """Compare transaction timings."""

    hours = df["Time"] / 3600

    plt.figure(figsize=(8, 4))

    plt.hist(
        hours[df["Class"] == 0],
        bins=48,
        alpha=0.6,
        label="Legitimate",
        color="steelblue",
        density=True
    )

    plt.hist(
        hours[df["Class"] == 1],
        bins=48,
        alpha=0.6,
        label="Fraud",
        color="firebrick",
        density=True
    )

    plt.title("Transactions over Time")
    plt.xlabel("Hours since first transaction")
    plt.ylabel("Density")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIG_DIR, "time_distribution.png"),
        dpi=120
    )

    plt.close()


# 4. Feature Correlation Chart
def plot_correlation_with_class(df):
    """Show correlation of features with fraud class."""

    corr = df.corr()["Class"].drop("Class").sort_values()

    plt.figure(figsize=(8, 7))

    plt.barh(corr.index, corr.values, color="slategray")

    plt.title("Correlation of each feature with Class")
    plt.xlabel("Correlation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIG_DIR, "correlation_with_class.png"),
        dpi=120
    )

    plt.close()


# 5. Amount Summary Table
def print_amount_summary(df):
    """Print transaction amount statistics by class."""

    print("\nAmount statistics by class (0 = legitimate, 1 = fraud):")

    print(
        df.groupby("Class")["Amount"].describe().round(2)
    )


# Main Program
if __name__ == "__main__":

    data = load_data()

    # Remove completely empty rows
    data = data.dropna(how="all")

    data["Class"] = data["Class"].astype(int)

    make_fig_folder()

    plot_class_balance(data)

    plot_amount_distribution(data)

    plot_time_distribution(data)

    plot_correlation_with_class(data)

    print_amount_summary(data)

    print("\nDone. Charts saved in", FIG_DIR)
