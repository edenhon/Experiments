import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.colors import Normalize

print("Current working directory:", os.getcwd())

# =========================
# 1. Load Data
# =========================
file_path = os.path.join(os.getcwd(), "summary_metrics.csv")
df = pd.read_csv(file_path)
frameworks = df["framework"].dropna().unique()

# Ensure numeric
df["tokens"] = pd.to_numeric(df["tokens"], errors="coerce")
df["cost"] = pd.to_numeric(df["cost"], errors="coerce")
df["latency"] = pd.to_numeric(df["latency"], errors="coerce")

# =========================
# 2. Aggregate framework, Number of Run and (Mean)
# =========================

avg_metrics = (
    df.groupby("framework")
    .agg(
        runs=("framework", "count"),
        tokens=("tokens", "mean"),
        cost=("cost", "mean"),
        latency=("latency", "mean")
    )
)

# Save
avg_metrics.to_csv("avg_metrics.csv", index=False)

# =========================
# 3. Statistical Analysis
# =========================
stats_metrics = (
    df.groupby("framework")[["tokens", "cost", "latency"]]
    .agg(["mean", "std", "var"])
)

# Flatten multi-index columns
stats_metrics.columns = [
    f"{metric}_{stat}" for metric, stat in stats_metrics.columns
]
stats_metrics = stats_metrics.reset_index()

# =========================
# 4. Consistency Metrics
# =========================
# Coefficient of Variation (CV = std / mean)
stats_metrics["tokens_cv"] = stats_metrics["tokens_std"] / stats_metrics["tokens_mean"]
stats_metrics["cost_cv"] = stats_metrics["cost_std"] / stats_metrics["cost_mean"]
stats_metrics["latency_cv"] = stats_metrics["latency_std"] / stats_metrics["latency_mean"]

# =========================
# 5. Publication-Ready Table
# =========================
table = avg_metrics.merge(
    stats_metrics[[
        "framework",
        "tokens_std",
        "cost_std",
        "latency_std",
        "tokens_cv",
        "cost_cv",
        "latency_cv"
    ]],
    on="framework"
)

# Round for presentation
table = table.round({
    "tokens": 2,
    "cost": 6,
    "latency": 3,
    "tokens_std": 2,
    "cost_std": 6,
    "latency_std": 3,
    "tokens_cv": 3,
    "cost_cv": 3,
    "latency_cv": 3
})

print("\n=== PUBLICATION TABLE ===")
print(table)

# Save
table.to_csv("publication_table.csv", index=False)

# =========================
# 6. Bar Charts
# =========================

# Tokens
plt.figure()
bar_container = plt.bar(table["framework"], table["tokens"])
plt.title("Average Generated-output Token Count by Framework")
plt.xlabel("Framework")
plt.ylabel("Generated-output Tokens")
plt.grid(axis="y", linestyle="--", alpha=0.5)
for bar, value in zip(bar_container, table["tokens"]):
    plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom")
plt.tight_layout()
plt.savefig("chart1_tokens_comparison.png")

# Cost
plt.figure()
bar_container = plt.bar(table["framework"], table["cost"])
plt.title("Average Computational Cost by Framework (USD)")
plt.xlabel("Framework")
plt.ylabel("Computational Cost")
plt.grid(axis="y", linestyle="--", alpha=0.5)
for bar, value in zip(bar_container, table["cost"]):
    plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.6f}", ha="center", va="bottom")
plt.tight_layout()
plt.savefig("chart2_cost_comparison.png")

# Latency
plt.figure()
bar_container = plt.bar(table["framework"], table["latency"])
plt.title("Average Latency by Framework (seconds)")
plt.xlabel("Framework")
plt.ylabel("Latency")
plt.grid(axis="y", linestyle="--", alpha=0.5)
for bar, value in zip(bar_container, table["latency"]):
    plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
plt.tight_layout()
plt.savefig("chart3_latency_comparison.png")



# =====================================================
# 7. Combined Token, Latency, and Cost Comparison (25 Runs, 4D + Pareto)
# =====================================================

df = pd.DataFrame({
    "Framework": table["framework"],
    "tokens": table["tokens"],
    "latency": table["latency"],
    "cost": table["cost"],
})

# =====================================================
# 8. Normalize Cost for Colormap
# =====================================================

norm = Normalize(
    vmin=df["cost"].min(),
    vmax=df["cost"].max()
)

colors = cm.viridis(norm(df["cost"]))

# =====================================================
# 9. Bubble Sizes
# =====================================================

sizes = df["cost"] * 500000

# =====================================================
# 10. Pareto Detection
# Lower Token, Lower Latency, Lower Cost = Better
# =====================================================

pareto = []

for i in range(len(df)):

    dominated = False

    for j in range(len(df)):

        if i == j:
            continue

        better_or_equal = (
            df.iloc[j]["tokens"] <= df.iloc[i]["tokens"] and
            df.iloc[j]["latency"] <= df.iloc[i]["latency"] and
            df.iloc[j]["cost"] <= df.iloc[i]["cost"]
        )

        strictly_better = (
            df.iloc[j]["tokens"] < df.iloc[i]["tokens"] or
            df.iloc[j]["latency"] < df.iloc[i]["latency"] or
            df.iloc[j]["cost"] < df.iloc[i]["cost"]
        )

        if better_or_equal and strictly_better:
            dominated = True
            break

    if not dominated:
        pareto.append(i)

# =====================================================
# 11. Create 3D Figure
# =====================================================

fig = plt.figure(figsize=(11,8))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(
    df["tokens"],
    df["latency"],
    df["cost"],
    c=norm(df["cost"]),
    cmap="viridis",
    s=sizes,
    alpha=0.85
)

# =====================================================
# 12. Labels
# =====================================================

for i, row in df.iterrows():

    ax.text(
        row["tokens"],
        row["latency"],
        row["cost"],
        row["Framework"],
        fontsize=10
    )

# =====================================================
# 13. Highlight Pareto Frameworks
# =====================================================

for idx in pareto:

    ax.scatter(
        df.iloc[idx]["tokens"],
        df.iloc[idx]["latency"],
        df.iloc[idx]["cost"],
        s=sizes[idx] + 250,
        facecolors='none',
        edgecolors='red',
        linewidths=2
    )

# =====================================================
# 14. Axes
# =====================================================

ax.set_xlabel("Average Generated-output Token Count")
ax.set_ylabel("Average Latency (s)")
ax.set_zlabel("Average Computational Cost (USD)")

ax.set_title(
    "Generated-output Token, Computational Cost, and Latency Comparison (25 Runs, 4D + Pareto)",
    fontsize=16
)

# =====================================================
# 15. Color Bar
# =====================================================

cbar = plt.colorbar(
    scatter,
    ax=ax,
    shrink=0.75,
    pad=0.10
)

cbar.set_label("Normalized Computational Cost")

plt.tight_layout()
plt.savefig("chart4_Token_Latency_Cost_4D_Pareto.png")

plt.show()

# =========================
# 16. Interpretive Output
# =========================

print("\n=== INTERPRETATION ===")

best_latency = table.loc[table["latency"].idxmin(), "framework"]
lowest_cost = table.loc[table["cost"].idxmin(), "framework"]

print(f"Fastest framework: {best_latency}")
print(f"Most cost-efficient framework: {lowest_cost}")

most_consistent = table.loc[table["latency_cv"].idxmin(), "framework"]
print(f"Most consistent (lowest latency variability): {most_consistent}")