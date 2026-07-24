import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. LOAD DATA
# ==========================================
file_path = os.path.join(os.getcwd(), "CombinedExperimentalRuns.csv")
df = pd.read_csv(file_path)

# Expected columns:
# framework
# runs
# avg_tokens
# avg_cost
# avg_latency

# Average coefficient of variation across the three CV metrics
if all(col in df.columns for col in ["tokens_cv", "cost_cv", "latency_cv"]):
    df["avg_CV"] = df[["tokens_cv", "cost_cv", "latency_cv"]].mean(axis=1)

frameworks = df["framework"].unique()

# ==========================================
# 2. REGRESSION FUNCTION
# ==========================================

def safe_filename(text):
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "chart"

def regression_chart(metric, ylabel, title):

    plt.figure(figsize=(9,6))

    for fw in frameworks:

        sub = df[df["framework"] == fw]

        X = sub["runs"].values.reshape(-1,1)
        y = sub[metric].values

        model = LinearRegression()
        model.fit(X,y)

        y_pred = model.predict(X)

        slope = model.coef_[0]
        intercept = model.intercept_
        r2 = model.score(X,y)

        plt.scatter(X,y,s=40)

        plt.plot(
            X,
            y_pred,
            label=f"{fw}: y={slope:.4f}x+{intercept:.4f} (R²={r2:.3f})"
        )

    plt.xlabel("Number of Runs")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{safe_filename(title)}.png")

# ==========================================
# 3. COST VS TOKEN USAGE
# ==========================================

plt.figure(figsize=(8,6))

for fw in frameworks:
    sub = df[df["framework"] == fw]
    plt.scatter(
        sub["avg_tokens"].iloc[-1],
        sub["avg_cost"].iloc[-1],
        s=120,
        label=fw
    )

plt.xlabel("Average Generated-output Token Count")
plt.ylabel("Average Computational Cost (USD)")
plt.title("Computational Cost vs Generated-output Token Count Across Frameworks")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("chart5_Cost_Token_Comparison.png")

# ==========================================
# 4. COST VS LATENCY WITH PARETO
# ==========================================

plt.figure(figsize=(8,6))

pareto = []

for fw in frameworks:
    sub = df[df["framework"] == fw]

    x = sub["avg_latency"].iloc[-1]
    y = sub["avg_cost"].iloc[-1]

    pareto.append((x,y,fw))

    plt.scatter(
        x,
        y,
        s=120,
        label=fw
    )

    plt.annotate(fw,(x,y))

pareto = sorted(pareto,key=lambda t:t[0])

plt.plot(
    [p[0] for p in pareto],
    [p[1] for p in pareto],
    '--',
    color='red',
    label='Pareto Trend'
)

plt.xlabel("Average Latency (s)")
plt.ylabel("Average Computational Cost (USD)")
plt.title("Computational Cost vs Latency Across Frameworks")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("chart6_Cost_Latency_Comparison.png")

# ==========================================
# 5. RUNS VS LATENCY
# ==========================================

#regression_chart(
#    "avg_latency",
#    "Latency (s)",
#    "Run-count Trend: Runs vs Latency"
#)

# ==========================================
# 6. RUNS VS TOKENS
# ==========================================

#regression_chart(
#    "avg_tokens",
#    "Average Generated-output Token Count",
#    "Run-count Trend: Runs vs Generated-output Tokens"
#)

# ==========================================
# 7. RUNS VS COST
# ==========================================

#regression_chart(
#    "avg_cost",
#    "Average Computational Cost (USD)",
#    "Run-count Trend: Runs vs Computational Cost"
#)

# ==========================================
# 8. Distribution of CV Values Across Frameworks
# ==========================================

# Use values from the dataframe for the 25-run rows only
filtered_df = df[df["runs"] == 25].copy()
cv_data = {
    fw: filtered_df.loc[filtered_df["framework"] == fw, ["tokens_cv", "cost_cv", "latency_cv"]].values[0].tolist()
    for fw in filtered_df["framework"].unique()
}

labels = list(cv_data.keys())
values = list(cv_data.values())

plt.figure(figsize=(8, 5))

box = plt.boxplot(
    values,
    patch_artist=True,
    showmeans=True
)
plt.xticks(range(1, len(labels) + 1), labels)

colors = ["skyblue", "salmon", "lightgreen", "orange"]

for patch, color in zip(box["boxes"], colors):
    patch.set_facecolor(color)

plt.ylabel("Coefficient of Variation (CV)")
plt.title("Distribution of CV Values Across Frameworks")

plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("chart8_CV_Distribution.png")