import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("Normalized_Scores.csv")

# =====================================================
# Radar Categories
# =====================================================

categories = [
    "Generated-output Token",
    "Computational Cost",
    "Latency",
    "Stability",
    "Orchestration",
    "Interoperability"
]

N = len(categories)

angles = np.linspace(
    0,
    2 * np.pi,
    N,
    endpoint=False
).tolist()

angles += angles[:1]

# =====================================================
# Create Radar Figure
# =====================================================

fig, ax = plt.subplots(
    figsize=(10, 8),
    subplot_kw=dict(polar=True)
)

# =====================================================
# Plot Each Framework
# =====================================================

colors = {
    "AutoGen": "#1f77b4",
    "CrewAI": "#d62728",
    "LangGraph": "#2ca02c",
    "OpenAI": "#ff7f0e"
}

for _, row in df.iterrows():

    values = [
        row["Token"],
        row["Cost"],
        row["Latency"],
        row["Stability"],
        row["Orchestration"],
        row["Interoperability"]
    ]

    values += values[:1]

    framework = row["Framework"]

    ax.plot(
        angles,
        values,
        linewidth=2,
        label=framework,
        color=colors[framework]
    )

    ax.fill(
        angles,
        values,
        alpha=0.10,
        color=colors[framework]
    )

# =====================================================
# Formatting
# =====================================================

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)

ax.set_ylim(0, 5)

ax.set_yticks([1, 2, 3, 4, 5])
ax.set_yticklabels(["1", "2", "3", "4", "5"])

ax.set_title(
    "Combined Qualitative and Quantitative Evaluation Radar Chart",
    size=14,
    pad=25
)

ax.legend(
    loc="upper right",
    bbox_to_anchor=(1.25, 1.10)
)

plt.tight_layout()

# Save high-resolution figure
plt.savefig(
    "chart7_combined_radar_qual_quant.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()