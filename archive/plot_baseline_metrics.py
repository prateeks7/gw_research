
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 12})

# Data
data = {
    'Set': ['Train', 'Test', 'Holdout'],
    'RMSE': [2.0281, 2.1921, 2.2764],
    'R²': [0.6672, 0.6170, 0.5333],
    'MAE': [1.5021, 1.6147, 1.7154]
}

df = pd.DataFrame(data)

# Melt for seaborn
df_melted = df.melt(id_vars="Set", var_name="Metric", value_name="Value")

# Create plot
plt.figure(figsize=(10, 6))
ax = sns.barplot(x="Metric", y="Value", hue="Set", data=df_melted, palette="viridis")

# Add labels
plt.title("XGBoost Baseline Performance (DO Saturation Conversion)", fontsize=16, pad=20)
plt.ylabel("Score", fontsize=12)
plt.xlabel("Metric", fontsize=12)
plt.legend(title="Dataset Partition", bbox_to_anchor=(1.05, 1), loc='upper left')

# Add value annotations
for container in ax.containers:
    ax.bar_label(container, fmt='%.4f', padding=3)

plt.tight_layout()

# Save
output_path = 'baseline_performance_chart.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Chart saved to {output_path}")
