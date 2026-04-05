
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 12})

# Data for Integrated (Lagged) XGBoost
data = {
    'Set': ['Train', 'Test', 'Holdout'],
    'RMSE': [1.5206, 1.7148, 1.6620],
    'R²': [0.8130, 0.7652, 0.7513],
    'MAE': [0.9484, 1.0504, 1.0383]
}

df = pd.DataFrame(data)

# Melt for seaborn
df_melted = df.melt(id_vars="Set", var_name="Metric", value_name="Value")

# Create plot
plt.figure(figsize=(10, 6))
ax = sns.barplot(x="Metric", y="Value", hue="Set", data=df_melted, palette="rocket") # Distinct palette for the 'Winner'

# Add labels
plt.title("XGBoost Lagged Features", fontsize=16, pad=20)
plt.ylabel("Score", fontsize=12)
plt.xlabel("Metric", fontsize=12)
plt.legend(title="Dataset Partition", bbox_to_anchor=(1.05, 1), loc='upper left')

# Add value annotations
for container in ax.containers:
    ax.bar_label(container, fmt='%.4f', padding=3)

plt.tight_layout()

# Save
output_path = 'integrated_performance_chart.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Chart saved to {output_path}")
