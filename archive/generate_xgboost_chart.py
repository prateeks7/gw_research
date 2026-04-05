import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Data from the provided XGBoost Performance table
raw_data = {
    'Set': ['Train', 'Validation', 'Test', 'Holdout'],
    'RMSE': [1.7740, 1.9510, 1.9398, 1.9465],
    'R²': [0.7422, 0.6886, 0.6917, 0.7051],
    'MAE': [1.1280, 1.2397, 1.2306, 1.2573]
}

# Reorganizing for plotting by Metric
metrics = ['RMSE', 'R²', 'MAE']
sets = ['Train', 'Validation', 'Test', 'Holdout']

# Updated colors to red shades (Gradient from Dark to Light Red)
colors = ['#67000d', '#a50f15', '#ef3b2c', '#fcbba1'] 

plot_data = {}
for s_idx, s_name in enumerate(raw_data['Set']):
    values = []
    for m in metrics:
        values.append(raw_data[m][s_idx])
    plot_data[s_name] = values

# Setting the positions and width for the bars
pos = np.arange(len(metrics)) 
width = 0.18 # Adjusted width for 4 bars
    
# Plotting the bars
fig, ax = plt.subplots(figsize=(10, 6))

for i, s_name in enumerate(sets):
    # Adjust bar positions to center the group on the tick
    bar_positions = pos + (i * width) - (1.5 * width)
    plt.bar(bar_positions, plot_data[s_name], width, alpha=0.9, color=colors[i], label=s_name)

# Formatting
ax.set_ylabel('Score')
ax.set_title('Forecast Evaluation')
ax.set_xticks(pos)
ax.set_xticklabels(metrics)

plt.legend(title='Dataset', loc='upper right')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Adding value labels on top of bars
def add_labels(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}', # 3 decimal precision for clarity
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

add_labels(ax.patches)

plt.tight_layout()
# Updated filename to reflect color change
plt.savefig('forecast_evaluation.png', dpi=300)
print("Chart saved as 'forecast_evaluation.png'")