import matplotlib.pyplot as plt
import numpy as np

# Data from the LaTeX table (excluding strategy B with missing values)
strategies = ['A - No Context', 'C - API Summary', 'D - Tool Schema Prompt', 'E - MCP Tool Interface']
qwen = [0.272, 0.394, 0.403, 0.640]
mistral = [0.197, 0.398, 0.300, 0.587]
gemma = [0.259, 0.460, 0.113, 0.613]
avg = [0.243, 0.417, 0.271, 0.613]

x = np.arange(len(strategies))  # label locations
width = 0.25                     # width of each bar

# Create figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Plot bars for each model
bars1 = ax.bar(x - width, qwen, width, label='Qwen', color='#1f77b4')
bars2 = ax.bar(x, mistral, width, label='Mistral', color='#ff7f0e')
bars3 = ax.bar(x + width, gemma, width, label='Gemma', color='#2ca02c')

# Overlay average as a line with markers
ax.plot(x, avg, marker='o', linestyle='--', color='red', linewidth=2, markersize=8, label='Average')

# Add labels, title, and legend
ax.set_xlabel('Strategy', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Strict end-to-end NL→REST translation accuracy\nby context-injection strategy and model', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(strategies, rotation=15, ha='right')
ax.set_ylim(0, 1)  # Accuracy ranges from 0 to 1
ax.legend(loc='upper left', frameon=True)

# Optional: add value labels on bars
def add_value_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

add_value_labels(bars1)
add_value_labels(bars2)
add_value_labels(bars3)

# Grid for better readability
ax.yaxis.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()