'''
Plot bar graphs of the adversarial testing results
takes the accuracy from the most effective epsilon value when testing on surogate models
'''

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

save_loc = '/home/anne/scripts/pgd/figures/'

# Data
types = ['perturbed & undefended', 'wf-db2', 'wf-haar', 'maf-30', 'maf-60']

# eps = 10%
# eps=0.10
# fcn_accuracies = [37.36, 39.6, 38.33, 34.34, 38.18]
# lstm_accuracies = [38.72, 63.68, 54.66, 57.59, 51.82]

# eps = 1%
# eps = 0.01
# fcn_accuracies = [63.0, 64.51, 62.35, 50.37, 50.46]
# lstm_accuracies = [66.7, 71.46, 70.69, 59.15, 51.38]

# # eps = 2%
eps = 0.02
fcn_accuracies = [55.07, 55.93, 52.88, 43.8, 48.57]
lstm_accuracies = [58.3, 71.75, 67.76, 59.21, 51.4]

#eps = 3%
# eps = 0.03
# fcn_accuracies = [52.06, 51.35, 48.98, 41.41, 46.94]
# lstm_accuracies = [52.2, 70.93, 64.92, 59.01, 51.52]

# Define fixed colors for each adversarial type
colors = {
    'perturbed & undefended': '#FFB347',     # orange
    'wf-db2': '#E57373',    # red
    'wf-haar': '#64B5F6',   # blue
    'maf-30': '#81C784',     # green
    'maf-60': '#FFD54F'      # yellow
}

x = np.arange(2)  # Two groups: FCN and LSTM
width = 0.10
offsets = np.linspace(-width*2, width*2, len(types))

# Plot
plt.figure(figsize=(8, 4))
for i, label in enumerate(types):
    plt.bar(x[0] + offsets[i], fcn_accuracies[i], width=width, color=colors[label], label=label if x[0] == 0 else "", alpha=0.9)
    plt.bar(x[1] + offsets[i], lstm_accuracies[i], width=width, color=colors[label], alpha=0.9)

# 50% horizontal line
plt.axhline(73, color='green', linestyle='--', linewidth=1, label='unperturbed & undefended')

# Axis and legend
plt.xticks(ticks=x, labels=['FCN-PGD Samples', 'LSTM-PGD Samples'])
plt.ylabel('Model Accuracy [%]')
plt.xlabel('Surrogate Model')
plt.title(f'LSTM-FCN Performances by Defense Type (\u03B5 = lc_range*{eps})')
plt.legend(title='Defense Type', fontsize='small')
plt.grid(axis='y', linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig(save_loc + f'performance_bars_{int(eps*100)}pct.png', dpi=400)