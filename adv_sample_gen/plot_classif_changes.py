'''
Plots number of samples that were initially classified correctly and then misclassified after perturbation
OR
Plots number of samples that were initially misclassified and then classified correctly after perturbation
Specify surrogate model
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_data(epsilons, plot_data, plot_labels, save_file, surrogate):
    plt.figure(figsize=(8, 5))
    
    for data, label in zip(plot_data, plot_labels):
        plt.plot(epsilons, data, marker='o', label=label)

    plt.title(f"PGD Prediction Changes Based on {surrogate} Gradients: " + ("Right to Wrong" if "rightToWrong" in save_file else "Wrong to Right"))
    plt.xlabel("Epsilon Percentage")
    plt.ylabel("Number of Samples")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return


epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

surrogate = 'FCN'
plot_type = 'wrongToRight'  # 'wrongToRight' or 'rightToWrong'

if surrogate == 'FCN':
    undefended_rtw = [0, 1204, 1758, 1898, 2060, 2180, 2310, 2400, 2466, 2510, 2544]  #right to wrong
    undefended_wtr = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0] # wrong to right
    defended_30_rtw = [0, 1045, 1765, 2027, 2142, 2203, 2240, 2282, 2319, 2350, 2363]
    defended_30_wtr = [0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
    defended_60_rtw = [0, 688, 1499, 1972, 2177, 2254, 2305, 2329, 2355, 2372, 2386]
    defended_60_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    defended_db2_rtw = [0, 940, 1538, 1759, 1897, 2001, 2072, 2123, 2160, 2201, 2225]
    defended_db2_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    defended_haar_rtw = [0, 1028, 1727, 1935, 2055, 2157, 2211, 2262, 2286, 2310, 2326]
    defended_haar_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
else:
    pass

if plot_type == 'wrongToRight':
    save_file = f'/home/anne/scripts/pgd/adv_sample_gen/wrongToRight_{surrogate}.png'
    data = [undefended_wtr, defended_30_wtr, defended_60_wtr, defended_db2_wtr, defended_haar_wtr]
    plot_labels = ['Undefended', 'MAF (win=30)', 'MAF (win=60)', 'WF (db2)', 'WF (haar)']
else:
    save_file = f'/home/anne/scripts/pgd/adv_sample_gen/rightToWrong_{surrogate}.png'
    data = [undefended_rtw, defended_30_rtw, defended_60_rtw, defended_db2_rtw, defended_haar_rtw]
    plot_labels = ['Undefended', 'MAF (win=30)', 'MAF (win=60)', 'WF (db2)', 'WF (haar)']

plot_data(epsilons, data, plot_labels, save_file, surrogate)


