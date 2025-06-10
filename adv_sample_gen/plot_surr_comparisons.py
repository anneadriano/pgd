'''
Compare performance of samples across surrogate models 
plots classification differences (rtw - wtr)
specify defense type
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_data(epsilons, plot_data, plot_type, save_file):
    plt.figure(figsize=(8, 5))
    
    if plot_type == 'Undef'
        plot_labels = ['FCN Gradients', 'LSTM Gradients']
    elif plot_type == 'MAF':
        plot_labels = ['FCN - MAF_30', 'LSTM - MAF_30', 'FCN - MAF_60', 'LSTM - MAF_60']
    else:
        plot_labels = ['FCN - WF-db2', 'LSTM - WF-db2', 'FCN - WF-haar', 'LSTM - WF-haar']

    plt.title(f"PGD Prediction Changes – {plot_type} LSTM-FCN Models: Net Attack Effectiveness (rtw - wtr)")

    for data, label in zip(plot_data, plot_labels):
        plt.plot(epsilons, data, marker='o', label=label)

    plt.xlabel("Epsilon Percentage")
    plt.ylabel("Number of Samples")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_file, dpi=400)
    plt.close()

    return


epsilons = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

model_def = 'MAF-60' # 'Undef.', 'MAF', 'WF'
save_file = f'/home/anne/scripts/pgd/figures/misclass_plots_surr/surrComparison_{model_def}.png'

if model_def == 'Undef':
    fcn_rtw = [1204, 1758, 1898, 2060, 2180, 2310, 2400, 2466, 2510, 2544]  #right to wrong
    fcn_wtr = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0] # wrong to right
    lstm_rtw = [697, 1048, 1338, 1514, 1628, 1711, 1788, 1825, 1856, 1929]
    lstm_wtr = [243, 183, 142, 124, 105, 103, 96, 109, 75, 90]
elif model_def == 'MAF':
    fcn_maf30_rtw = [1045, 1765, 2027, 2142, 2203, 2240, 2282, 2319, 2350, 2363]
    fcn_maf30_wtr = [0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
    lstm_maf30_rtw = [408, 456, 542, 630, 657, 751, 794, 829, 889, 972]
    lstm_maf30_wtr = [335, 344, 322, 311, 300, 295, 260, 268, 246, 247]
    fcn_maf60_rtw = [688, 1499, 1972, 2177, 2254, 2305, 2329, 2355, 2372, 2386]
    fcn_maf60_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    lstm_maf60_rtw = [334, 478, 608, 738, 885, 1037, 1183, 1270, 1406, 1553]
    lstm_maf60_wtr = [245, 240, 202, 179, 157, 141, 127, 123, 109, 96]
elif model_def == 'WF':
    fcn_WFdb2_rtw = [940, 1538, 1759, 1897, 2001, 2072, 2123, 2160, 2201, 2225]
    fcn_WFdb2_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    lstm_WFdb2_rtw = [507, 648, 790, 958, 1085, 1158, 1269, 1301, 1390, 1473]
    lstm_WFdb2_wtr = [329, 295, 270, 266, 252, 226, 180, 207, 186, 173]
    fcn_WFhaar_rtw = [1028, 1727, 1935, 2055, 2157, 2211, 2262, 2286, 2310, 2326]
    fcn_WFhaar_wtr = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    lstm_WFhaar_rtw = [463, 589, 711, 765, 853, 950, 1030, 1107, 1157, 1271]
    lstm_WFhaar_wtr = [348, 332, 315, 314, 261, 264, 230, 251, 222, 226]

fcn_diff = np.array(fcn_rtw) - np.array(fcn_wtr)
lstm_diff = np.array(lstm_rtw) - np.array(lstm_wtr)


data = [fcn_diff, lstm_diff]
plot_data(epsilons, data, model_def, save_file)


