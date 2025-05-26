'''
loops through all epsilons to test the performance of the model on perturbed samples
Determines highest performing epsilon (ie. epsilon value wiht lowest lstmfcn accuracy)
python adv_testing/performance_loop.py 2>&1 | tee adv_testing/FCN/defended_30/calc_best_eps.log

'''


from torch.utils.data import DataLoader, Dataset
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import sys
import pywt


np.random.seed(42)
torch.manual_seed(42)

class LSTM_FCN(nn.Module):
    def __init__(self, 
                 input_dim, 
                 lstm_hidden_dim, 
                 num_lstm_layers, 
                 num_classes, 
                 lstm_dropout):
        
        super(LSTM_FCN, self).__init__()
        
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_lstm_layers = num_lstm_layers
        self.input_dim = input_dim
        # self.momentum = bn_momentum

        # LSTM part
        self.lstm = nn.LSTM(input_dim, lstm_hidden_dim, num_lstm_layers, 
                            batch_first=True, dropout=lstm_dropout if num_lstm_layers > 1 else 0)
        
        # Dropout after LSTM
        self.dropout_lstm_out = nn.Dropout(lstm_dropout)
        
        # Fully Convolutional Network part
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=8, padding=3)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
        
        # Batch Normalization layers
        self.bn1 = nn.BatchNorm1d(num_features=128, momentum=0.8, eps=1e-3)
        self.bn2 = nn.BatchNorm1d(num_features=256, momentum=0.8, eps=1e-3)
        self.bn3 = nn.BatchNorm1d(num_features=128, momentum=0.8, eps=1e-3)
        
        # Global Average Pooling layer
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # CNN Dropout
        # self.dropout_cnn = nn.Dropout(cnn_dropout)
        
        self.fc = nn.Linear(lstm_hidden_dim + 128, num_classes)
        
    def forward(self, x):
        cnn_input = x.transpose(1, 2)# Transpose to (batch_size, input_dim/channels, sequence_length)
        lstm_input = x

        # FCN part
        x = F.relu(self.bn1(self.conv1(cnn_input)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_avg_pool(x)
        fcn_out = torch.flatten(x, 1)
        # fcn_out = self.dropout_cnn(x)  

        # LSTM part
        h0 = torch.zeros(self.num_lstm_layers, lstm_input.size(0), self.lstm_hidden_dim).to(lstm_input.device)
        c0 = torch.zeros(self.num_lstm_layers, lstm_input.size(0), self.lstm_hidden_dim).to(lstm_input.device)
        lstm_out, _ = self.lstm(lstm_input, (h0, c0))
        lstm_out = self.dropout_lstm_out(lstm_out[:, -1, :])  # Apply dropout to LSTM output
        
        # Concatenate LSTM and FCN outputs
        combined = torch.cat((lstm_out, fcn_out), dim=1)
        
        # Fully connected layer for classification
        out = self.fc(combined)
        
        return out

class CustomDataset(Dataset):
    def __init__(self, X, y):
        """
            X (Tensor): The input features of shape (samples, timesteps, features)
            y (Tensor): The labels or target values of shape (samples,)
        """
        self.X = X
        self.y = y

    def __len__(self):
        """
        Returns the total number of samples in the dataset
        """
        return len(self.X)

    def __getitem__(self, idx):
        """
        Returns a single sample and its corresponding label
        """
        return self.X[idx], self.y[idx]

def set_device():
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU is not available, using CPU instead")

    return device

def save_confMatrix(matrix, plot_location, title):
    # Create a seaborn heatmap for the confusion matrix
    # Normalize confusion matrix by dividing each row by its sum
    row_sums = matrix.sum(axis=1, keepdims=True)  # Sum of each row (per-class total)
    normalized_matrix = np.divide(matrix, row_sums, where=row_sums != 0)  # Avoid division by zero

    # Create heatmap with normalized values
    plt.figure(figsize=(10, 7))  
    sns.heatmap(normalized_matrix, annot=True, fmt=".2f", cmap="Blues", xticklabels=["DEB", "ACT"], yticklabels=["DEB", "ACT"])

    # Add labels and title
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)

    # Save the heatmap
    plt.savefig(plot_location)

    return

def bayes_thresh(coeffs, eps=1e-8):
    '''
    Calculates threshold for each subband using Bayesian approach
    '''
    thresholded_coeffs = []
    for j, detail in enumerate(coeffs[1:]):
        sigma = np.median(np.abs(detail)) / 0.6745
        std_detail = np.std(detail)

        if sigma < eps or std_detail < eps:
            threshold = 0.0
        else:
            threshold = sigma**2 / std_detail

        thresholded_detail = pywt.threshold(detail, threshold, mode='hard')
        thresholded_coeffs.append(thresholded_detail)

    return [coeffs[0]] + thresholded_coeffs

def moving_average_filter(data, window_size):
    """
    Applies moving average filtering to the input data tensor of shape [samples, 1200, 1]
    """
    # Make sure data is of shape [batch, channels, time] for conv1d
    x = data.permute(0, 2, 1)  # [samples, 1, 1200]

    # Define averaging kernel
    kernel = torch.ones(1, 1, window_size, device=x.device) / window_size

    # Apply convolution (no padding => valid window)
    filtered = F.conv1d(x, kernel)

    print(f'Original shape: {x.shape}. Filtered shape: {filtered.shape}')
    
    return filtered.permute(0, 2, 1)  # [samples, 1171, 1]

def wavelet_filter(x, wavelet='haar'):
    T = len(x)
    level = int(np.floor(0.5 * np.log2(T)))
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)
    coeffs_thresh = bayes_thresh(coeffs)
    x_filtered = pywt.waverec(coeffs_thresh, wavelet=wavelet)
    return x_filtered[:T]

def apply_wavelet_filtering(tensor, wavelet):
    '''
    Applies wavelet filtering to each sample in a 3D PyTorch tensor [N, T, 1]
    '''
    tensor.requires_grad = False

    N, T, C = tensor.shape
    assert C == 1, "Expected univariate time series (last dim = 1)"
    
    tensor_np = tensor.squeeze(-1).cpu().numpy()  # shape: [N, T]
    
    # Apply filtering to each sample
    filtered_np = np.array([wavelet_filter(sample, wavelet) for sample in tensor_np])
    
    # Convert back to torch and reshape to [N, T, 1]
    filtered_tensor = torch.from_numpy(filtered_np).float().unsqueeze(-1)
    
    return filtered_tensor

# --------------------------------------------
batch_size = 64 #was 128
input_dim = 1  #Number of input features
hidden_dim = 64   #Number of hidden units (ie. 50,100, 128,256, etc) was 50
lstm_layers = 4   #Number of  LSTM layers was 4
output_dim = 2   #Number of classes
num_epochs =  1000
learning_rate = 0.01 #was 0.006
lstm_dropout = 0.8 #was 0.8 
# --------------------------------------------

epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

device = set_device()
surrogate = 'fcn'
model = 'FCN'
model_type = 'undefended'
window_size = 'db2'

ground_truth_labels = '/home/anne/scripts/pgd/surrogate_models/y_test_true.pt'

if model_type == 'undefended':
    lstmfcn_model_path = f'/home/anne/scripts/pgd/target_model/results/lstmfcn.pth' 
    Xtest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_{surrogate}/X_test_{surrogate}.pt'
    confMatrix_location= f'/home/anne/scripts/pgd/adv_testing/{model}/undefended/'
    X_test = torch.load(Xtest_path).float()

else:
    lstmfcn_model_path = f'/home/anne/scripts/pgd/defense_methods/results_{window_size}/lstmfcn_maf.pth' 
    Xtest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_{surrogate}/X_test_{surrogate}.pt'
    confMatrix_location= f'/home/anne/scripts/pgd/adv_testing/{model}/defended_{window_size}/'
    
    X_test = torch.load(Xtest_path).float()

    if window_size != 'db2' and window_size != 'haar':
        X_test = moving_average_filter(X_test, window_size) # Apply moving average filtering to the test data
    else:
        X_test = apply_wavelet_filtering(X_test, wavelet=window_size) # Apply wavelet filtering to the test data

lstmfcn_model_path = '/home/anne/scripts/pgd/target_model/results/lstmfcn.pth' 
Xtest_path = f'/home/anne/scripts/pgd/surrogate_models/undefended/results_{surrogate}/X_test_{surrogate}.pt'
ground_truth_labels = '/home/anne/scripts/pgd/surrogate_models/y_test_true.pt'

y_test = torch.load(ground_truth_labels).long()

test_set = CustomDataset(X_test, y_test)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

model = LSTM_FCN(input_dim, 
                hidden_dim, 
                lstm_layers, 
                output_dim, 
                lstm_dropout
                ).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Load the best lstmfcn model
model.load_state_dict(torch.load(lstmfcn_model_path))
model.train()

# Get predictions on og samples
predictions = []
with torch.no_grad():
    for x, _ in test_loader:
        out = model(x.to(device))
        y_hat = torch.argmax(out, dim=1)
        predictions += y_hat.tolist()

# Calculate accuracy
print('\nRESULTS ON ORIGINAL DATA AND GROUND TRUTH LABELS')
test_acc = accuracy_score(y_test, predictions)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Calculate F1 score
f1 = f1_score(y_test, predictions, average='weighted')
print(f"F1 Score: {f1:.2f}")

# Calculate confusion matrix
conf_matrix = confusion_matrix(y_test, predictions)
title = 'LSTM-FCN Confusion Matrix on Original Data'
save_confMatrix(conf_matrix, confMatrix_location + 'LSTMFCN_confMatrix_ogData.png', title ) #saves confusion matrix
print("Confusion Matrix:")
print(conf_matrix)

# Get a classification report
class_report = classification_report(y_test, predictions)
print("Classification Report:")
print(class_report)

lowest_acc = 100
accs = []

for eps_index, eps in enumerate(epsilons):

    if model_type == 'undefended':
        Xtest_adv_path = f'/home/anne/scripts/pgd/adv_sample_gen/{model_type}/results_{surrogate}/adv_samples{eps_index}_{surrogate}.pt' # this is the data that we are perturbing
        X_test_adv = torch.load(Xtest_adv_path).float()
    else:
        Xtest_adv_path = f'/home/anne/scripts/pgd/adv_sample_gen/{model_type}_{window_size}/results_{surrogate}/adv_samples{eps_index}_{surrogate}.pt' # this is the data that we are perturbing
        X_test_adv = torch.load(Xtest_adv_path).float()
        if window_size != 'db2' and window_size != 'haar':
            X_test = moving_average_filter(X_test_adv, window_size) # Apply moving average filtering to the test data
        else:
            X_test = apply_wavelet_filtering(X_test_adv, wavelet=window_size) # Apply wavelet filtering to the test data

    print(f'X_test_adv shape: {X_test_adv.shape}')
    test_set_adv = CustomDataset(X_test_adv, y_test)
    test_loader_adv = DataLoader(test_set_adv, batch_size=batch_size, shuffle=False)


    # Get predictions on adv samples
    predictions_adv = []
    with torch.no_grad():
        for x, _ in test_loader_adv:
            out = model(x.to(device))
            y_hat = torch.argmax(out, dim=1)
            predictions_adv += y_hat.tolist()

    # Calculate accuracy
    print(f'\nRESULTS ON PERTURBED DATA AND GROUND TRUTH LABELS (eps_percent={eps})')
    adv_test_acc = accuracy_score(y_test, predictions_adv)
    print(f"Test Accuracy: {adv_test_acc * 100:.2f}%")

    # Calculate F1 score
    f1 = f1_score(y_test, predictions_adv, average='weighted')
    print(f"F1 Score: {f1:.2f}")

    # Calculate confusion matrix
    conf_matrix = confusion_matrix(y_test, predictions_adv)
    print("Confusion Matrix:")
    print(conf_matrix)
    

    # Get a classification report
    class_report = classification_report(y_test, predictions_adv)
    print("Classification Report:")
    print(class_report)

    accs.append(adv_test_acc)

    if adv_test_acc < lowest_acc:
        lowest_acc = adv_test_acc
        best_eps = eps
        title = f'LSTM-FCN Confusion Matrix on Perturbed data (eps_percent={eps})'
        save_confMatrix(conf_matrix, confMatrix_location + 'LSTMFCN_confMatrix_advData.png', title) #saves confusion matrix


accs = [round(acc * 100,2) for acc in accs]

print(f'LSTM-FCN {model_type} accuracy: {test_acc * 100:.2f}%')
print(f'Best epsilon rage percentage: {best_eps} with {model_type} LSTM-FCN accuracy: {lowest_acc * 100:.2f}%')
print(f'Accuracies for all epsilons: {accs}')

