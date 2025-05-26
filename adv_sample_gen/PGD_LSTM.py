'''
Loads the best LSTM surrogate model and the test set used in model distillation
test set uses the same data as the one used in the surrogate model training (y_test are labels predicted by the target model)
Labels of test set are the predictions from the target model assumed to be 'ground truth' for the surrogate model
Generates adversarial samples using PGD attack
Saves adversarial samples for evaluation on the LSTM-FCN model
Runs the LSTM surrogate model on the adversarial samples
epsilons tested: [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
python adv_sample_gen/PGD_LSTM.py 2>&1 | tee adv_sample_gen/defended_30/PGD_LSTM.log
'''
from torch.utils.data import DataLoader, Dataset
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

np.random.seed(42)
torch.manual_seed(42)

class LSTMClassifier(nn.Module):
  def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, dropout_prob):
    super().__init__()
    self.hidden_dim = hidden_dim
    self.layer_dim = layer_dim
    self.rnn = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first=True, dropout=dropout_prob)
    self.dropout = nn.Dropout(dropout_prob)
    self.batch_norm = nn.BatchNorm1d(hidden_dim)
    

  def forward(self, x):
    h0, c0 = self.init_hidden(x)
    out, (hn, cn) = self.rnn(x, (h0, c0))
    out = self.batch_norm(out[:, -1, :])
    out = self.dropout(out)
    return out

  def init_hidden(self, x):
    h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim)
    c0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim)
    return [t.cuda() for t in (h0, c0)]


def pgd_attack_lstm(surrogate_model, x_batch, y_batch, epsilon_pct, num_iter):
    x_orig = x_batch.clone().detach()  # [B, T, 1] or [B, T]
    x_adv = x_orig.clone().detach().requires_grad_(True)

    # Compute per-sample min, max, range, epsilon, and alpha
    min_vals = x_orig.amin(dim=1, keepdim=True)  # [B, 1, 1]
    max_vals = x_orig.amax(dim=1, keepdim=True)  # [B, 1, 1]
    ranges = max_vals - min_vals                 # [B, 1, 1]

    epsilon = epsilon_pct * ranges               # [B, 1, 1]
    alpha = epsilon / num_iter                   # [B, 1, 1]

    grad_signs = []

    for _ in range(num_iter):
        # Forward pass
        outputs = surrogate_model(x_adv)
        loss = criterion(outputs, y_batch)

        # Backward pass
        surrogate_model.zero_grad()
        loss.backward()

        grad_sign = x_adv.grad.sign().detach().clone()
        grad_signs.append(grad_sign)

        if x_adv.grad is None:
            raise RuntimeError("Gradients were not computed. Ensure x_adv requires grad and model is in eval mode.")

        with torch.no_grad():
            # PGD update with per-sample step size
            grad_sign = x_adv.grad.sign()
            perturbation = alpha * grad_sign
            x_adv = x_adv + perturbation

            # Project back to per-sample epsilon ball
            total_perturbation = x_adv - x_orig
            total_perturbation = torch.max(torch.min(total_perturbation, epsilon), -epsilon)
            x_adv = x_orig + total_perturbation

            # Clamp to original min-max range of each sample
            x_adv = torch.max(torch.min(x_adv, max_vals), min_vals)

        x_adv.requires_grad_()
    
    # for i in range(1, len(grad_signs)):
    #     diff = (grad_signs[i] != grad_signs[i-1]).sum().item()
    #     print(f"Step {i}: {diff} sign changes")

    return x_adv.detach()
    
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

def save_confMatrix(matrix, plot_location, epsilon):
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
    plt.title(f'LSTM Confusion Matrix on Perturbed data (eps={epsilon})')

    # Save the heatmap
    plt.savefig(plot_location)

    return

device = set_device()

#PGD parameters
num_iter = 25

model_type = 'undefended'
window_size = 'haar'

if model_type == 'undefended':
    lstm_model_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/lstm.pth' 
    Xtest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/X_test_lstm.pt' # this is the data that we are perturbing
    ytest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/y_test_lstm.pt'
    results_location= f'/home/anne/scripts/pgd/adv_sample_gen/{model_type}/results_lstm/'
else:
    lstm_model_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/lstm.pth' 
    Xtest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/X_test_lstm.pt' # this is the data that we are perturbing
    ytest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/y_test_lstm.pt'
    results_location= f'/home/anne/scripts/pgd/adv_sample_gen/{model_type}_{window_size}/results_lstm/'

# --------------------------------------------
batch_size = 256
input_dim = 1  #Number of input features
hidden_dim = 64   #Number of hidden units (ie. 50,100, 128,256, etc) was 50
lstm_layers = 4   #Number of  LSTM layers was 4
output_dim = 2   #Number of classes
num_epochs =  1000
learning_rate = 0.01 
dropout_prob = 0.01
# --------------------------------------------

lstm_model = LSTMClassifier(input_dim, 
                        hidden_dim,
                        lstm_layers, 
                        output_dim, 
                        dropout_prob).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(lstm_model.parameters(), lr=learning_rate)

# Load best-performing LSTM surrogate model
lstm_model.load_state_dict(torch.load(lstm_model_path))
lstm_model.train()

#load data
X_test = torch.load(Xtest_path).float()
y_test = torch.load(ytest_path).long()

print(f'Test Data Shape: {X_test.shape}')
# print('Transposing to get the right shape: [samples, 1, timesteps]')

# X_test = X_test.transpose(1, 2)

# print(f'New Test Data Shape: {X_test.shape}')
# sys.exit()
# Create a Dataset and DataLoader for the test set
test_set = CustomDataset(X_test, y_test)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

# Get og predictions
predictions = []
with torch.no_grad():
    for x, _ in test_loader:
        out = lstm_model(x.to(device))
        y_hat = torch.argmax(out, dim=1)
        predictions += y_hat.tolist()

correct_to_misclass = []
misclass_to_correct = []
same = []
adv_accuracies = []

epsilons = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]

# epsilons = [0.0, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.1] # for testing

# Generate adversarial samples
for i, epsilon in enumerate(epsilons):

    print('\n-----------------------------------------------------------------------\n')
    print(f'Epsilon Percentage: {epsilon}')
    adversarial_samples = []

    if i != 0:
        y_test = torch.from_numpy(y_test)

    for x_batch, y_batch in test_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        x_adv = pgd_attack_lstm(
            surrogate_model=lstm_model,
            x_batch = x_batch,
            y_batch = y_batch,
            epsilon_pct = epsilon,
            num_iter = num_iter
            )

        adversarial_samples.append(x_adv.cpu())

    # Save adversarial samples for evaluation on LSTM-FCN
    adversarial_samples = torch.cat(adversarial_samples, dim=0)
    torch.save(adversarial_samples, results_location + f'adv_samples{i}_lstm.pt')

    print(f"Saved adversarial samples for epsilon = {epsilon}.")

    """
    Running model on adversarial samples
    """

    adv_set = CustomDataset(adversarial_samples, y_test)
    adv_loader = DataLoader(adv_set, batch_size=batch_size, shuffle=False)

    adv_predictions = []
    with torch.no_grad():
        for x_adv, _ in adv_loader:
            # batch = batch.permute(0, 2, 1)
            out = lstm_model(x_adv.to(device))
            y_hat = torch.argmax(out, dim=1)
            adv_predictions += y_hat.tolist()
    
    # print("Classes in y_test:", np.unique(y_test))
    # print("Classes in adv_predictions:", np.unique(adv_predictions))

    # Save LSTM predictions on adversarial samples
    adv_predictions_tensor = torch.tensor(adv_predictions, dtype=torch.int64) 
    adv_predictions_tensor = adv_predictions_tensor.view(-1, 1)
    torch.save(adv_predictions_tensor, results_location + f'adv_predictions{i}_lstm.pt')

    # print(f"Saved predictions on adversarial samples for epsilon = {epsilon}.\n")

    # Calculate accuracy
    test_acc = accuracy_score(y_test, adv_predictions)
    adv_accuracies.append(round(test_acc, 2))
    print(f"Test Accuracy: {test_acc * 100:.2f}%")

    # Calculate F1 score
    f1 = f1_score(y_test, adv_predictions, average='weighted')
    print(f"F1 Score: {f1:.2f}")

    # Calculate confusion matrix
    conf_matrix = confusion_matrix(y_test, adv_predictions)
    print("Confusion Matrix:")
    print(conf_matrix)
    save_confMatrix(conf_matrix, results_location  + f'PGD_LSTM_confMatrix{i}.png', epsilon) #saves confusion matrix

    # Get a classification report
    class_report = classification_report(y_test, adv_predictions)
    # print("Classification Report:")
    # print(class_report)

    '''
    Analysis
    '''

    # Change y_test, ordered_predictions, and ordered_adv_predictions to numpy arrays
    y_test = y_test.numpy()
    predictions = np.array(predictions)
    adv_predictions = np.array(adv_predictions)

    total_samples = len(y_test)
    og_correct = np.array((y_test == predictions)).astype(int)
    og_misclass_cnt = np.array((y_test != predictions)).sum()
    adv_correct = np.array((y_test == adv_predictions)).astype(int)
    adv_misclass_cnt = np.array((y_test != adv_predictions)).sum()

    count_correct_to_misclass = 0 # Correctly classified by LSTM but misclassified after PGD
    count_misclass_to_correct = 0 # Misclassified by LSTM but correctly classified after PGD
    count_same = 0 # No change in classification

    # Lists of indices
    idx_correct_to_misclass = []
    idx_misclass_to_correct = []
    idx_same = []

    for j in range(len(y_test)):
        if og_correct[j] == 1 and adv_correct[j] == 0:
            # Sample {i} was correctly classified by the LSTM model but was misclassified after the PGD attack
            count_correct_to_misclass += 1
            idx_correct_to_misclass.append
        elif og_correct[j] == 0 and adv_correct[j] == 1:
            # Sample {i} was misclassified by the LSTM model but was correctly classified after the PGD attack
            count_misclass_to_correct += 1
            idx_misclass_to_correct.append(j)
        else:
            # No change in classification
            count_same += 1
            idx_same.append(j)
    
    correct_to_misclass.append(count_correct_to_misclass)
    misclass_to_correct.append(count_misclass_to_correct)
    same.append(count_same)

    print(f"Original misclassified samples: {og_misclass_cnt}")
    print(f"Adversarial misclassified samples: {adv_misclass_cnt}")
    print(f"Correct to Misclassified: {count_correct_to_misclass}")
    print(f"Misclassified to Correct: {count_misclass_to_correct}")
    print(f"Samples with no change in classification: {count_same}\n")

    # Save indices for further analysis
    idx_correct_to_misclass = torch.tensor(idx_correct_to_misclass, dtype=torch.int64)
    idx_misclass_to_correct = torch.tensor(idx_misclass_to_correct, dtype=torch.int64)
    idx_same = torch.tensor(idx_same, dtype=torch.int64)   

    torch.save(idx_correct_to_misclass, results_location + f'idx_correct_to_misclass{i}.pt') 
    torch.save(idx_misclass_to_correct, results_location + f'idx_misclass_to_correct{i}.pt')
    torch.save(idx_same, results_location + f'idx_same{i}.pt')



# print('Right to wrong: ', [round(i/total_samples,2) for i in correct_to_misclass])
# print('Wrong to right: ', [round(i/total_samples,2) for i in misclass_to_correct])
# print('Same: ', [round(i/total_samples,2) for i in same])

print(f"\nTotal samples: {total_samples}")
print('Epsilon Percentages: ', epsilons)
print('Adversarial Accuracies: ', adv_accuracies)
print('Right to wrong: ', correct_to_misclass)
print('Wrong to right: ', misclass_to_correct)
print('Same: ', same)


'''
# Redundant code below, same as running on epsilon = 0

"""
Running model on regular samples
"""

print('\n************Results on regular samples************\n')

predictions = []
with torch.no_grad():
    for x, _ in test_loader:
        # batch = batch.permute(0, 2, 1)
        out = lstm_model(x.to(device))
        y_hat = torch.argmax(out, dim=1)
        predictions += y_hat.tolist()

# Calculate accuracy
test_acc = accuracy_score(y_test, predictions)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Calculate F1 score
f1 = f1_score(y_test, predictions, average='weighted')
print(f"F1 Score: {f1:.2f}")

# Calculate confusion matrix
conf_matrix = confusion_matrix(y_test, predictions)
print("Confusion Matrix:")
print(conf_matrix)

# Get a classification report
class_report = classification_report(y_test, predictions)
print("Classification Report:")
print(class_report)

'''