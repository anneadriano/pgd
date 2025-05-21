'''
LSTM surrogate model code
reads in data/X_test.py and /target_model/results/y_test_pred.pt
splits data into train, validation, and test sets
DEB predictions significantly lower than ACT predictions in the target model
stratify the data to ensure equal distribution of classes in the train, validation, and test sets
python surrogate_models/LSTM.py 2>&1 | tee surrogate_models/defended_db/results_lstm/LSTM_classif_results.log
Saves best model based on validation accuracy during training to approximate the LSTM-FCNs predictions
'''

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from collections import Counter
import sys
import time
import matplotlib.pyplot as plt
import seaborn as sns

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

class CustomReduceLROnPlateau:
    def __init__(self, optimizer, factor, patience, min_lr=1e-4, verbose=False):
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.verbose = verbose
        self.best_loss = float('inf')
        self.num_bad_epochs = 0

    def step(self, current_loss):
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.num_bad_epochs > self.patience:
            self._reduce_lr()
            self.num_bad_epochs = 0

    def _reduce_lr(self):
        for param_group in self.optimizer.param_groups:
            new_lr = max(param_group['lr'] * self.factor, self.min_lr)
            if self.verbose and new_lr != param_group['lr']:
                print(f'Reducing learning rate from {param_group["lr"]:.6f} to {new_lr:.6f}')
            param_group['lr'] = new_lr

def save_plots(val_losses, train_losses, plot_location):
    plt.figure(figsize=(10, 6))

    # Plot training and validation losses
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='green')

    # Add labels and title
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss vs. Epoch')
    plt.legend()

    # Save the plot to a file (e.g., as a PNG)
    plt.savefig(plot_location + f'LSTM_loss_plot.png', dpi=400)

    return

def save_confMatrix(matrix, plot_location):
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
    plt.title('LSTM Confusion Matrix')

    # Save the heatmap
    plt.savefig(plot_location + 'LSTM_confMatrix.png', dpi=400)

    return

np.random.seed(42)
device = set_device()

model_type = 'defended' # undefended, defended
window_size = 'haar'  # 30, 60, db2, haar

X_path = '/home/anne/scripts/pgd/data/X_test.pt'

if model_type == 'undefended':
    y_path = '/home/anne/scripts/pgd/target_model/results/y_test_pred.pt'
    save_Xtest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/X_test_lstm.pt'
    save_ytest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/y_test_lstm.pt'

    results_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/'
    best_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/lstm.pth'
    plot_location= f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/'
    new_labels_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}/results_lstm/lstm_predictions.pt'
else:
    y_path = f'/home/anne/scripts/pgd/defense_methods/results_{window_size}/y_test_pred.pt'
    save_Xtest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/X_test_lstm.pt'
    save_ytest_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/y_test_lstm.pt'

    results_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/'
    best_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/lstm.pth'
    plot_location= f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/'
    new_labels_path = f'/home/anne/scripts/pgd/surrogate_models/{model_type}_{window_size}/results_lstm/lstm_predictions.pt'
        


#load data
X = torch.load(X_path).float()
y = torch.load(y_path).long()

# Reshape the data so that it is in the form [samples, timesteps, features], where features = 1
X = X.unsqueeze(2)
y = y.squeeze()

# Split the data into training, validation, and testing sets
X_rem, X_test, y_rem, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # don't stratify so that label distribution matches ground truth labels
X_train, X_val, y_train, y_val = train_test_split(X_rem, y_rem, test_size=0.1, random_state=42, stratify=y_rem)

print(f'Train Data Shape: {X_train.shape}')
print(f'Val Data Shape: {X_val.shape}')
print(f'Test Data Shape: {X_test.shape}')

#Save surrogate test set for later use in fgsm attack 
torch.save(X_test, save_Xtest_path) # < this is  the data that we are perturbing
torch.save(y_test, save_ytest_path)

#CHECK STRATIFICATION DUE TO IMBALANCE
# Get unique values and their counts
unique_values, counts = torch.unique(y, return_counts=True)

# Print results
print("Unique values:", unique_values)  # Tensor([0, 1, 2])
print("Counts:", counts)  # Tensor([3, 3, 4])

# Create Datasets
train_set = CustomDataset(X_train, y_train)
val_set = CustomDataset(X_val, y_val)
test_set = CustomDataset(X_test, y_test)


# --------------------------------------------
batch_size = 256 #was 128
input_dim = 1  #Number of input features
hidden_dim = 64   #Number of hidden units (ie. 50,100, 128,256, etc) was 50
lstm_layers = 4   #Number of  LSTM layers was 4
output_dim = 2   #Number of classes
num_epochs =  1000
learning_rate = 0.01 
dropout_prob = 0.0
# --------------------------------------------

# PRINT
print('*******************************')
print('Batch Size:', batch_size)
print('Input Dim:', input_dim)
print('Hidden Dim:', hidden_dim)
print('LSTM Layers:', lstm_layers)
print('Output Dim:', output_dim)
print('Num Epochs:', num_epochs)
print('Learning Rate:', learning_rate)
print('Dropout Prob:', dropout_prob)
print('*******************************')

start = time.time()

# Create DataLoaders
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

# Set up Model
patience, trials = 50, 0
best_acc = 0
model = LSTMClassifier(input_dim, 
                        hidden_dim,
                        lstm_layers, 
                        output_dim, 
                        dropout_prob).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = CustomReduceLROnPlateau(optimizer, factor=1/(2)**(1/3), patience=45, min_lr=1e-4, verbose=True)

print('*****\nTRAINING\n*****')

## Run Model
train_losses = []
val_losses = []
for epoch in range(1, num_epochs+1):
    model.train()
    running_loss = 0.0
    correct_train, total_train = 0, 0
    for i, (x_batch, y_batch) in enumerate(train_loader):
        batch = y_batch.size(0)
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x_batch.size(0)
        # print(loss.item())

        # Calculate training accuracy
        preds_train = torch.argmax(outputs, dim=1)
        total_train += batch
        correct_train += (preds_train == y_batch).sum().item()
    
    average_train_loss = running_loss / total_train
    train_acc = correct_train / total_train  # Calculate training accuracy

    model.eval()
    correct, total = 0, 0
    running_val_loss = 0.0

    with torch.no_grad():
        for x_val, y_val in val_loader:
            batch = y_val.size(0)
            x_val, y_val = [t.to(device) for t in (x_val, y_val)]
            out = model(x_val)
            val_loss = criterion(out, y_val)

            running_val_loss += val_loss.item() * y_val.size(0)  # Multiply by batch size
            # print(val_loss.item())
            preds = torch.argmax(out, dim=1)
            correct += (preds == y_val).sum().item()

            total += batch
    average_val_loss = running_val_loss / total
    val_acc = correct / total

    scheduler.step(average_val_loss)
    train_losses.append(average_train_loss)
    val_losses.append(average_val_loss)
    if epoch % 5 == 0:
        print(f'Epoch: {epoch:3d}. Train Loss: {average_train_loss:.4f}. Train Acc: {train_acc:2.2%}. Val Loss: {average_val_loss:.4f}. Val Acc: {val_acc:2.2%}')

    if val_acc > best_acc:
        trials = 0
        best_acc = val_acc
        best_acc_train = train_acc
        torch.save(model.state_dict(), best_path)
        print(f'Epoch: {epoch:3d}. Train Loss: {average_train_loss:.4f}. Train Acc: {train_acc:2.2%}. Val Loss: {average_val_loss:.4f}. Val Acc: {val_acc:2.2%}')
        print(f'Epoch {epoch} best model saved with accuracy: {best_acc:2.2%}')
    else:
        trials += 1
        if trials >= patience:
            print(f'Early stopping on epoch {epoch}')
            break
    
#Save loss plots
save_plots(val_losses, train_losses, plot_location)

#Record accuracies
# val_accs.append(best_acc)
# train_accs.append(best_acc_train)

model.load_state_dict(torch.load(best_path))
model.eval()

# Run model on test data
predictions = []
with torch.no_grad():
    for x_test, _ in test_loader:
        # batch = batch.permute(0, 2, 1)
        out = model(x_test.to(device))
        y_hat = torch.argmax(out, dim=1)
        predictions += y_hat.tolist()

predictions_tensor = torch.tensor(predictions, dtype=torch.int64) 
predictions_tensor = predictions_tensor.view(-1, 1)
torch.save(predictions_tensor, new_labels_path)

# Calculate accuracy
test_acc = accuracy_score(y_test, predictions)
# test_accs.append(test_acc)
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Calculate F1 score
f1 = f1_score(y_test, predictions, average='weighted')
print(f"F1 Score: {f1:.2f}")

# Calculate confusion matrix
conf_matrix = confusion_matrix(y_test, predictions)
print("Confusion Matrix:")
print(conf_matrix)
save_confMatrix(conf_matrix, plot_location) #saves confusion matrix

# Get a classification report
class_report = classification_report(y_test, predictions)
print("Classification Report:")
print(class_report)


end = time.time()