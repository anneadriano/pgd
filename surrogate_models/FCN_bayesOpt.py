'''
Bayesian optimization of FCN hyperparameters
python surrogate_models/FCN_bayesOpt.py 2>&1 | tee surrogate_models/FCN_BO.log 
'''
#clean up:
#sed 's/\x1b\[[0-9;]*m//g' surrogate_models/FCN_BO.log > surrogate_models/FCN_BO_clean.txt


from bayes_opt import BayesianOptimization
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


np.random.seed(42)
torch.manual_seed(42)

class FCNClassifier(nn.Module):
    def __init__(self, input_dim, bn_momentum):
        super(FCNClassifier, self).__init__()

        # parameters optimized with lc only
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=8, padding=3)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
        
        # Batch Normalization layers
        self.bn1 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-4)
        self.bn2 = nn.BatchNorm1d(num_features=256, momentum=bn_momentum, eps=1e-4)
        self.bn3 = nn.BatchNorm1d(num_features=128, momentum=bn_momentum, eps=1e-4)

        
        # Global Average Pooling layer
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)


    def forward(self, x):
        fcn_input = x.transpose(1, 2)# Transpose to (batch_size, input_dim/channels, sequence_length)

        x = F.relu(self.bn1(self.conv1(fcn_input)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.global_avg_pool(x)
        x = torch.flatten(x, start_dim=1)

        return x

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
            # if self.verbose and new_lr != param_group['lr']:
                # print(f'Reducing learning rate from {param_group["lr"]:.6f} to {new_lr:.6f}')
            param_group['lr'] = new_lr


np.random.seed(42)
device = set_device()

X_path = '/home/anne/scripts/depAI_proj/data/X_test.pt'
y_path = '/home/anne/scripts/depAI_proj/target_model/results/y_test_pred.pt'

results_path = '/home/anne/scripts/depAI_proj/surrogate_models/results_fcn/'
best_path = '/home/anne/scripts/depAI_proj/surrogate_models/fcn_bo_best.pth'

#load data
X = torch.load(X_path).float()
y = torch.load(y_path).long()

# Reshape the data so that it is in the form [samples, timesteps, features], where features = 1
X = X.unsqueeze(2)
y = y.squeeze()

# Split the data into training, validation, and testing sets
X_rem, X_test, y_rem, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # don't stratify so that label distribution matches ground truth labels
X_train, X_val, y_train, y_val = train_test_split(X_rem, y_rem, test_size=0.1, random_state=42, stratify=y_rem)

# Create Datasets
train_set = CustomDataset(X_train, y_train)
val_set = CustomDataset(X_val, y_val)
test_set = CustomDataset(X_test, y_test)


def objective(batch_size,
              learning_rate,
              bn_momentum,
              y_test=y_test,
              test_set=test_set,
              train_set=train_set,
              val_set=val_set):

    try:
        # Read mappings
        batch_mapping = {0: 16, 1: 32, 2: 64, 3: 128, 4: 256}

        # --------------------------------------------
        batch_size = batch_mapping[int(batch_size)]
        input_dim = 1  
        output_dim = 2   
        num_epochs =  1000
        # --------------------------------------------

        # Create DataLoaders
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

        # Set up Model
        patience, trials = 50, 0
        best_acc = 0
        model = FCNClassifier(input_dim,
                            bn_momentum
                            ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = CustomReduceLROnPlateau(optimizer, factor=1/(2)**(1/3), patience=45, min_lr=1e-4, verbose=True)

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
            # if epoch % 5 == 0:
                # print(f'Epoch: {epoch:3d}. Train Loss: {average_train_loss:.4f}. Train Acc: {train_acc:2.2%}. Val Loss: {average_val_loss:.4f}. Val Acc: {val_acc:2.2%}')

            if val_acc > best_acc:
                trials = 0
                best_acc = val_acc
                best_acc_train = train_acc
                torch.save(model.state_dict(), best_path)
                # print(f'Epoch: {epoch:3d}. Train Loss: {average_train_loss:.4f}. Train Acc: {train_acc:2.2%}. Val Loss: {average_val_loss:.4f}. Val Acc: {val_acc:2.2%}')
                # print(f'Epoch {epoch} best model saved with accuracy: {best_acc:2.2%}')
            else:
                trials += 1
                if trials >= patience:
                    # print(f'Early stopping on epoch {epoch}')
                    break
            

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

        # Calculate accuracy
        test_acc = accuracy_score(y_test, predictions)

        return test_acc
    
    finally:
        
        del model
        del optimizer
        del train_loader, val_loader, test_loader
        torch.cuda.empty_cache()


pbounds = {
    'batch_size': (0, 4.99),
    'learning_rate': (0.0001, 0.1),
    'bn_momentum': (0.0, 0.99),
}

# Perform Bayesian optimization
optimizer = BayesianOptimization(
    f=objective,
    pbounds=pbounds,
    verbose=2,
    random_state=42,
)

start = time.time()
optimizer.maximize(init_points=100, n_iter=200)
end = time.time()
print('Bayes optimization takes {:.2f} seconds to tune'.format(end - start))
print(optimizer.max)
