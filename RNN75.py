import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import warnings
import sys
import time
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

def print_progress_bar(iteration, total, prefix='', suffix='', length=50):
    percent = f"{100 * (iteration / float(total)):.1f}"
    filled = int(length * iteration // total)
    bar = '█' * filled + '░' * (length - filled)
    sys.stdout.write(f'\r{prefix} |{bar}| {percent}% {suffix}')
    sys.stdout.flush()

def animate_text(text, delay=0.03):
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(delay)
    print()

class HardTimeSeriesDataset(Dataset):
    def __init__(self, num_samples=8000, seq_length=30, num_features=15, train=True):
        self.seq_length = seq_length
        self.num_features = num_features
        self.num_samples = num_samples
        self.train = train
        
        self.data = []
        self.labels = []
        
        positive_ratio = 0.48 if train else 0.48
        
        for i in range(num_samples):
            print_progress_bar(i + 1, num_samples, 
                             prefix=f'{"Training" if train else "Test"} Data:', 
                             suffix='Complete')
            
            t = np.linspace(0, 4*np.pi, seq_length)
            
            base_signal = (
                np.sin(1.5*t) + 
                0.5*np.sin(3.8*t + np.random.normal(0, 0.4)) +
                0.3*np.sin(6.2*t + np.random.normal(0, 0.3)) +
                0.2*np.cos(2.5*t) +
                0.2*np.random.normal(0, 0.2, seq_length)
            )
            
            high_freq_noise = 0.3 * np.sin(15*t + np.random.normal(0, 0.8))
            base_signal += high_freq_noise
            
            features = []
            for j in range(num_features):
                phase_noise = np.random.normal(0, 0.5)
                freq_noise = np.random.normal(1, 0.2)
                amp_noise = np.random.normal(1, 0.15)
                
                feature_signal = amp_noise * np.sin(freq_noise*t + j*0.3 + phase_noise)
                
                correlated_noise = np.random.normal(0, 0.3, seq_length) * (1 + 0.1*j)
                uncorrelated_noise = np.random.normal(0, 0.2, seq_length)
                
                feature_signal += correlated_noise + uncorrelated_noise
                features.append(feature_signal)
            
            features = np.array(features).T
            
            fft_vals = np.fft.fft(base_signal)[1:6]
            spectral_energy = np.sum(np.abs(fft_vals)**2)
            spectral_centroid = np.sum(np.arange(1, 6) * np.abs(fft_vals)) / (spectral_energy + 1e-8)
            zero_crossings = np.sum(np.diff(np.signbit(base_signal)))
            autocorr_lag1 = np.correlate(base_signal[:-1], base_signal[1:])[0] / (seq_length - 1)
            trend = np.polyfit(np.arange(seq_length), base_signal, 1)[0]
            volatility = np.std(np.diff(base_signal))
            mean_val = np.mean(base_signal)
            
            condition1 = spectral_centroid > 2.8 and spectral_energy < 12
            condition2 = spectral_centroid < 2.5 and spectral_energy > 7
            condition3 = trend > 0.01 and volatility < 0.5
            condition4 = trend < -0.008 and volatility > 0.35
            condition5 = autocorr_lag1 > 0.15
            condition6 = zero_crossings > 13
            
            if (condition1 or condition2) and (condition5 or condition6):
                label = 1
            elif condition3 and mean_val > 0:
                label = 1
            elif condition4 and mean_val < 0:
                label = 1
            else:
                label = 0
            
            if i < num_samples * positive_ratio:
                if np.random.random() < 0.4:
                    label = 0
            else:
                if np.random.random() < 0.4:
                    label = 1
            
            if np.random.random() < 0.08:
                label = 1 - label
                
            self.data.append(features.astype(np.float32))
            self.labels.append(label)
        
        print()
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx], dtype=torch.long)

class BaselineLSTM(nn.Module):
    def __init__(self, input_size=15, hidden_size=96, num_layers=3, num_classes=2, dropout=0.2):
        super(BaselineLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout)
        
        self.bn = nn.BatchNorm1d(hidden_size)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.fc(out)
        return out

def train_model():
    batch_size = 64
    learning_rate = 0.001
    num_epochs = 60
    hidden_size = 96
    num_layers = 3
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*70)
    animate_text(" TIME SERIES CLASSIFICATION CHALLENGE", 0.05)
    print("="*70 + "\n")
    
    animate_text(f"  Device: {device}", 0.02)
    print()
    
    train_dataset = HardTimeSeriesDataset(num_samples=10000, train=True)
    val_dataset = HardTimeSeriesDataset(num_samples=1500, train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = BaselineLSTM(
        input_size=15, 
        hidden_size=hidden_size, 
        num_layers=num_layers, 
        num_classes=2,
        dropout=0.2
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    
    criterion = nn.CrossEntropyLoss()
    
    print("\n" + "="*70)
    animate_text(" TRAINING BASELINE MODEL", 0.05)
    print("="*70 + "\n")
    
    best_val_acc = 0
    patience_counter = 0
    max_patience = 15
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(device), targets.to(device)
            
            outputs = model(data)
            loss = criterion(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()
            
            print_progress_bar(batch_idx + 1, len(train_loader), 
                             prefix=f'Epoch {epoch+1}/{num_epochs}', 
                             suffix=f'Loss: {loss.item():.4f}')
        
        train_acc = 100 * train_correct / train_total
        
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(device), targets.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()
        
        val_acc = 100 * val_correct / val_total
        
        print(f'\n Epoch [{epoch+1}/{num_epochs}] | '
              f'Train Loss: {train_loss/len(train_loader):.4f} | '
              f'Train Acc: {train_acc:.2f}% | '
              f'Val Acc: {val_acc:.2f}%')
        
        if val_acc > best_val_acc:
            print(f' New best validation accuracy: {val_acc:.2f}%')
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'final_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
        
        scheduler.step()
        
        if patience_counter >= max_patience:
            print(f'\n  Early stopping at epoch {epoch+1}')
            break
        
        print()
    
    print("="*70)
    print(f' Best Validation Accuracy: {best_val_acc:.2f}%')
    print("="*70 + "\n")
    
    test_dataset = HardTimeSeriesDataset(num_samples=2000, train=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    animate_text(" Evaluating on test set...", 0.03)
    
    model.load_state_dict(torch.load('final_model.pth'))
    model.eval()
    
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for i, (data, targets) in enumerate(test_loader):
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            test_total += targets.size(0)
            test_correct += (predicted == targets).sum().item()
            print_progress_bar(i + 1, len(test_loader), prefix='Testing:', suffix='Complete')
    
    test_acc = 100 * test_correct / test_total
    
    print("\n\n" + "="*70)
    print(f' FINAL TEST ACCURACY: {test_acc:.2f}%')
    print("="*70)
    
    return test_acc

if __name__ == "__main__":
    final_accuracy = train_model()
    
    model = BaselineLSTM()
    model.load_state_dict(torch.load('final_model.pth'))
    
    param_count = sum(p.numel() for p in model.parameters())
    
    import os
    file_size = os.path.getsize('final_model.pth') / 1024
    
    print(f'\n Model Parameters: {param_count:,}')
    print(f' Model File Size: {file_size:.2f} KB')
    
    print("\n" + "="*70)
    animate_text(" CAN YOU BEAT THE BASELINE?", 0.05)
    print("="*70 + "\n")
    
    animate_text("Your challenge: Improve this model from 75% to 80%+ accuracy!", 0.02)
    print("\n Here are some ideas to try:\n")
    
    improvements = [
        "1. Make the LSTM bidirectional",
        "2. Add attention mechanism (don't just use the last timestep)",
        "3. Increase hidden size to 128 or 256",
        "4. Try GRU instead of LSTM",
        "5. Add weighted loss to handle class imbalance",
        "6. Implement layer normalization",
        "7. Add residual connections",
        "8. Create an ensemble of multiple models",
        "9. Use data augmentation techniques",
        "10. Try focal loss for hard examples"
    ]
    
    for improvement in improvements:
        time.sleep(0.1)
        print(f"   {improvement}")
    
    print("\n" + "="*70)
    if 75 <= final_accuracy <= 79:
        animate_text(" BASELINE ESTABLISHED: Ready for competition!", 0.03)
    print("="*70 + "\n")