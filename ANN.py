import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class ANNCompetitionDataset(Dataset):
    def __init__(self, num_samples=10000, num_features=50, train=True):
        self.num_features = num_features
        self.num_samples = num_samples
        self.train = train
        
        self.data = []
        self.labels = []
        
        # Create some class imbalance
        positive_ratio = 0.45 if train else 0.45
        
        for i in range(num_samples):
            # Generate complex feature relationships
            features = np.random.normal(0, 1, num_features)
            
            # Create complex non-linear relationships between features
            # Feature groups with different patterns
            group1 = features[:15]
            group2 = features[15:30]
            group3 = features[30:40]
            group4 = features[40:]
            
            # Complex interactions between feature groups (FIXED BROADCASTING)
            interaction1 = np.sum(group1[:10] * group2[:10]) / 10  # Same size
            interaction2 = np.prod(group3[:5]) * np.sum(group3[5:])
            interaction3 = np.mean(group4**2) - np.var(group4)
            
            # Non-linear transformations
            non_linear1 = np.tanh(np.sum(np.sin(group1) * np.cos(group1)))  # Same group
            non_linear2 = np.log1p(np.abs(np.sum(group2 * group3[:10])))    # Same size
            non_linear3 = np.exp(-0.5 * np.var(group2))
            
            # Polynomial features
            poly1 = np.sum(group1**2) - np.sum(group1)**2
            poly2 = np.mean(group2 * group3[:10] * group4[:10])  # Same size
            
            # Create complex decision boundary
            boundary_condition = (
                (interaction1 > 0.2 and interaction2 < -0.1) or
                (interaction3 > 0.5 and non_linear1 < -0.3) or
                (non_linear2 > 1.2 and non_linear3 < 0.7) or
                (poly1 > 2.0 and poly2 < 1.0)
            )
            
            # Additional complex conditions
            secondary_condition = (
                (np.percentile(features, 75) - np.percentile(features, 25) > 1.5) or
                (np.sum(features[:20] > 0) > 12 and np.sum(features[20:] < 0) > 15) or
                (np.mean(features[:25] * features[25:50]) > 0.1)  # Fixed correlation
            )
            
            # Final label with complex logic
            if boundary_condition:
                if secondary_condition and (np.mean(features) > -0.1):
                    label = 1
                else:
                    label = 0
            else:
                if (np.std(features) > 1.2) or (np.max(features) - np.min(features) > 4.5):
                    label = 1
                else:
                    label = 0
            
            # ENFORCE CLASS IMBALANCE
            if i < num_samples * positive_ratio:
                if np.random.random() < 0.65:  # Bias toward class 0
                    label = 0
            else:
                if np.random.random() < 0.65:  # Bias toward class 1
                    label = 1
            
            # HIGH LABEL NOISE (15%)
            if np.random.random() < 0.15:
                label = 1 - label
            
            # Add some feature noise
            features += np.random.normal(0, 0.3, num_features)
                
            self.data.append(features.astype(np.float32))
            self.labels.append(label)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx], dtype=torch.long)

class VerySuboptimalANN(nn.Module):
    def __init__(self, input_size=50, num_classes=2):
        super(VerySuboptimalANN, self).__init__()
        
        # EXTREMELY SUBOPTIMAL ARCHITECTURE
        self.layer1 = nn.Linear(input_size, 24)  # Too small - bottleneck
        self.layer2 = nn.Linear(24, 96)  # Bad progression
        self.layer3 = nn.Linear(96, 16)  # Severe bottleneck
        self.layer4 = nn.Linear(16, num_classes)
        
        # TERRIBLE INITIALIZATION
        nn.init.uniform_(self.layer1.weight, -0.3, 0.3)  # Poor range
        nn.init.constant_(self.layer1.bias, 0.5)  # High bias
        nn.init.uniform_(self.layer2.weight, -0.2, 0.2)
        nn.init.constant_(self.layer2.bias, 0.3)
        nn.init.uniform_(self.layer3.weight, -0.4, 0.4)  # Very poor
        nn.init.constant_(self.layer3.bias, 0.6)
        
        # NO DROPOUT, NO BATCHNORM - INTENTIONAL WEAKNESS
    
    def forward(self, x):
        x = torch.tanh(self.layer1(x))  # Wrong activation - causes saturation
        x = torch.tanh(self.layer2(x))  # More saturation
        x = torch.tanh(self.layer3(x))  # Severe saturation
        x = self.layer4(x)
        return x

def train_model():
    # DELIBERATELY POOR HYPERPARAMETERS
    batch_size = 512  # Too large
    learning_rate = 0.1  # Dangerously high
    num_epochs = 15
    weight_decay = 0.0  # No regularization
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets with limited data
    train_dataset = ANNCompetitionDataset(num_samples=6000, train=True)
    val_dataset = ANNCompetitionDataset(num_samples=1500, train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize very suboptimal model
    model = VerySuboptimalANN(input_size=50, num_classes=2).to(device)
    
    # TERRIBLE OPTIMIZER CHOICE
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.0, weight_decay=weight_decay)
    
    criterion = nn.CrossEntropyLoss()
    
    print("Starting ANN training with SUBOPTIMAL configuration...")
    print("=" * 70)
    
    best_val_acc = 0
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
            # No gradient clipping - let gradients explode
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()
        
        train_acc = 100 * train_correct / train_total
        
        # Validation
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
        
        print(f'Epoch [{epoch+1}/{num_epochs}], '
              f'Train Loss: {train_loss/len(train_loader):.4f}, '
              f'Train Acc: {train_acc:.2f}%, '
              f'Val Acc: {val_acc:.2f}%')
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'final_model.pth')
    
    print("=" * 70)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    
    # Final test
    test_dataset = ANNCompetitionDataset(num_samples=2000, train=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model.load_state_dict(torch.load('final_model.pth'))
    model.eval()
    
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            test_total += targets.size(0)
            test_correct += (predicted == targets).sum().item()
    
    test_acc = 100 * test_correct / test_total
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    
    return test_acc

if __name__ == "__main__":
    final_accuracy = train_model()
    
    # Model info
    model = VerySuboptimalANN(input_size=50)
    model.load_state_dict(torch.load('final_model.pth'))
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"\nModel Parameters: {param_count:,}")
    
    torch.save(model.state_dict(), 'final_model.pth')
    import os
    file_size = os.path.getsize('final_model.pth') / 1024
    print(f"Model File Size: {file_size:.2f} KB")
    
    print(f"\n🏁 ANN BASELINE MODEL ACCURACY: {final_accuracy:.2f}%")
    
    if 76 <= final_accuracy <= 80:
        print("🎯 PERFECT! Ideal ANN baseline for competition")
        print("📊 Participants need >80% accuracy")
    elif final_accuracy < 76:
        print("⚠️  Too low - but participants can easily improve")
    else:
        print("⚠️  Too high - but reaching 85%+ will be challenging")
    
    print("\n🔧 KEY OPTIMIZATIONS FOR PARTICIPANTS:")
    print("1. Better Architecture: 128 → 64 → 32 → 2 (proper sizing)")
    print("2. Use ReLU/LeakyReLU instead of Tanh")
    print("3. Add Batch Normalization after each layer")
    print("4. Reduce learning rate to 0.001-0.01")
    print("5. Use AdamW optimizer with weight decay (1e-4)")
    print("6. Add proper dropout (0.2-0.3)")
    print("7. Implement learning rate scheduling (Cosine/Step)")
    print("8. Add gradient clipping (max_norm=1.0)")
    print("9. Better weight initialization (Xavier/Kaiming)")
    print("10. Add skip connections or more layers")
    print("")
    print("💡 Expected Performance Improvements:")
    print("   Basic tuning: 78% → 82-83%")
    print("   Good architecture: 78% → 85-86%") 
    print("   Expert tuning: 78% → 88-90%")