import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Hyperparameters (Tuned for better accuracy) ---
# We treat the 28x28 image as 28 time-steps of 28 features each
INPUT_SIZE = 28
SEQUENCE_LENGTH = 28
HIDDEN_SIZE = 128         # Increased from 64 for more capacity
NUM_LAYERS = 2            # Increased from 1 for a deeper model
NUM_CLASSES = 10
NUM_EPOCHS = 5            # Increased from 3 for better convergence
BATCH_SIZE = 64
LEARNING_RATE = 0.001     # Adjusted for Adam optimizer

# --- Model Definition (Improved: Bidirectional LSTM) ---
class RNNModel(nn.Module):
    #FIX: Corrected __init__ (was _init_)
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(RNNModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # UPGRADE: Using LSTM instead of simple RNN
        # UPGRADE: Using bidirectional=True to read sequence in both directions
        # UPGRADE: Added dropout for regularization since we have >1 layer
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=0.2 
        )
        
        # UPGRADE: Adjust FC layer input size
        # (hidden_size * 2) because it's bidirectional
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x shape from loader: (batch_size, 1, 28, 28)
        # Reshape to: (batch_size, 28, 28) for RNN (seq_length, input_size)
        x = x.squeeze(1) 
        
        # Set initial hidden and cell states
        # (num_layers * 2) because it's bidirectional
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(DEVICE)
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(DEVICE)
        
        # Forward propagate LSTM
        # out shape: (batch_size, seq_length, hidden_size * 2)
        out, _ = self.lstm(x, (h0, c0))
        
        # Get the output of the last time step
        # out shape: (batch_size, hidden_size * 2)
        out = out[:, -1, :]
        
        # Pass to fully connected layer
        out = self.fc(out)
        return out

print(f"--- TUNED LSTM MODEL ---")
print(f"Using device: {DEVICE}")

# --- Load MNIST Dataset ---
transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize((0.1307,), (0.3081,))]) # MNIST mean and std

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- Initialize Model, Loss, and Optimizer ---
model = RNNModel(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
# UPGRADE: Switched to Adam optimizer for faster convergence
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) 

# --- Training Function ---
def train_model(epoch):
    model.train()
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        # CLEAN: Removed reshape, just send to device
        # Model's forward pass now handles the squeeze
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {avg_loss:.4f}')

# --- Evaluation Function ---
def check_accuracy():
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            # CLEAN: Removed reshape, just send to device
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'--- Model Accuracy: {accuracy:.2f} % ---')
    return accuracy

# --- Run Training and Evaluation ---
for epoch in range(NUM_EPOCHS):
    train_model(epoch)
    check_accuracy() # Check accuracy after each epoch

print("Training finished.")

# --- Save the Tuned Model ---
OUTPUT_FILE = "rnn_tuned_lstm.pth"
torch.save(model.state_dict(), OUTPUT_FILE)
print(f"Tuned model saved to {OUTPUT_FILE}")