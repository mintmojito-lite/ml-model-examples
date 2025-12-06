import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# RNN-specific parameters
# Treating 28x28 image as 28 time-steps of 28 features each
INPUT_SIZE = 28
SEQUENCE_LENGTH = 28
HIDDEN_SIZE = 64
NUM_LAYERS = 1
NUM_CLASSES = 10
NUM_EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.01

# --- Model Definition (Simple RNN) ---
class RNN(nn.Module):
    # CORRECTED: The constructor must be __init__ (double underscore)
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(RNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Using a basic RNN cell. Consider nn.LSTM or nn.GRU for tuning!
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        
        # Fully connected layer for classification
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x shape: (batch_size, 1, 28, 28) from DataLoader
        # Reshape to: (batch_size, sequence_length, input_size) = (N, 28, 28) for RNN
        # The input x passed to forward from the training loop is already (N, 28, 28)
        # but keep the squeeze/reshape logic for robustness if the training loop were changed.
        
        # This check is actually necessary if the train/test loops pass the DataLoader's output directly.
        if x.dim() == 4:
            x = x.squeeze(1) # Removes the channel dimension (N, 1, 28, 28) -> (N, 28, 28)
        
        # Set initial hidden state: (num_layers, batch_size, hidden_size)
        # x.size(0) is the batch size (N)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(DEVICE)
        
        # Forward propagate RNN
        # out shape: (batch_size, seq_length, hidden_size)
        out, _ = self.rnn(x, h0)
        
        # Get the output of the last time step for classification
        out = out[:, -1, :]
        
        # Pass to fully connected layer
        out = self.fc(out)
        return out

print(f"--- RNN BASELINE ---")
print(f"Using device: {DEVICE}")

# --- Load MNIST Dataset ---
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- Initialize Model, Loss, and Optimizer ---
model = RNN(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
# Consider optim.Adam for tuning!
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE) 

# --- Training Loop ---
for epoch in range(NUM_EPOCHS):
    model.train()
    for i, (images, labels) in enumerate(train_loader):
        # Reshape images from (N, 1, 28, 28) to (N, SEQUENCE_LENGTH, INPUT_SIZE) = (N, 28, 28)
        images = images.reshape(-1, SEQUENCE_LENGTH, INPUT_SIZE).to(DEVICE)
        labels = labels.to(DEVICE)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {loss.item():.4f}')

# --- Test the Model ---
model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        # Reshape for RNN input
        images = images.reshape(-1, SEQUENCE_LENGTH, INPUT_SIZE).to(DEVICE)
        labels = labels.to(DEVICE)
        
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'--- Baseline RNN Accuracy: {accuracy:.2f} % ---')

# --- Save the Baseline Model ---
OUTPUT_FILE = "rnn_baseline.pth"
torch.save(model.state_dict(), OUTPUT_FILE)
print(f"Model saved to {OUTPUT_FILE}")
print("You can now start tuning this model!")