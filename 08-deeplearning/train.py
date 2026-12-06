# Import tools for file paths and reproducible random splitting.
from pathlib import Path
import random

# Import NumPy and PyTorch.
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

# Import helpers for loading and transforming images.
from torchvision import datasets, transforms


# Set the random seed so the split and model initialization are repeatable.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Use the CPU explicitly my machine is a potato!.
device = torch.device("cpu")

# Point to the folder that contains one subfolder per hair class.
DATA_DIR = Path("data/train")

# Set the batch size requested by the homework.
BATCH_SIZE = 20

# Use fewer data-loading processes to keep memory use low.
NUM_WORKERS = 0


# These are the homework's standard image preparation steps.
base_transform = transforms.Compose([
    transforms.Resize((200, 200)),  # Make every image the same size.
    transforms.ToTensor(),          # Convert pixels to a PyTorch tensor.
    transforms.Normalize(           # Scale RGB channels using ImageNet statistics.
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# Add random changes for training images in the second training phase.
augmented_transform = transforms.Compose([
    transforms.Resize((200, 200)),  # Start from a consistent image size.
    transforms.RandomRotation(50),  # Rotate by a random angle up to 50 degrees.
    transforms.RandomResizedCrop(   # Crop and resize a random part of the image.
        200, scale=(0.9, 1.0), ratio=(0.9, 1.1)
    ),
    transforms.RandomHorizontalFlip(),  # Sometimes mirror the image.
    transforms.ToTensor(),              # Convert the result to a tensor.
    transforms.Normalize(               # Apply the same channel scaling.
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# Load image names and labels without loading all image pixels into RAM.
# ImageFolder expects data/train/class_name/image.jpg for each class.
base_dataset = datasets.ImageFolder(DATA_DIR, transform=base_transform)

# Print the folder-to-label mapping so we know which class is label 0 or 1.
print("Class mapping:", base_dataset.class_to_idx)

# Make a shuffled list of all image indices using the fixed seed.
indices = torch.randperm(len(base_dataset), generator=torch.Generator().manual_seed(SEED)).tolist()

# Reserve 20% of the images for development and use the rest for training.
dev_size = int(0.2 * len(indices))
dev_indices = indices[:dev_size]
train_indices = indices[dev_size:]

# Load the same image files with augmented transforms for the training subset.
augmented_dataset = datasets.ImageFolder(DATA_DIR, transform=augmented_transform)

# Build datasets from the chosen indices; the dev subset uses no augmentation.
train_dataset = Subset(base_dataset, train_indices)
dev_dataset = Subset(base_dataset, dev_indices)
augmented_train_dataset = Subset(augmented_dataset, train_indices)

# Create batches; only training data is shuffled.
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
)
dev_loader = DataLoader(
    dev_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
)
augmented_train_loader = DataLoader(
    augmented_train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
)


# Define the CNN required by the homework.
class HairCNN(nn.Module):
    def __init__(self):
        super().__init__()  # Initialize PyTorch's model base class.

        # Convolution: 3 RGB input channels become 32 feature maps.
        self.conv = nn.Conv2d(
            in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=0
        )

        # Max pooling halves the width and height from 198 to 99.
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 32 feature maps of 99 by 99 pixels are flattened into one vector.
        self.fc1 = nn.Linear(32 * 99 * 99, 64)

        # One output number (a logit) for binary classification.
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # Apply convolution, ReLU, and max pooling in sequence.
        x = self.pool(torch.relu(self.conv(x)))

        # Flatten each image's feature maps, keeping the batch dimension.
        x = torch.flatten(x, start_dim=1)

        # Apply the 64-neuron layer and its ReLU activation.
        x = torch.relu(self.fc1(x))

        # Return the output logit; the loss function handles sigmoid internally.
        return self.fc2(x)


# Create the model on the CPU.
model = HairCNN().to(device)

# BCEWithLogitsLoss is the appropriate loss for one binary output logit.
criterion = nn.BCEWithLogitsLoss()

# Use the optimizer and settings specified in the homework.
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

# Count the model parameters and print the result for Question 2.
parameter_count = sum(parameter.numel() for parameter in model.parameters())
print("Parameters:", parameter_count)


# Train for one phase and return loss and accuracy for each epoch.
def run_epochs(training_loader, number_of_epochs, phase_name):
    # Store the measurements so we can calculate the homework answers later.
    history = {"train_loss": [], "train_acc": [], "dev_loss": [], "dev_acc": []}

    # Repeat the training and evaluation process for the requested epochs.
    for epoch in range(number_of_epochs):
        model.train()  # Enable training behavior.
        train_loss_sum = 0.0  # Sum loss weighted by batch size.
        train_correct = 0     # Count correct training predictions.
        train_total = 0       # Count training examples.

        # Process one batch at a time to limit memory use.
        for images, labels in training_loader:
            images = images.to(device)  # Move the batch to the CPU.
            labels = labels.float().unsqueeze(1).to(device)  # Shape labels as (batch, 1).

            optimizer.zero_grad()       # Clear gradients from the prior batch.
            logits = model(images)      # Compute predictions as raw logits.
            loss = criterion(logits, labels)  # Compare logits with the correct labels.
            loss.backward()             # Compute gradients for the model weights.
            optimizer.step()             # Update the weights.

            train_loss_sum += loss.item() * images.size(0)  # Accumulate batch loss.
            predictions = (torch.sigmoid(logits) >= 0.5).float()  # Convert logits to 0/1.
            train_correct += (predictions == labels).sum().item()  # Count correct labels.
            train_total += labels.size(0)  # Count images in this batch.

        # Switch off gradient tracking and evaluate on the held-out dev data.
        model.eval()
        dev_loss_sum = 0.0
        dev_correct = 0
        dev_total = 0

        with torch.no_grad():
            for images, labels in dev_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)

                logits = model(images)
                loss = criterion(logits, labels)

                dev_loss_sum += loss.item() * images.size(0)
                predictions = (torch.sigmoid(logits) >= 0.5).float()
                dev_correct += (predictions == labels).sum().item()
                dev_total += labels.size(0)

        # Divide totals by example counts to get average losses and accuracies.
        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total
        dev_loss = dev_loss_sum / dev_total
        dev_acc = dev_correct / dev_total

        # Save all measurements for later calculations.
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["dev_loss"].append(dev_loss)
        history["dev_acc"].append(dev_acc)

        # Print the epoch results so we can follow progress.
        print(
            f"{phase_name} epoch {epoch + 1}/{number_of_epochs}: "
            f"train loss={train_loss:.4f}, train acc={train_acc:.4f}, "
            f"dev loss={dev_loss:.4f}, dev acc={dev_acc:.4f}"
        )

    # Give the recorded values back to the caller.
    return history


# Run the first 10 epochs using ordinary resized and normalized images.
first_history = run_epochs(train_loader, 10, "Base")

# Run 10 more epochs with augmentation, continuing the same model and optimizer.
augmented_history = run_epochs(augmented_train_loader, 10, "Augmented")
