    from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Set random seeds for reproducibility.
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# This script uses the CPU.
device = torch.device("cpu")

# Set the dataset folders, batch size, and data-loader worker count.
TRAIN_DIR = Path("data/train")
TEST_DIR = Path("data/test")
BATCH_SIZE = 20
NUM_WORKERS = 0


# Resize, convert, and normalize images for the first training phase and evaluation.
base_transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# Apply the homework's random augmentations to training images in phase two.
augmented_transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.RandomRotation(50),
    transforms.RandomResizedCrop(
        200, scale=(0.9, 1.0), ratio=(0.9, 1.1)
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# Load training and test images with the basic transform.
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=base_transform)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=base_transform)

# Load the training images again, this time with augmentation.
augmented_train_dataset = datasets.ImageFolder(
    TRAIN_DIR, transform=augmented_transform
)

# Show how folder names map to numeric labels.
print("Training class mapping:", train_dataset.class_to_idx)
print("Test class mapping:", test_dataset.class_to_idx)

# Verify that the training and test folders use the same label mapping.
if train_dataset.class_to_idx != test_dataset.class_to_idx:
    raise ValueError("Training and test folders have different class mappings.")

# Create batches. Shuffle training images, but keep test images in order.
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)
augmented_train_loader = DataLoader(
    augmented_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
)


# Define the CNN.
class HairCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Convert the 3 RGB channels into 32 feature maps.
        self.conv = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=0,
        )

        # Halve the feature-map width and height.
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # The convolution and pooling produce 32 feature maps of size 99 by 99.
        self.fc1 = nn.Linear(32 * 99 * 99, 64)

        # Produce one output logit for binary classification.
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # Apply convolution, ReLU activation, and max pooling.
        x = self.pool(torch.relu(self.conv(x)))

        # Flatten each image's feature maps into a vector.
        x = torch.flatten(x, start_dim=1)

        # Apply the 64-neuron layer and its ReLU activation.
        x = torch.relu(self.fc1(x))

        # Return a logit; BCEWithLogitsLoss handles sigmoid internally.
        return self.fc2(x)


# Create a fresh model.
model = HairCNN().to(device)

# Use binary cross-entropy for the binary output logit.
criterion = nn.BCEWithLogitsLoss()

# Set the optimizer and its homework-specified parameters.
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.002,
    momentum=0.8,
)

# Count and display the model's trainable parameters.
parameter_count = sum(parameter.numel() for parameter in model.parameters())
print("Parameters:", parameter_count)


# Train for the requested number of epochs and evaluate on the test set.
def run_epochs(training_loader, number_of_epochs, phase_name):
    # Keep per-epoch measurements so we can calculate the homework answers.
    history = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }

    for epoch in range(number_of_epochs):
        # Put the model in training mode.
        model.train()

        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        # Train on one batch at a time to limit memory use.
        for images, labels in training_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            # Clear old gradients, calculate predictions and loss, then update weights.
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            # Accumulate loss and count correct predictions.
            train_loss_sum += loss.item() * images.size(0)
            predictions = (torch.sigmoid(logits) > 0.5).float()
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

        # Switch to evaluation mode and disable gradient calculations.
        model.eval()
        test_loss_sum = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            # Evaluate on the held-out test set.
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)

                logits = model(images)
                loss = criterion(logits, labels)

                test_loss_sum += loss.item() * images.size(0)
                predictions = (torch.sigmoid(logits) > 0.5).float()
                test_correct += (predictions == labels).sum().item()
                test_total += labels.size(0)

        # Calculate average loss and accuracy for this epoch.
        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total
        test_loss = test_loss_sum / test_total
        test_acc = test_correct / test_total

        # Save results for later calculations.
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        # Print this epoch's results.
        print(
            f"{phase_name} epoch {epoch + 1}/{number_of_epochs}: "
            f"train loss={train_loss:.4f}, train acc={train_acc:.4f}, "
            f"test loss={test_loss:.4f}, test acc={test_acc:.4f}"
        )

    return history


# Train the model for the first 10 epochs without augmentation.
first_history = run_epochs(
    training_loader=train_loader,
    number_of_epochs=10,
    phase_name="Base",
)

# Continued training the same model and optimizer for 10 augmented epochs.
augmented_history = run_epochs(
    training_loader=augmented_train_loader,
    number_of_epochs=10,
    phase_name="Augmented",
)


# Calculate the requested statistics from the recorded measurements.
median_train_accuracy = float(np.median(first_history["train_acc"]))
std_train_loss = float(np.std(first_history["train_loss"]))
mean_augmented_test_loss = float(np.mean(augmented_history["test_loss"]))
average_last_five_test_accuracy = float(np.mean(augmented_history["test_acc"][5:10]))

print("\nHomework statistics:")
print(f"Median first-phase training accuracy: {median_train_accuracy:.4f}")
print(f"Std. dev. of first-phase training loss: {std_train_loss:.4f}")
print(f"Mean augmented-phase test loss: {mean_augmented_test_loss:.4f}")
print(
    "Average augmented-phase test accuracy, epochs 6–10: "
    f"{average_last_five_test_accuracy:.4f}"
)


# Create one sample input with the same shape as a training image.
example_input = torch.randn(1, 3, 200, 200, device=device)

# Export the model graph and store its weights in an external data file.
torch.onnx.export(
    model,
    example_input,
    "hair_model.onnx",
    input_names=["images"],
    output_names=["logits"],
    dynamic_axes={
        "images": {0: "batch_size"},
        "logits": {0: "batch_size"},
    },
    external_data=True,
)