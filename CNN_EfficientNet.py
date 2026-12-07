
import time
import copy
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ==========================================
# 1. Configuration
# ==========================================

DEVICE = torch.device("cpu")

BATCH_SIZE = 16
EPOCHS = 3
NUM_CLASSES = 10

TRAIN_SIZE = 10000
TEST_SIZE = 2000

print("Using device:", DEVICE)


# ==========================================
# 2. Load CIFAR-10 Dataset
# ==========================================

cnn_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

efficientnet_transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

train_base = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True
)

test_base = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True
)

train_indices = list(range(TRAIN_SIZE))
test_indices = list(range(TEST_SIZE))

train_cnn = Subset(
    torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        transform=cnn_transform
    ),
    train_indices
)

test_cnn = Subset(
    torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        transform=cnn_transform
    ),
    test_indices
)

train_eff = Subset(
    torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        transform=efficientnet_transform
    ),
    train_indices
)

test_eff = Subset(
    torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        transform=efficientnet_transform
    ),
    test_indices
)

train_loader_cnn = DataLoader(
    train_cnn, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

test_loader_cnn = DataLoader(
    test_cnn, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

train_loader_eff = DataLoader(
    train_eff, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

test_loader_eff = DataLoader(
    test_eff, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

print("Training images:", TRAIN_SIZE)
print("Testing images:", TEST_SIZE)


# ==========================================
# 3. Build Custom CNN from Scratch
# ==========================================

class CustomCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ==========================================
# 4. Build Pre-trained EfficientNet-B0
# ==========================================

def build_efficientnet():

    weights = EfficientNet_B0_Weights.DEFAULT

    model = efficientnet_b0(weights=weights)

    # Freeze pre-trained feature extractor
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace final classification layer
    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features, NUM_CLASSES
    )

    return model


# ==========================================
# 5. Training Function
# ==========================================

def train_model(model, train_loader, model_name):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001
    )

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        print(
            f"{model_name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {avg_loss:.4f}"
        )

    training_time = time.time() - start_time

    return model, training_time


# ==========================================
# 6. Evaluation Function
# ==========================================

def evaluate_model(model, test_loader, model_name):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    results = {
        "Model": model_name,
        "Accuracy": accuracy_score(all_labels, all_predictions),
        "Precision": precision_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        ),
        "Recall": recall_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        ),
        "F1-score": f1_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        )
    }

    print(f"\n{model_name} Results:")

    for key, value in results.items():
        if key != "Model":
            print(f"{key}: {value:.4f}")

    return results


# ==========================================
# 7. Train Custom CNN
# ==========================================

print("\nTraining Custom CNN...")

cnn_model = CustomCNN()

cnn_model, cnn_time = train_model(
    cnn_model,
    train_loader_cnn,
    "Custom CNN"
)

torch.save(cnn_model.state_dict(), "cnn_model.pth")

cnn_results = evaluate_model(
    cnn_model,
    test_loader_cnn,
    "Custom CNN"
)

cnn_results["Training Time"] = cnn_time


# ==========================================
# 8. Train EfficientNet-B0
# ==========================================

print("\nLoading Pre-trained EfficientNet-B0...")

efficient_model = build_efficientnet()

print("\nTraining EfficientNet-B0...")

efficient_model, efficient_time = train_model(
    efficient_model,
    train_loader_eff,
    "EfficientNet-B0"
)

torch.save(
    efficient_model.state_dict(),
    "efficientnet_model.pth"
)

efficient_results = evaluate_model(
    efficient_model,
    test_loader_eff,
    "EfficientNet-B0"
)

efficient_results["Training Time"] = efficient_time


# ==========================================
# 9. Compare Models
# ==========================================

results = [cnn_results, efficient_results]

print("\n========== MODEL COMPARISON ==========")

for result in results:

    print("\n", result["Model"])

    for key, value in result.items():

        if key != "Model":
            print(f"{key}: {value:.4f}")


# Save comparison CSV
with open("comparison.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# 10. Visualize Comparison
# ==========================================

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

cnn_values = [
    cnn_results[m] for m in metrics
]

efficient_values = [
    efficient_results[m] for m in metrics
]

x = range(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    [i - width/2 for i in x],
    cnn_values,
    width,
    label="Custom CNN"
)

plt.bar(
    [i + width/2 for i in x],
    efficient_values,
    width,
    label="EfficientNet-B0"
)

plt.xticks(list(x), metrics)
plt.ylabel("Score")
plt.title("Custom CNN vs EfficientNet-B0")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("comparison.png", dpi=300)

plt.show()

print("\nTask completed successfully!")
