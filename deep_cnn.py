import os
import copy
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader



# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42

DATA_PATH = "preprocessed.npz"
OUTPUT_DIR = "Deep_CNN_Results"

BATCH_SIZE = 64
EPOCHS = 30
PATIENCE = 7

# Experiment with different architecture depths and learning rates.
BLOCK_OPTIONS = [3, 4, 5]
LEARNING_RATES = [0.001, 0.0003]

# Model selection is based primarily on the lowest Validation Loss.
# Validation Accuracy is also recorded for comparison.
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
print("Device:", DEVICE)


# =====================================================
# 2. LOAD AND VALIDATE PREPROCESSED DATA
# =====================================================

print("\nLoading preprocessed data...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Could not find '{DATA_PATH}'. "
        "Put preprocessed.npz in the same folder as this Python file "
        "or update DATA_PATH."
    )

data = np.load(DATA_PATH, allow_pickle=True)

required_keys = ["X_train", "y_train", "X_val", "y_val", "classes"]
missing_keys = [key for key in required_keys if key not in data.files]
if missing_keys:
    raise KeyError(f"Missing keys in NPZ file: {missing_keys}")

X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"].astype(np.int64).reshape(-1)

X_val = data["X_val"].astype(np.float32)
y_val = data["y_val"].astype(np.int64).reshape(-1)

classes = [str(c) for c in data["classes"].tolist()]
NUM_CLASSES = len(classes)

if X_train.ndim != 4 or X_val.ndim != 4:
    raise ValueError("Training and validation images must be 4-dimensional.")

# Convert NHWC to NCHW if the data is stored in channels-last format.
if X_train.shape[-1] in (1, 3, 4):
    X_train = np.transpose(X_train, (0, 3, 1, 2))
    X_val = np.transpose(X_val, (0, 3, 1, 2))

if X_train.shape[1] not in (1, 3, 4):
    raise ValueError(f"Unexpected input channel count: {X_train.shape[1]}")

if X_train.shape[1:] != X_val.shape[1:]:
    raise ValueError("Training and validation image dimensions do not match.")

if len(X_train) != len(y_train):
    raise ValueError("Training images and labels do not match.")

if len(X_val) != len(y_val):
    raise ValueError("Validation images and labels do not match.")

if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
    raise ValueError("Dataset contains invalid numerical values.")

if NUM_CLASSES < 2:
    raise ValueError("At least two classes are required.")

if y_train.min() < 0 or y_val.min() < 0:
    raise ValueError("Labels must be non-negative class indices.")

if y_train.max() >= NUM_CLASSES or y_val.max() >= NUM_CLASSES:
    raise ValueError(
        "Labels must be integer indices from 0 to NUM_CLASSES - 1, "
        "matching the order of the classes array."
    )

print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)
print("Number of classes:", NUM_CLASSES)
print("Classes:", classes)


# =====================================================
# 3. DATASETS AND DATALOADERS
# =====================================================

X_train_tensor = torch.from_numpy(np.ascontiguousarray(X_train))
y_train_tensor = torch.from_numpy(y_train)

X_val_tensor = torch.from_numpy(np.ascontiguousarray(X_val))
y_val_tensor = torch.from_numpy(y_val)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)


def create_data_loaders(seed):
    # A fresh generator makes the training shuffle reproducible
    # for each experiment.
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader


# =====================================================
# 4. DEEP CNN ARCHITECTURE
# =====================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout):
        super(ConvBlock, self).__init__()

        self.block = nn.Sequential(
            # First convolution
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            # Second convolution
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            # Reduce spatial dimensions
            nn.MaxPool2d(kernel_size=2),

            # Regularization
            nn.Dropout2d(dropout)
        )

    def forward(self, x):
        return self.block(x)


class DeepCNN(nn.Module):
    def __init__(self, num_classes, in_channels=3, num_blocks=4):
        super(DeepCNN, self).__init__()

        if num_blocks not in (3, 4, 5):
            raise ValueError("num_blocks must be 3, 4, or 5.")

        # The channel count increases as the network gets deeper.
        channels = [in_channels, 32, 64, 128, 256, 512]
        dropouts = [0.10, 0.15, 0.20, 0.25, 0.30]

        blocks = []
        for i in range(num_blocks):
            blocks.append(
                ConvBlock(
                    channels[i],
                    channels[i + 1],
                    dropouts[i]
                )
            )

        self.features = nn.Sequential(*blocks)

        # Output becomes (batch_size, final_channels, 1, 1).
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[num_blocks], 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.40),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


# =====================================================
# 5. TRAINING FUNCTION
# =====================================================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        all_predictions.extend(predictions.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    accuracy = float(
    np.mean(np.asarray(all_labels) == np.asarray(all_predictions))
    )

    return avg_loss, accuracy


# =====================================================
# 6. VALIDATION FUNCTION
# =====================================================

def validate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    accuracy = float(
    np.mean(np.asarray(all_labels) == np.asarray(all_predictions))
    )

    return avg_loss, accuracy


# =====================================================
# 7. SAVE EXPERIMENT HISTORY AND PLOTS
# =====================================================

def save_experiment_history(history, experiment_name, experiment_dir):
    history_df = pd.DataFrame(history)
    history_csv_path = os.path.join(
        experiment_dir,
        f"{experiment_name}_epoch_history.csv"
    )
    history_df.to_csv(history_csv_path, index=False)

    # Save the complete history in JSON as well.
    history_json_path = os.path.join(
        experiment_dir,
        f"{experiment_name}_epoch_history.json"
    )
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    epochs_range = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history["train_loss"], label="Training Loss")
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(
        epochs_range,
        history["train_accuracy"],
        label="Training Accuracy"
    )
    plt.plot(
        epochs_range,
        history["val_accuracy"],
        label="Validation Accuracy"
    )
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plot_path = os.path.join(
        experiment_dir,
        f"{experiment_name}_training_history.png"
    )
    plt.savefig(plot_path, dpi=300)
    plt.close()

    return history_csv_path, history_json_path, plot_path


# =====================================================
# 8. ARCHITECTURE AND LEARNING-RATE EXPERIMENTS
# =====================================================

print("\nStarting Architecture and Learning-Rate Experiments...")

EXPERIMENTS_DIR = os.path.join(OUTPUT_DIR, "Experiments")
os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

experiment_results = []
all_epoch_histories = []

global_best = {
    "val_loss": float("inf"),
    "val_accuracy": -1.0,
    "num_blocks": None,
    "learning_rate": None,
    "epoch": None,
    "state_dict": None,
    "history": None,
    "experiment_name": None
}

total_experiments = len(BLOCK_OPTIONS) * len(LEARNING_RATES)
experiment_number = 0

for num_blocks in BLOCK_OPTIONS:
    for lr in LEARNING_RATES:
        experiment_number += 1

        experiment_name = f"blocks_{num_blocks}_lr_{str(lr).replace('.', '_')}"
        experiment_dir = os.path.join(EXPERIMENTS_DIR, experiment_name)
        os.makedirs(experiment_dir, exist_ok=True)

        print("\n" + "=" * 65)
        print(
            f"Experiment [{experiment_number}/{total_experiments}] | "
            f"Blocks: {num_blocks} | Learning Rate: {lr}"
        )
        print("=" * 65)

        set_seed(SEED)
        train_loader, val_loader = create_data_loaders(SEED)

        model = DeepCNN(
            num_classes=NUM_CLASSES,
            in_channels=X_train.shape[1],
            num_blocks=num_blocks
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr
        )

        history = {
            "epoch": [],
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": []
        }

        # Early stopping and best checkpoint are based on Validation Loss.
        trial_best_loss = float("inf")
        trial_best_accuracy = -1.0
        trial_best_epoch = 0
        trial_best_state = None
        patience_counter = 0

        for epoch in range(EPOCHS):
            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )

            val_loss, val_acc = validate(
                model,
                val_loader,
                criterion
            )

            history["epoch"].append(epoch + 1)
            history["train_loss"].append(float(train_loss))
            history["train_accuracy"].append(float(train_acc))
            history["val_loss"].append(float(val_loss))
            history["val_accuracy"].append(float(val_acc))

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

            # Keep the weights from the epoch with the lowest validation loss.
            if val_loss < trial_best_loss:
                trial_best_loss = float(val_loss)
                trial_best_accuracy = float(val_acc)
                trial_best_epoch = epoch + 1
                trial_best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                print(
                    f"Early stopping activated after "
                    f"{epoch + 1} epochs."
                )
                break

        if trial_best_state is None:
            raise RuntimeError(
                f"No best checkpoint was created for {experiment_name}."
            )

        # Save every experiment's best checkpoint separately.
        trial_checkpoint_path = os.path.join(
            experiment_dir,
            "best_model.pth"
        )
        torch.save(
            {
                "model_state_dict": trial_best_state,
                "num_classes": NUM_CLASSES,
                "classes": classes,
                "in_channels": X_train.shape[1],
                "num_blocks": num_blocks,
                "learning_rate": lr,
                "best_epoch": trial_best_epoch,
                "best_validation_loss": trial_best_loss,
                "best_validation_accuracy": trial_best_accuracy
            },
            trial_checkpoint_path
        )

        history_paths = save_experiment_history(
            history,
            experiment_name,
            experiment_dir
        )

        result_row = {
            "Experiment": experiment_name,
            "Number of Blocks": num_blocks,
            "Number of Conv Layers": num_blocks * 2,
            "Learning Rate": lr,
            "Best Epoch": trial_best_epoch,
            "Best Validation Loss": trial_best_loss,
            "Validation Accuracy at Best Loss": trial_best_accuracy,
            "Epochs Completed": len(history["epoch"]),
            "Checkpoint": trial_checkpoint_path,
            "Epoch History CSV": history_paths[0],
            "Epoch History JSON": history_paths[1],
            "Training Plot": history_paths[2]
        }
        experiment_results.append(result_row)

        # Keep all epoch records in one combined file too.
        for i in range(len(history["epoch"])):
            all_epoch_histories.append({
                "Experiment": experiment_name,
                "Number of Blocks": num_blocks,
                "Learning Rate": lr,
                "Epoch": history["epoch"][i],
                "Train Loss": history["train_loss"][i],
                "Train Accuracy": history["train_accuracy"][i],
                "Validation Loss": history["val_loss"][i],
                "Validation Accuracy": history["val_accuracy"][i]
            })

        print(
            f"\nBest for this experiment: "
            f"Val Loss = {trial_best_loss:.4f} | "
            f"Val Accuracy = {trial_best_accuracy:.4f} | "
            f"Epoch = {trial_best_epoch}"
        )

        # Global model selection: lowest best validation loss.
        if trial_best_loss < global_best["val_loss"]:
            global_best["val_loss"] = trial_best_loss
            global_best["val_accuracy"] = trial_best_accuracy
            global_best["num_blocks"] = num_blocks
            global_best["learning_rate"] = lr
            global_best["epoch"] = trial_best_epoch
            global_best["state_dict"] = copy.deepcopy(trial_best_state)
            global_best["history"] = copy.deepcopy(history)
            global_best["experiment_name"] = experiment_name


# =====================================================
# 9. SAVE ALL EXPERIMENT COMPARISONS
# =====================================================

results_df = pd.DataFrame(experiment_results)
results_csv_path = os.path.join(
    OUTPUT_DIR,
    "architecture_learning_rate_comparison.csv"
)
results_df.to_csv(results_csv_path, index=False)

all_epochs_df = pd.DataFrame(all_epoch_histories)
all_epochs_csv_path = os.path.join(
    OUTPUT_DIR,
    "all_experiments_epoch_history.csv"
)
all_epochs_df.to_csv(all_epochs_csv_path, index=False)

# Sort a separate comparison file from lowest validation loss to highest.
ranked_results_df = results_df.sort_values(
    by=["Best Validation Loss", "Validation Accuracy at Best Loss"],
    ascending=[True, False]
).reset_index(drop=True)

ranked_results_path = os.path.join(
    OUTPUT_DIR,
    "ranked_experiment_comparison.csv"
)
ranked_results_df.to_csv(ranked_results_path, index=False)


# =====================================================
# 10. SAVE THE OVERALL BEST MODEL
# =====================================================

if global_best["state_dict"] is None:
    raise RuntimeError("No successful experiment was completed.")

print("\n" + "=" * 65)
print("OVERALL BEST MODEL")
print("=" * 65)
print("Best Number of Blocks:", global_best["num_blocks"])
print("Best Learning Rate:", global_best["learning_rate"])
print("Best Epoch:", global_best["epoch"])
print("Best Validation Loss:", f'{global_best["val_loss"]:.4f}')
print("Validation Accuracy at Best Loss:",
      f'{global_best["val_accuracy"]:.4f}')

best_model = DeepCNN(
    num_classes=NUM_CLASSES,
    in_channels=X_train.shape[1],
    num_blocks=global_best["num_blocks"]
).to(DEVICE)

best_model.load_state_dict(global_best["state_dict"])

best_model_path = os.path.join(OUTPUT_DIR, "best_model.pth")
torch.save(
    {
        "model_state_dict": global_best["state_dict"],
        "num_classes": NUM_CLASSES,
        "classes": classes,
        "in_channels": X_train.shape[1],
        "num_blocks": global_best["num_blocks"],
        "learning_rate": global_best["learning_rate"],
        "best_epoch": global_best["epoch"],
        "best_validation_loss": global_best["val_loss"],
        "best_validation_accuracy": global_best["val_accuracy"]
    },
    best_model_path
)

# Save the best model's history separately.
best_history_dir = os.path.join(OUTPUT_DIR, "Best_Model_History")
os.makedirs(best_history_dir, exist_ok=True)
save_experiment_history(
    global_best["history"],
    "overall_best_model",
    best_history_dir
)


# =====================================================
# 11. FINAL EVALUATION ON VALIDATION SET
# =====================================================

print("\nEvaluating the selected model on the Validation Set...")

_, final_val_loader = create_data_loaders(SEED)
best_model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in final_val_loader:
        images = images.to(DEVICE)

        outputs = best_model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())


all_labels_array = np.asarray(all_labels, dtype=np.int64)
all_predictions_array = np.asarray(all_predictions, dtype=np.int64)

# Final Accuracy
final_accuracy = float(
    np.mean(all_labels_array == all_predictions_array)
)

# Confusion Matrix
cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
np.add.at(cm, (all_labels_array, all_predictions_array), 1)

# Classification Report
report_lines = [
    f"{'Class':<24} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'Support':>10}"
]

precisions = []
recalls = []
class_f1_scores = []

for i, class_name in enumerate(classes):
    tp = int(cm[i, i])
    fp = int(cm[:, i].sum() - tp)
    fn = int(cm[i, :].sum() - tp)
    support = int(cm[i, :].sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / support if support else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    precisions.append(precision)
    recalls.append(recall)
    class_f1_scores.append(f1)

    report_lines.append(
        f"{str(class_name):<24} "
        f"{precision:>10.4f} "
        f"{recall:>10.4f} "
        f"{f1:>10.4f} "
        f"{support:>10d}"
    )

report_lines.append("")

report_lines.append(
    f"{'Macro Avg':<24} "
    f"{np.mean(precisions):>10.4f} "
    f"{np.mean(recalls):>10.4f} "
    f"{np.mean(class_f1_scores):>10.4f} "
    f"{len(all_labels_array):>10d}"
)

report = "\n".join(report_lines)


print("\nFinal Validation Accuracy:", f"{final_accuracy:.4f}")
print("\nClassification Report:")
print(report)

with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# Save validation predictions for inspection.
predictions_df = pd.DataFrame({
    "True Label Index": all_labels,
    "True Class": [classes[i] for i in all_labels],
    "Predicted Label Index": all_predictions,
    "Predicted Class": [classes[i] for i in all_predictions],
    "Correct": [
        true_label == predicted_label
        for true_label, predicted_label in zip(all_labels, all_predictions)
    ]
})
predictions_df.to_csv(
    os.path.join(OUTPUT_DIR, "validation_predictions.csv"),
    index=False
)


# =====================================================
# 12. CONFUSION MATRIX
# =====================================================

plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Deep CNN - Best Model Confusion Matrix (Validation)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

confusion_matrix_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)
plt.savefig(confusion_matrix_path, dpi=300)
plt.close()


# =====================================================
# 13. SAVE FINAL TEXT SUMMARY
# =====================================================

summary_path = os.path.join(OUTPUT_DIR, "results.txt")

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("DEEP CNN ARCHITECTURE AND LEARNING-RATE EXPERIMENTS\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Number of Classes: {NUM_CLASSES}\n")
    f.write(f"Classes: {classes}\n")
    f.write(f"Block Options: {BLOCK_OPTIONS}\n")
    f.write(f"Learning Rates: {LEARNING_RATES}\n")
    f.write(f"Batch Size: {BATCH_SIZE}\n")
    f.write(f"Maximum Epochs: {EPOCHS}\n")
    f.write(f"Early Stopping Patience: {PATIENCE}\n")
    f.write("Model Selection Criterion: Lowest Validation Loss\n\n")

    f.write("OVERALL BEST CONFIGURATION\n")
    f.write("-" * 40 + "\n")
    f.write(f"Best Number of Blocks: {global_best['num_blocks']}\n")
    f.write(f"Number of Conv Layers: {global_best['num_blocks'] * 2}\n")
    f.write(f"Best Learning Rate: {global_best['learning_rate']}\n")
    f.write(f"Best Epoch: {global_best['epoch']}\n")
    f.write(f"Best Validation Loss: {global_best['val_loss']:.6f}\n")
    f.write(
        "Validation Accuracy at Best Loss: "
        f"{global_best['val_accuracy']:.6f}\n"
    )
    f.write(f"Final Validation Accuracy: {final_accuracy:.6f}\n\n")

    f.write("ALL EXPERIMENTS (RANKED)\n")
    f.write("-" * 40 + "\n")
    f.write(ranked_results_df.to_string(index=False))
    f.write("\n\nFINAL VALIDATION CLASSIFICATION REPORT\n")
    f.write("-" * 40 + "\n")
    f.write(report)

# Save a compact machine-readable summary.
summary_json = {
    "best_num_blocks": global_best["num_blocks"],
    "best_num_conv_layers": global_best["num_blocks"] * 2,
    "best_learning_rate": global_best["learning_rate"],
    "best_epoch": global_best["epoch"],
    "best_validation_loss": global_best["val_loss"],
    "validation_accuracy_at_best_loss": global_best["val_accuracy"],
    "final_validation_accuracy": float(final_accuracy),
    "selection_criterion": "lowest_validation_loss",
    "block_options": BLOCK_OPTIONS,
    "learning_rates": LEARNING_RATES
}
with open(
    os.path.join(OUTPUT_DIR, "best_experiment_summary.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary_json, f, indent=4)


# =====================================================
# 14. FINAL STATUS
# =====================================================

print("\n" + "=" * 65)
print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY")
print("=" * 65)
print("All results saved in:", OUTPUT_DIR)
print("\nImportant output files:")
print("- architecture_learning_rate_comparison.csv")
print("- ranked_experiment_comparison.csv")
print("- all_experiments_epoch_history.csv")
print("- best_model.pth")
print("- classification_report.txt")
print("- confusion_matrix.png")
print("- validation_predictions.csv")
print("- results.txt")
print("\nEach experiment also has its own folder containing:")
print("- best_model.pth")
print("- epoch history CSV and JSON")
print("- training/validation plots")
