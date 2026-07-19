"""Train LeNet on Fashion-MNIST and save the best model and learning curves."""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import FashionMNIST

from model import LeNet


PROJECT_ROOT = Path(__file__).resolve().parent


def select_device() -> torch.device:
    """Use CUDA or Apple Silicon acceleration when available."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_dataloaders(
    data_dir: Path,
    batch_size: int,
    seed: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    """Download Fashion-MNIST and create a reproducible 80/20 split."""
    dataset = FashionMNIST(
        root=data_dir,
        train=True,
        transform=transforms.Compose(
            [transforms.Resize(28), transforms.ToTensor()]
        ),
        download=True,
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, {"train": train_size, "val": val_size}


def train_model(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: lr_scheduler.LRScheduler,
    train_loader: DataLoader,
    val_loader: DataLoader,
    dataset_sizes: dict[str, int],
    device: torch.device,
    num_epochs: int,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train a model and restore the weights with the best validation accuracy."""
    since = time.time()
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    with TemporaryDirectory() as temp_dir:
        best_weights_path = Path(temp_dir) / "best_model_weights.pt"
        torch.save(model.state_dict(), best_weights_path)
        best_acc = 0.0

        for epoch in range(num_epochs):
            print(f"Epoch: {epoch + 1}/{num_epochs}")
            print("-" * 15)

            model.train()
            train_running_loss = 0.0
            train_running_corrects = 0

            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                predictions = outputs.argmax(dim=1)
                train_running_loss += loss.item() * images.size(0)
                train_running_corrects += (predictions == labels).sum().item()

            scheduler.step()
            train_loss = train_running_loss / dataset_sizes["train"]
            train_acc = train_running_corrects / dataset_sizes["train"]
            print(f"train Loss: {train_loss:.4f} Acc: {train_acc:.4f}")

            model.eval()
            val_running_loss = 0.0
            val_running_corrects = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    predictions = outputs.argmax(dim=1)

                    val_running_loss += loss.item() * images.size(0)
                    val_running_corrects += (predictions == labels).sum().item()

            val_loss = val_running_loss / dataset_sizes["val"]
            val_acc = val_running_corrects / dataset_sizes["val"]
            print(f"val   Loss: {val_loss:.4f} Acc: {val_acc:.4f}\n")

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), best_weights_path)

        elapsed = time.time() - since
        print(f"Training complete in {elapsed // 60:.0f}m {elapsed % 60:.0f}s")
        print(f"Best val Acc: {best_acc:.4f}")

        best_state = torch.load(best_weights_path, map_location=device, weights_only=True)
        model.load_state_dict(best_state)

    return model, history


def plot_history(history: dict[str, list[float]], output_dir: Path) -> None:
    """Save loss and accuracy plots without requiring an interactive display."""
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="Training Accuracy")
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "assets")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = select_device()
    print(f"Using device: {device}")

    train_loader, val_loader, dataset_sizes = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    model = LeNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=args.momentum,
    )
    scheduler = lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    model, history = train_model(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        dataset_sizes=dataset_sizes,
        device=device,
        num_epochs=args.epochs,
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint_dir / "lenet_fashion_mnist.pt"
    torch.save(model.state_dict(), checkpoint_path)
    plot_history(history, args.output_dir)
    print(f"Saved checkpoint to: {checkpoint_path}")
    print(f"Saved plots to: {args.output_dir}")


if __name__ == "__main__":
    main()
