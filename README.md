# LeNet-Style CNN for Fashion-MNIST

A PyTorch implementation of a LeNet-style convolutional neural network for 10-class Fashion-MNIST image classification. The repository includes a ready-to-run training script, model definition, dependency list, and training curves from a 50-epoch run.

## Important: Differences from the Original LeNet-5

This project is inspired by LeNet-5, but it is **not an exact reproduction** of the original architecture. The main changes are:

- **ReLU activations:** The convolutional feature extractor uses `ReLU`, whereas the original LeNet-5 used `tanh` activations.
- **Max pooling:** The model uses `MaxPool2d`, whereas the original LeNet-5 used average-pooling/subsampling layers.
- **Fashion-MNIST input:** The network is trained on 28 x 28 grayscale Fashion-MNIST images rather than the original handwritten-digit task.

## Model Architecture

```text
Input (1 x 28 x 28)
  -> Conv2d(1, 6, kernel_size=5, padding=2) -> ReLU -> MaxPool2d
  -> Conv2d(6, 16, kernel_size=5)            -> ReLU -> MaxPool2d
  -> Flatten (400)
  -> Linear(400, 120) -> Linear(120, 84) -> Linear(84, 10)
```

Print a layer-by-layer model summary:

```bash
python model.py
```

## Features

- Automatically downloads Fashion-MNIST on the first run.
- Uses a reproducible 80/20 training/validation split.
- Automatically selects CUDA, Apple Silicon MPS, or CPU.
- Trains with SGD, momentum, and a StepLR scheduler.
- Saves the best validation checkpoint and training curves.

## Quick Start

Python 3.9 or later is recommended.

```bash
git clone <your-repository-url>
cd LeNet-FashionMNIST

python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start training:

```bash
python train.py
```

By default, the script trains for 50 epochs. It downloads the dataset to `data/`, saves the best model to `checkpoints/`, and writes plots to `assets/`. Dataset files and generated weights are excluded through `.gitignore` and will not be committed accidentally.

Example with custom settings:

```bash
python train.py --epochs 20 --batch-size 128 --learning-rate 0.01
```

View all available options:

```bash
python train.py --help
```

## Results

The included 50-epoch run reaches approximately 90% validation accuracy. Results may vary slightly across hardware, PyTorch versions, and random seeds.

### Accuracy

![Training and validation accuracy](assets/accuracy_curve.png)

### Loss

![Training and validation loss](assets/loss_curve.png)

## Repository Structure

```text
LeNet-FashionMNIST/
├── assets/
│   ├── accuracy_curve.png
│   └── loss_curve.png
├── .gitignore
├── LICENSE
├── README.md
├── model.py
├── requirements.txt
└── train.py
```

## Environment

The project was originally tested with Python 3.11, PyTorch 2.x, torchvision 0.x, matplotlib 3.x, and torchsummary 1.5.1. `requirements.txt` specifies compatible version ranges to support installation on different platforms.

## License

This project is distributed under the [MIT License](LICENSE).
