# ANN MNIST Digit Classifier

## Description

This project implements a Convolutional Neural Network (CNN) using PyTorch for handwritten digit classification on the MNIST dataset. The trained model is exported to ONNX format and used for inference with ONNX Runtime.

## Requirements

- Python 3.13
- PyTorch
- Torchvision
- ONNX
- ONNX Runtime
- Pillow
- NumPy
- Matplotlib

## Train

```bash
python train.py
```

## Run Inference

```bash
python inference.py
```

The program loads the ONNX model and predicts the digit contained in `images/test_image.png`.