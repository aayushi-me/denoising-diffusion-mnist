# Denoising Diffusion Model for MNIST Digit Generation

A complete DDPM implementation from scratch using U-Net, supporting conditional and unconditional MNIST digit generation from pure Gaussian noise.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)

## Overview

Built a full Denoising Diffusion Probabilistic Model from scratch without using any pre-built diffusion libraries. The model learns to reverse a 1000-step noising process to reconstruct MNIST digits, supporting both conditional label-guided generation and unconditional random generation.

## Features

- Full DDPM implementation from scratch with no pre-built diffusion libraries
- U-Net denoiser with skip connections for fine detail reconstruction
- 1000-step linear noise scheduler with beta ranging from 0.0001 to 0.02
- Conditional generation producing specific digits by label (0 through 9)
- Unconditional generation producing random digits from learned noise distribution
- Trained on 60,000 MNIST images over 50 epochs using AdamW optimizer with MSE loss

## Architecture

- Noise scheduler controls noise injection across 1000 timesteps using a linear beta schedule
- U-Net encoder-decoder with skip connections preserves spatial details during denoising
- Training predicts noise added at a random timestep using MSE loss
- Inference iteratively denoises from pure Gaussian noise to generate images

## Getting Started

### Prerequisites

- Python 3.9+
- GPU recommended

### Installation

```bash
pip install torch torchvision matplotlib numpy
```

### Run

```bash
jupyter notebook denoising-diffusion-mnist.ipynb
```

## License

MIT License
