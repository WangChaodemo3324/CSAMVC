# CSAMVC

This repository provides a minimal PyTorch demo of **CSAMVC: Deep Multi-View Clustering Based on Contrastive Semantic Alignment and Structure-Adaptive Optimization**.

The current code release demonstrates the core model components and optimization procedure using synthetic multi-view data. Dataset documentation and experimental configuration tables are provided below; complete benchmark reproduction scripts are not included in this demo.

## Dataset download

The dataset package `data` is available via [Baidu Netdisk](https://pan.baidu.com/s/1OlSUJazQzzcQJdba0uklew?pwd=p7wa).

Extraction code: `p7wa`.

- [Dataset documentation](Dataset_Documentation.md)
- [Experimental configurations](experimental_configurations.md)

## Environment

The experimental environment reported in the paper is Python 3.10, PyTorch 2.1.0, and CUDA 12.1. The public demo has also been tested with the following environment:

- Python 3.10.15
- PyTorch 2.5.1 with CUDA 12.1
- NumPy 1.26.4
- SciPy 1.15.2
- scikit-learn 1.5.2

Create a Conda environment and install the dependencies with:

```bash
conda create -n csamvc python=3.10 -y
conda activate csamvc
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4 scipy==1.15.2 scikit-learn==1.5.2
```

CUDA is optional for the synthetic demo, which can also run on CPU.

## Run the Demo

```bash
python main.py
```

## Status

This repository is a demonstration version and is not yet the complete reproduction package for all benchmark results reported in the paper.
