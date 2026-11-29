# CSAMVC dataset specific experimental configurations

This document summarizes the network architectures and training parameters for the 11 evaluated datasets. Dataset details are provided in the accompanying dataset documentation.

## Consolidated parameter table

Pretraining and joint-training epochs are specified separately for each dataset. `T_refresh` denotes the cluster-center refresh interval, set to 20 epochs.

| Dataset | Training | Latent dims per view | Shared D | Batch | Pretraining epochs | Joint-training epochs | T_refresh | Entry seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fashion | 2-stage | (256, 256, 256) | 256 | 192 | 150 | 270 | 20 | 42, 43, 44, 45, 46 |
| Digit | 2-stage | (128, 128, 128) | 128 | 320 | 120 | 240 | 20 | 42, 43, 44, 45, 46 |
| MNIST-USPS | 2-stage | (256, 256) | 256 | 192 | 120 | 240 | 20 | 42, 43, 44, 45, 46 |
| Caltech-2V | 2-stage | (128, 128) | 128 | 256 | 130 | 230 | 20 | 42, 43, 44, 45, 46 |
| Caltech-3V | 2-stage | (128, 128, 128) | 128 | 256 | 130 | 230 | 20 | 42, 43, 44, 45, 46 |
| Caltech-4V | 2-stage | (256, 256, 256, 256) | 256 | 256 | 140 | 260 | 20 | 42, 43, 44, 45, 46 |
| Caltech-5V | 2-stage | (256, 256, 256, 256, 256) | 256 | 256 | 150 | 270 | 20 | 42, 43, 44, 45, 46 |
| CIFAR-10 | 2-stage | (256, 256, 256) | 256 | 768 | 150 | 260 | 20 | 42, 43, 44, 45, 46 |
| HDigit | 2-stage | (128, 128) | 128 | 256 | 100 | 220 | 20 | 42, 43, 44, 45, 46 |
| NUS-WIDE | 2-stage | (128, 128) | 128 | 256 | 140 | 220 | 20 | 42, 43, 44, 45, 46 |
| Reuters | 2-stage | (128, 128, 128, 128, 128) | 128 | 256 | 120 | 240 | 20 | 42, 43, 44, 45, 46 |

## Base loss weights

| Dataset | λ₁ | λ₂ | λ₃ | λ₄ | λ₅ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fashion | 0.85 | 0.3 | 0.003 | 0.5 | 0.38 |
| Digit | 0.3 | 0.0 | 0.005 | 0.3 | 0.0 |
| MNIST-USPS | 1.0 | 0.25 | 0.0025 | 0.45 | 0.4 |
| Caltech-2V | 0.55 | 0.45 | 0.003 | 0.85 | 0.32 |
| Caltech-3V | 0.75 | 0.5 | 0.003 | 0.6 | 0.32 |
| Caltech-4V | 0.75 | 0.55 | 0.003 | 0.78 | 0.34 |
| Caltech-5V | 0.75 | 0.4 | 0.003 | 0.7 | 0.35 |
| CIFAR-10 | 0.7 | 0.32 | 0.003 | 0.9 | 0.4 |
| HDigit | 0.85 | 0.5 | 0.003 | 0.55 | 0.32 |
| NUS-WIDE | 0.3 | 0.15 | 0.003 | 1.2 | 0.05 |
| Reuters | 0.5 | 0.3 | 0.003 | 0.6 | 0.3 |

## Per view network dimensions

| Dataset | Encoder dimensions | Encoder depth | Projector dimensions | AE dropout | Projector dropout |
| --- | --- | --- | --- | --- | --- |
| Fashion | V1: 784 → 1024 → 512 → 256 → 256; V2: 784 → 896 → 448 → 224 → 256; V3: 784 → 768 → 384 → 192 → 256 | 4 | V1: 256 → 384 → 256; V2: 256 → 352 → 256; V3: 256 → 320 → 256 | V1: 0.22; V2: 0.2; V3: 0.18 | V1: 0.25; V2: 0.22; V3: 0.2 |
| Digit | 1024 → 512 → 256 → 128 → 128 | 4 | 128 → 256 → 128 | 0.22 | 0.25 |
| MNIST-USPS | V1: 784 → 1024 → 512 → 256 → 256; V2: 784 → 768 → 384 → 192 → 256 | 4 | V1: 256 → 384 → 256; V2: 256 → 320 → 256 | V1: 0.25; V2: 0.2 | V1: 0.25; V2: 0.2 |
| Caltech-2V | V1: 40 → 128 → 64 → 128; V2: 254 → 256 → 128 → 128 | 3 | V1: 128 → 128 → 128; V2: 128 → 192 → 128 | V1: 0.18; V2: 0.2 | 0.25 |
| Caltech-3V | V1: 40 → 256 → 128 → 64 → 128; V2: 254 → 256 → 128 → 64 → 128; V3: 1984 → 1024 → 512 → 256 → 128 | 4 | V1: 128 → 160 → 128; V2: 128 → 160 → 128; V3: 128 → 512 → 128 | V1: 0.2; V2: 0.2; V3: 0.22 | 0.25 |
| Caltech-4V | V1: 40 → 384 → 192 → 96 → 256; V2: 254 → 384 → 192 → 96 → 256; V3: 1984 → 1536 → 768 → 384 → 256; V4: 512 → 512 → 256 → 128 → 256 | 4 | V1: 256 → 192 → 256; V2: 256 → 192 → 256; V3: 256 → 768 → 256; V4: 256 → 256 → 256 | V1: 0.2; V2: 0.2; V3: 0.22; V4: 0.22 | 0.25 |
| Caltech-5V | V1: 40 → 2048 → 1024 → 512 → 256; V2: 254 → 1536 → 768 → 384 → 256; V3: 1984 → 1024 → 512 → 256 → 256; V4: 512 → 1024 → 512 → 256 → 256; V5: 928 → 768 → 384 → 192 → 256 | 4 | V1: 256 → 384 → 256; V2: 256 → 384 → 256; V3: 256 → 512 → 256; V4: 256 → 384 → 256; V5: 256 → 384 → 256 | V1: 0.18; V2: 0.18; V3: 0.2; V4: 0.18; V5: 0.18 | V1: 0.22; V2: 0.22; V3: 0.25; V4: 0.22; V5: 0.22 |
| CIFAR-10 | V1: 512 → 1536 → 768 → 384 → 256; V2: 2048 → 2048 → 1024 → 512 → 256; V3: 1024 → 1536 → 768 → 384 → 256 | 4 | V1: 256 → 512 → 256; V2: 256 → 640 → 256; V3: 256 → 512 → 256 | V1: 0.25; V2: 0.27; V3: 0.24 | V1: 0.3; V2: 0.32; V3: 0.28 |
| HDigit | V1: 784 → 512 → 256 → 128 → 128; V2: 256 → 256 → 128 → 64 → 128 | 4 | V1: 128 → 192 → 128; V2: 128 → 160 → 128 | V1: 0.25; V2: 0.2 | V1: 0.3; V2: 0.25 |
| NUS-WIDE | V1: 4096 → 2048 → 1024 → 512 → 128; V2: 300 → 256 → 128 → 64 → 128 | 4 | V1: 128 → 1024 → 128; V2: 128 → 256 → 128 | V1: 0.12; V2: 0.1 | 0.1 |
| Reuters | V1: 21531 → 1024 → 512 → 256 → 128; V2: 24892 → 1024 → 512 → 256 → 128; V3: 34251 → 1024 → 512 → 256 → 128; V4: 15506 → 768 → 384 → 192 → 128; V5: 11547 → 768 → 384 → 192 → 128 | 4 | V1: 128 → 512 → 128; V2: 128 → 512 → 128; V3: 128 → 512 → 128; V4: 128 → 384 → 128; V5: 128 → 384 → 128 | 0.15 | 0.15 |

## Ablation configurations

Ablations cover Caltech-5V, Fashion and MNIST-USPS. Network dimensions and base training settings are inherited from the corresponding dataset configuration; variant-specific changes are listed below.

| Variant | Configuration changes |
| --- | --- |
| AE | Reconstruction only; cluster concatenated normalized encoder latents using K-means. |
| AE+Inst | Reconstruction and instance contrastive loss; cluster concatenated normalized semantic representations using K-means. |
| AE+Semantic | Reconstruction, instance contrastive, view consistency and variance regularization; same K-means evaluation as AE+Inst |
| Full w/o S-Assign. | Remove the semantic assignment branch and assignment-level alignment loss; retain structure-adaptive clustering and infer with Q only. |
| Full w/o L_align (Q only) | Retain both semantic and structural branches; remove the assignment-level alignment loss and infer with Q only. |
| Full w/o L_align (Q/S Fusion) | Same training configuration as Full w/o L_align (Q only), but infer using F = 0.5Q + 0.5S. |
| Full CSAMVC (Q only) | Same training configuration as Full CSAMVC, including the assignment-level alignment loss, but infer with Q only. |
| Full CSAMVC (Uniform Fusion) | Replace sample-wise adaptive view fusion with uniform averaging across views while retaining the other model components and Q/S assignment fusion. |
| Full CSAMVC | Complete model with adaptive view fusion, semantic consistency learning, structure-adaptive clustering, and assignment-level alignment; infer using F = 0.5Q + 0.5S. |
