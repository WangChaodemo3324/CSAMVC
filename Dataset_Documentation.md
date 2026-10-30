# Datasets for CSAMVC

This package contains the precomputed multi-view dataset files used in the CSAMVC experiments. The files are inputs to the dataset-specific preprocessing implemented in the code repository.

## Dataset download

Download the dataset package `data` from [Baidu Netdisk](https://pan.baidu.com/s/1OlSUJazQzzcQJdba0uklew?pwd=p7wa).

Extraction code: `p7wa`.

## Dataset files

| Dataset | File | Samples | Views | Classes | Feature dimensions per view |
|---|---|---:|---:|---:|---|
| Fashion | `Fashion.mat` | 10,000 | 3 | 10 | 784, 784, 784 |
| Digit | `digit.mat` | 5,000 | 3 | 10 | 1024, 1024, 1024 |
| MNIST-USPS | `MNIST_USPS.mat` | 5,000 | 2 | 10 | 784, 784 |
| Caltech-2V | `Caltech-2V.mat` | 1,400 | 2 | 7 | 40, 254 |
| Caltech-3V | `Caltech-3V.mat` | 1,400 | 3 | 7 | 40, 254, 1984 |
| Caltech-4V | `Caltech-4V.mat` | 1,400 | 4 | 7 | 40, 254, 1984, 512 |
| Caltech-5V | `Caltech-5V.mat` | 1,400 | 5 | 7 | 40, 254, 1984, 512, 928 |
| CIFAR-10 | `Cifar10.mat` | 50,000 | 3 | 10 | 512, 2048, 1024 |
| HDigit | `Hdigit.mat` | 10,000 | 2 | 10 | 784, 256 |
| NUS-WIDE | `NUS-WIDE.mat` | 9,000 | 2 | 10 | 4096, 300 |
| Reuters | `Reuters.mat` | 18,758 | 5 | 6 | 21531, 24892, 34251, 15506, 11547 |

Image-shaped views are flattened by the data loader; the table reports their flattened feature dimensions. Matrix orientation and MATLAB variable names are handled by the dataset-specific loaders.

## Category selection and sample retention

All categories and samples in each supplied precomputed file are retained. The current data loaders perform no additional category selection, sample subsampling, or sample removal based on missing or invalid feature values. These statements describe the processing applied after obtaining the supplied files; they do not describe any selection performed when the upstream datasets were constructed.

The loaders subtract the minimum label value to reindex labels. Reindexing does not remove or merge categories.

| Dataset | Class count | Samples per class | Category selection | Sample filtering | Removed samples | Retained samples |
|---|---:|---|---|---|---:|---:|
| Fashion | 10 | 1,000 per class | All categories in file | None | 0 | 10,000 |
| Digit | 10 | 500 per class | All categories in file | None | 0 | 5,000 |
| MNIST-USPS | 10 | 500 per class | All categories in file | None | 0 | 5,000 |
| Caltech-2V | 7 | 200 per class | All categories in file | None | 0 | 1,400 |
| Caltech-3V | 7 | 200 per class | All categories in file | None | 0 | 1,400 |
| Caltech-4V | 7 | 200 per class | All categories in file | None | 0 | 1,400 |
| Caltech-5V | 7 | 200 per class | All categories in file | None | 0 | 1,400 |
| CIFAR-10 | 10 | 5,000 per class | All categories in file | None | 0 | 50,000 |
| HDigit | 10 | 1,000 per class | All categories in file | None | 0 | 10,000 |
| NUS-WIDE | 10 | 900 per class | All categories in file | None | 0 | 9,000 |
| Reuters | 6 | 5,102, 4,331, 1,234, 2,055, 4,829, 1,207 | All categories in file | None | 0 | 18,758 |

The Reuters file supplies the category list `C15, CCAT, E21, ECAT, GCAT, M11` and language list `EN, FR, GR, IT, SP`. For Reuters, the per-class counts are listed in the stored category order.

## Preprocessing

Preprocessing is performed independently for each view before training. Feature-wise Z-score statistics are computed across all samples in that view, not within training mini-batches. Row-wise L2 normalization acts on each sample's feature vector.

For feature dimension $d$ of view $v$, Z-score standardization is

$$
\tilde{x}_{id}^{(v)} = \frac{x_{id}^{(v)}-\mu_d^{(v)}}{\sigma_d^{(v)}+\epsilon},
\qquad \epsilon=10^{-8},
$$

where $\mu_d^{(v)}$ and $\sigma_d^{(v)}$ are the population mean and standard deviation across the samples. The project's row-wise L2 helper is

$$
\mathcal{N}_2(\mathbf{x})=\frac{\mathbf{x}}{\|\mathbf{x}\|_2+\epsilon}.
$$

| Dataset | Preprocessing sequence |
|---|---|
| Fashion | Flatten image-shaped views; feature-wise Z-score |
| Digit | Flatten image-shaped views; feature-wise Z-score; row-wise L2 |
| MNIST-USPS | Flatten image-shaped views; feature-wise Z-score |
| Caltech-2V | Align matrix orientation with the sample axis; feature-wise Z-score; row-wise L2 |
| Caltech-3V | Align matrix orientation with the sample axis; feature-wise Z-score; row-wise L2 |
| Caltech-4V | Align matrix orientation with the sample axis; feature-wise Z-score; row-wise L2 |
| Caltech-5V | Feature-wise Z-score; row-wise L2 |
| CIFAR-10 | Feature-wise Z-score; row-wise L2 |
| HDigit | Align matrix orientation with the sample axis; feature-wise Z-score; row-wise L2 |
| NUS-WIDE | Feature-wise Z-score; row-wise L2 |
| Reuters | Row-wise L2 on sparse features; per-view Truncated SVD to 26 dimensions (`random_state=42`); feature-wise standardization using `StandardScaler`; row-wise L2 |

Reuters uses scikit-learn's `normalize(norm="l2", axis=1)` and `StandardScaler` rather than the project's epsilon-added helpers. The scikit-learn operations handle zero norms and zero feature scales internally. Reuters preprocessing may be loaded from a cached `.npz` file generated by the same configured pipeline.

The table describes the current dataset builders and loaders in `configs/` and `dmvc/data.py`.

## Usage

Place the files in `dmvc/datasets/` in the project root. Keep the filenames unchanged, including capitalization. The loader applies the preprocessing specified by each dataset configuration.

Code: [CSAMVC repository](https://github.com/WangChaodemo3324/CSAMVC).

## References and public distribution

Dataset references are provided in the manuscript. This package supplies the specific precomputed files used in the experiments; the filenames are listed above.

The `Hdigit.mat` file matches the file distributed in [ManshengChen/Multi-view_Datasets](https://github.com/ManshengChen/Multi-view_Datasets/blob/main/Image%20Multi-view%20Datasets/Hdigit.mat), accompanying:

Chen, M.-S., et al. (2022). *Representation Learning in Multi-view Clustering: A Literature Review*. Data Science and Engineering, 7, 225-241. [Paper](https://doi.org/10.1007/s41019-022-00190-8).

## File identification and version information

Available upstream release information is reported below and distinguished from the versions of the processed experimental files. The exact experimental files are identified by their filenames and SHA-256 checksums. The dataset-reference column reproduces the references used in the manuscript and is separate from a processed-file download source.

| Dataset | File name | Dataset reference | Version information | SHA-256 |
|---|---|---|---|---|
| Fashion | `Fashion.mat` | Xiao et al. (2017) | Experimental file identified by SHA-256 | `28e39097c5c21dc821afdd1d6e97f6bc9aedf0540d897a620c01da4daf1a8c9c` |
| Digit | `digit.mat` | Peng et al. (2019) | Experimental file identified by SHA-256 | `481f7bfbf54d8cdf9f7f2f5f9e17d88ebebe0be554e99de1d008e0edb153f964` |
| MNIST-USPS | `MNIST_USPS.mat` | Peng et al. (2019) | Experimental file identified by SHA-256 | `9b8417a9dcbd8ef335a9d169ae93bcc8cd32db15e9c6d2bd208736e0e72d7a0d` |
| Caltech-2V | `Caltech-2V.mat` | Fei-Fei et al. (2004) | Experimental file identified by SHA-256 | `7e77bdcff57f27be986b78e2adda750d01d41f4b826be6ad07d145c355032dfd` |
| Caltech-3V | `Caltech-3V.mat` | Fei-Fei et al. (2004) | Experimental file identified by SHA-256 | `afeda6794ad61bf02c05e15a13cac30dcaf3d0d744e32b97ba3963d1d75ba411` |
| Caltech-4V | `Caltech-4V.mat` | Fei-Fei et al. (2004) | Experimental file identified by SHA-256 | `e3ca952f994d52bcca2bbab4403f7120329dbe704ac12ec007c09b4624341f4b` |
| Caltech-5V | `Caltech-5V.mat` | Fei-Fei et al. (2004) | Experimental file identified by SHA-256 | `dd967b3b1fa3056d6748a0a98d88032b380238fc175d3407af887e53b8e6319b` |
| CIFAR-10 | `Cifar10.mat` | Krizhevsky et al. (2009) | Experimental file identified by SHA-256 | `a634b6c7ca1a982720db0a248290d14990c9d397f62740881d8e628220b3ede9` |
| HDigit | `Hdigit.mat` | Chen et al. (2022) | Matches the file distributed in ManshengChen/Multi-view_Datasets; exact file identified by SHA-256 | `af2f600a05137ab12697a169397864d6be7c5bee40ba4ce25db7f4074f0296ce` |
| NUS-WIDE | `NUS-WIDE.mat` | Chua et al. (2009) | Experimental file identified by SHA-256 | `33eed3317e90f054117df4af09009aa44e78f0a147159b29446e6ebb8570ecd7` |
| Reuters | `Reuters.mat` | Amini et al. (2009) | Upstream collection: Distribution 1.0 (2009-09-30); processed `.mat` file identified by SHA-256 | `2d162578af29b0506bcc23999cb37e2dfd04fe7fd2815ab4ceaa99f696c63aff` |

The original Reuters multilingual collection is explicitly labeled **Distribution 1.0 (30 September 2009)** on the [authors' data page](https://ama.liglab.fr/~amini/DataSets/Classification/Multiview/ReutersMutliLingualMultiView.htm). This is upstream collection metadata, not a separately verified release number for the processed `Reuters.mat` file.

## References cited in the manuscript

- Xiao, H., Rasul, K., and Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.
- Peng, X., Huang, Z., Lv, J., Zhu, H., and Zhou, J. T. (2019). *COMIC: Multi-view Clustering Without Parameter Selection*. ICML, 5092-5101.
- Fei-Fei, L., Fergus, R., and Perona, P. (2004). *Learning Generative Visual Models from Few Training Examples: An Incremental Bayesian Approach Tested on 101 Object Categories*. CVPR Workshop.
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical report.
- Chen, M.-S., et al. (2022). *Representation Learning in Multi-view Clustering: A Literature Review*. Data Science and Engineering, 7, 225-241.
- Chua, T.-S., et al. (2009). *NUS-WIDE: A Real-World Web Image Database from National University of Singapore*. ACM International Conference on Image and Video Retrieval.
- Amini, M.-R., Usunier, N., and Goutte, C. (2009). *Learning from Multiple Partially Observed Views - an Application to Multilingual Text Categorization*. Advances in Neural Information Processing Systems, 22.
