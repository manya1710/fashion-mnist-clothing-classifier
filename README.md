# Clothing image classification on Fashion-MNIST

At 28 × 28 pixels, a shirt and a T-shirt can have almost the same outline. This project compares a small convolutional neural network (CNN) with a fully connected baseline on ten Fashion-MNIST classes. Across three seeds, the full CNN averaged **87.32%** test accuracy. The baseline averaged **83.59%**. The demo shows a few of the mistakes behind those numbers.

## Setup

Use Python 3.12. On Windows, create a virtual environment from the repository folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. On Windows or Linux, install the CPU build of PyTorch first, then the remaining dependencies.

```text
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On macOS, start with `python -m pip install -r requirements.txt`.

## Try the saved model

```text
python demo.py
python demo.py --image demo.png
```

The demo uses the saved full CNN from seed 42 and runs offline after setup. It prints the actual label, the model's guess, and the top softmax score for five test images. Image 5806 is labeled `Shirt`. The model calls it `T-shirt/top` with a 98.5% score. The optional second command saves a labeled image sheet.

## Reproduce the experiments

```text
python train.py --data data --out rerun
python analyze.py --data data --results rerun
python demo.py --results rerun
```

The training script downloads and verifies the four Fashion-MNIST files when they are missing. To run training without network access, put the original four gzip files in the directory passed to `--data`. The reproduction commands write to `rerun/` so the included results stay available for comparison.

All five setups share the same 20,000 training and 5,000 validation images, with an equal number per class. The 10,000 official test images stay separate until scoring. Each setup runs for six epochs with batches of 256, Adam at 0.001, and cross-entropy loss. The seeds are 42, 73, and 101. The script picks the checkpoint with the highest validation accuracy and takes the earlier epoch if two scores tie.

The checked-in runs were produced with PyTorch 2.7.1+cpu, NumPy 2.3.5 and four CPU threads on Windows. The data split and seeds are fixed. Small differences can occur across CPU platforms or numerical libraries.

## Results

| Setup | Test accuracy (mean ± SD) | Macro F1 | Change vs full CNN (pp) |
| --- | ---: | ---: | ---: |
| MLP baseline | 83.59 ± 0.29% | 83.49% | -3.73 |
| Full CNN | 87.32 ± 0.20% | 87.24% | +0.00 |
| CNN without batch normalization | 82.35 ± 0.46% | 82.00% | -4.97 |
| CNN without dropout | 87.49 ± 0.48% | 87.45% | +0.17 |
| CNN without horizontal flips | 87.93 ± 0.51% | 87.91% | +0.60 |

Accuracy and macro F1 are means across the three seeds. SD is the sample standard deviation in percentage points. Each ablation removes one training choice from the full CNN. Removing batch normalization caused the largest drop, at 4.97 points. The CNN without flips scored highest on this split, at 87.93%. These comparisons cover one data split and six epochs.

In the seed-42 run, the full CNN labeled 656 of 1,000 actual shirts correctly. It called 130 of them `T-shirt/top`. The reverse error happened 118 times. The pictures show one example each of those two mistakes and one pullover the model called a coat.

![Three misclassified Fashion-MNIST test images](results/failure_examples.png)

## Where to find the code and results

| File | Contents |
| --- | --- |
| `fashion_data.py` | Data download, checksums and split |
| `train.py` | Model definitions, training and ablations |
| `analyze.py` | Aggregate scores, common confusions and demo examples |
| `demo.py` | Offline prediction with the saved CNN |
| `results/runs.csv` and `results/learning_curves.csv` | One row per run and one row per epoch |
| `results/confusion_*.csv` | Actual labels by row and predicted labels by column, both in the same class order |
| `results/summary.json` | Mean results, class recalls and selected test images |
| `results/cnn_seed42.pt` | CNN weights for the offline demo |

## Data and references

- Han Xiao, Kashif Rasul and Roland Vollgraf. [Fashion-MNIST](https://arxiv.org/abs/1708.07747), 2017. [Data and class labels](https://github.com/zalandoresearch/fashion-mnist).
- Diederik P. Kingma and Jimmy Ba. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980), 2015.

The included example images come from Fashion-MNIST and retain Zalando SE's MIT license. See [FASHION-MNIST-LICENSE.txt](FASHION-MNIST-LICENSE.txt).
