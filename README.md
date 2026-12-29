# Transfer Learning vs. Training from Scratch on Small Datasets

Course project for **CSE 433: Emerging Topics in Computer Science and Engineering**, Egypt-Japan University of Science and Technology (E-JUST).

**Authors:** Loai Ashraf Nour (120220358) and Youssef Mohamed Ibrahim (120230190)

We study how much an ImageNet-pretrained **ResNet-18** helps when only a few labelled images are available. On **CIFAR-10 used exactly as published**, we compare a custom CNN, a randomly initialized ResNet-18, and a pretrained ResNet-18 that we **fine-tune**, on training sets of 500 to 5,000 images. Every model gets the same data, preprocessing and training protocol. We then study how deeply to fine-tune and what input resolution to use.

Full write-up: [`report/Project_Report_CSE433.pdf`](report/Project_Report_CSE433.pdf)

## Key results

Test accuracy (%) on the official 10,000-image CIFAR-10 test set, 64x64 input, mean over 3 seeds:

| Training images | Custom CNN | ResNet-18 scratch | ResNet-18 fine-tuned |
|---|---|---|---|
| 500 | 44.0 | 42.3 | **61.6** |
| 1,250 | 56.4 | 51.3 | **73.1** |
| 2,500 | 64.2 | 58.3 | **78.3** |
| 5,000 | 74.2 | 68.4 | **83.2** |

Fine-tuning depth (ResNet-18, 3 seeds):

| Training images | Scratch | Linear probe (frozen backbone) | Last stage only | Full fine-tuning |
|---|---|---|---|---|
| 500 | 42.3 | 57.5 | 61.6 | 61.6 |
| 5,000 | 68.4 | 68.8 | 77.6 | 83.2 |

Input resolution (5,000 images, 2 seeds): the fine-tuned ResNet-18 reaches 70.0% / 83.1% / 90.4% at 32 / 64 / 128 pixels, while the custom CNN gets 75.4% / 74.2% / 68.5%. At the native 32x32 the custom CNN wins.

## How the data is used

- Standard CIFAR-10 from `torchvision`, no cleaning, relabelling, extra or synthetic data.
- The official 10,000-image test set is used once, at the end. 1,000 random training images are held out for validation (best-epoch selection).
- Training subsets (500, 1,250, 2,500, 5,000) are class-balanced and nested, and **identical for every model** for a given seed.

## How we fine-tune ResNet-18

1. Load torchvision ResNet-18 with ImageNet weights.
2. Replace the 1,000-class last layer with a new `Linear(512, 10)`.
3. Normalize inputs with ImageNet mean and std.
4. Train all layers with two learning rates: `1e-3` for the new layer, `1e-4` for the pretrained layers.
5. AdamW (weight decay 0.01), OneCycle schedule, 20 epochs, batch size 64, mixed precision.
6. Keep the epoch with the best validation accuracy; evaluate on the test set once.

## Repository structure

```
.
├── transfer_vs_scratch.py     main experiment: data splits, models, training, evaluation, plots
├── extension_experiments.py   fine-tuning strategies, resolution, t-SNE, silhouette, Grad-CAM
├── demo.py                    trains the fine-tuned model and makes a prediction video
├── requirements.txt
├── report/                    project report (PDF)
├── results/                   main experiment: CSV files and figures
└── results_ext/               extension experiments: CSV files and figures
```

`extension_experiments.py` and `demo.py` import `transfer_vs_scratch.py`, so keep the files in the same folder.

## Setup

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended (free Kaggle or Colab GPUs work). CIFAR-10 is downloaded automatically into `./data`.

## Reproduce

```bash
# main experiment (roughly 30 to 40 minutes on a T4 GPU, an estimate)
python transfer_vs_scratch.py --quick      # 2-minute smoke test
python transfer_vs_scratch.py              # full experiment -> ./results

# extension experiments (roughly 1 hour, an estimate)
python extension_experiments.py --quick
python extension_experiments.py --only features
python extension_experiments.py --only strategies
python extension_experiments.py --only resolution   # -> ./results_ext

# prediction video (trains the model once, then classifies vehicle images)
python demo.py
python demo.py --video my_clip.mp4         # optional: classify the frames of your own clip
```

## Limitations

One dataset (CIFAR-10) and one pretrained architecture (ResNet-18); 20 epochs with no per-model hyperparameter tuning; training sets of at most 5,000 images; 2 to 3 seeds. The model is an image classifier (one label per image), not an object detector. See the report for details.
