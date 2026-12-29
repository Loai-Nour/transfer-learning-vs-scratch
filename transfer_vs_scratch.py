"""
Transfer Learning vs. Training from Scratch on a Small Dataset
==============================================================

THE QUESTION
    If we only have a small number of labelled images, how much does starting
    from a network that was PRE-TRAINED on a huge dataset (ImageNet) help,
    compared with training a network from random weights?  And how does that
    benefit change as we give the models more training images?

THE EXPERIMENT
    We train three models on CIFAR-10 (10 classes of 32x32 colour images) using
    training sets of 500, 1,250, 2,500 and 5,000 images:

      1. custom_cnn        - a small CNN we design ourselves, random weights.
      2. resnet18_scratch  - ResNet-18 architecture, random weights.
      3. resnet18_pre      - ResNet-18 architecture, ImageNet-pretrained weights,
                             then fine-tuned on our small training set
                             (this is "transfer learning").

    Model 2 exists to separate two effects that would otherwise be mixed up:
      * the effect of the ARCHITECTURE (ResNet vs. our CNN), and
      * the effect of the PRETRAINED WEIGHTS.
    Comparing 2 vs. 3 isolates the pretrained weights (same architecture).
    Comparing 1 vs. 2 isolates the architecture (both random weights).

FAIR COMPARISON
    Everything except the model is identical: the data, the augmentation, the
    number of epochs, the optimizer type, the learning-rate schedule, the batch
    size, and the way we pick the best epoch and evaluate.  Each experiment is
    repeated with 3 random seeds, and we report mean +/- standard deviation.

HOW THE DATA IS SPLIT (never mix these up!)
    * TRAIN      : the images the model learns from (500 ... 5,000 images).
    * VALIDATION : 1,000 images the model never trains on.  We use them only to
                   pick the best epoch (model selection).
    * TEST       : the official 10,000 CIFAR-10 test images.  Used ONCE at the
                   end to report the final accuracy.  Never used for any
                   decision, so the reported accuracy is an honest estimate.

USAGE (Kaggle / Colab with a GPU)
    python transfer_vs_scratch_documented.py --quick     # ~2 minute smoke test
    python transfer_vs_scratch_documented.py             # full experiment
    python transfer_vs_scratch_documented.py --epochs 30 --seeds 0 1 2

OUTPUTS (written to the --out folder, default ./results)
    results.csv            one row per (seed, training size, model)
    summary.csv            mean and std of test accuracy per (model, size)
    histories.json         per-epoch loss/accuracy curves for every run
    accuracy_vs_size.png   the main figure: accuracy vs. number of training images
    curves_full_data.png   training/validation curves for the largest training set
    confusion_<model>.png  normalized confusion matrix for each model
"""

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import argparse   # reads command-line options such as --epochs 30
import json       # saves the training histories to a .json file
import os         # creates folders and builds file paths
import time       # measures how long each training run takes

import matplotlib
matplotlib.use("Agg")  # "Agg" draws plots to files without needing a screen (needed on servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn            # neural-network layers and loss functions
import torchvision               # datasets (CIFAR-10) and pretrained models (ResNet-18)
import torchvision.transforms as T  # image preprocessing and augmentation
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
# Internal model names. They are used as dictionary keys and in file names.
MODELS = ["custom_cnn", "resnet18_scratch", "resnet18_pre"]

# Human-readable names used in plot legends and titles.
LABELS = {
    "custom_cnn": "Custom CNN (scratch)",
    "resnet18_scratch": "ResNet-18 (scratch)",
    "resnet18_pre": "ResNet-18 (pretrained, fine-tuned)",
}

# The 10 CIFAR-10 classes, in the order torchvision numbers them (0..9).
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Mean and standard deviation of each colour channel (R, G, B) over ImageNet.
# The pretrained ResNet was trained with images normalized this way, so we MUST
# feed it images normalized the same way.  For fairness we use the same
# normalization for all three models.
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet stats


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class SubsetDS(Dataset):
    """A PyTorch Dataset that exposes only chosen images of a bigger dataset.

    Why we need it: torchvision's CIFAR10 gives us all 50,000 training images.
    We want to train on only a few hundred or thousand of them, and we also
    want to apply a transform (augmentation / normalization) to each image.
    This small wrapper takes a list of indices and applies the transform.

    A PyTorch Dataset must provide two things:
        __len__      -> how many items there are
        __getitem__  -> the i-th item (here: the transformed image and its label)
    """

    def __init__(self, base, indices, transform):
        # base      : the full torchvision dataset (images are PIL images)
        # indices   : which images of `base` belong to this subset
        # transform : preprocessing/augmentation applied to every image we return
        self.base, self.indices, self.transform = base, list(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        # Translate subset position i -> position in the full dataset.
        img, y = self.base[self.indices[i]]
        # Apply the transform (PIL image -> normalized tensor) and return the label.
        return self.transform(img), y


def make_transforms(img_size):
    """Build the training transform (with augmentation) and the eval transform.

    DATA AUGMENTATION creates slightly different versions of each training image
    every epoch (shifted, mirrored).  This acts as a regularizer: with very few
    images, models memorize them (overfit); augmentation makes memorizing harder.
    It is applied ONLY to training data, never to validation or test data,
    because we want those to be measured on the real, unmodified images.
    """
    train_tf = T.Compose([
        # CIFAR images are 32x32.  We enlarge them to img_size (default 64)
        # because the pretrained ResNet works better on larger images.
        T.Resize(img_size),
        # Pad the border by 1/8 of the image and cut out a random img_size crop:
        # this randomly shifts the object around by a few pixels.
        T.RandomCrop(img_size, padding=img_size // 8),
        # Mirror the image left-right half of the time (a flipped cat is still a cat).
        T.RandomHorizontalFlip(),
        # Convert the PIL image to a tensor with values in [0, 1].
        T.ToTensor(),
        # Shift/scale each colour channel using the ImageNet mean and std.
        T.Normalize(MEAN, STD),
    ])
    # Evaluation: same resizing and normalization, but NO random augmentation.
    eval_tf = T.Compose([T.Resize(img_size), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train_tf, eval_tf


def build_splits(train_base, pool_size, n_val, seed):
    """Create a fixed validation set and shuffled per-class image lists.

    Returns:
        val_idx   : indices of the validation images (never used for training)
        per_class : dict {class_number: shuffled list of remaining image indices}

    Taking the first k images of each class list later gives us STRATIFIED
    (balanced) subsets that are also NESTED: the 500-image subset is contained
    in the 1,250-image subset, which is contained in the 2,500-image subset, etc.
    Nesting makes the "accuracy vs. training size" curve a clean comparison,
    because going from one size to the next only ADDS images.

    `seed` makes the shuffling reproducible: the same seed always gives the
    same split.  Different seeds give different splits, which lets us measure
    how much results vary from run to run.
    """
    rng = np.random.RandomState(seed)               # reproducible random generator
    targets = np.array(train_base.targets)          # label (0..9) of every training image
    perm = rng.permutation(len(targets))            # random ordering of all image indices
    # The first n_val shuffled images become the validation set; the rest remain
    # available as candidates for training.
    val_idx, rest = perm[:n_val], perm[n_val:]
    # Group the candidate images by class (the order inside each group is random).
    per_class = {c: [i for i in rest if targets[i] == c] for c in range(10)}
    return val_idx, per_class


def subset_indices(per_class, n_total):
    """Pick a class-balanced training subset of n_total images.

    Example: n_total=500 -> 50 images from each of the 10 classes.
    Because per_class lists are already shuffled, taking the first k of each is
    a random sample, and a larger n_total always includes the smaller subsets.
    """
    k = n_total // 10   # images per class
    return [i for c in range(10) for i in per_class[c][:k]]


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def conv_block(cin, cout):
    """One building block of our custom CNN.

    Layout: [Conv -> BatchNorm -> ReLU] x 2, then MaxPool.

    * Conv2d(3x3)   : learns small image filters (edges, textures, ...).
                      padding=1 keeps the image size unchanged.
                      bias=False because BatchNorm already adds a learnable shift.
    * BatchNorm2d   : normalizes activations, which makes training faster and
                      more stable.
    * ReLU          : the non-linearity, max(0, x).  Without it, stacked
                      convolutions would collapse into one linear operation.
    * MaxPool2d(2)  : halves the width and height, keeping the strongest
                      response in each 2x2 area.  This reduces computation and
                      gives some tolerance to small shifts.
    """
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Our own small CNN: 4 conv blocks (32-64-128-256) -> global avg pool -> dropout -> linear.

    Shape of the data as it flows through (for a 64x64 input image):
        input         3 x 64 x 64
        block 1      32 x 32 x 32     (channels grow, spatial size halves)
        block 2      64 x 16 x 16
        block 3     128 x  8 x  8
        block 4     256 x  4 x  4
        global pool 256 x  1 x  1     (average of each channel)
        classifier  10 numbers        (one score per class)

    Early blocks detect simple patterns (edges); deeper blocks combine them into
    more complex shapes.  This is deliberately a small network, so it can be
    trained from scratch on a few thousand images without being huge.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256)
        )
        # Global average pooling: collapse each 4x4 feature map to a single
        # number.  This removes the need for a big, overfit-prone fully-connected layer.
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Dropout randomly zeroes 30% of the features during training so the
        # classifier cannot rely too heavily on any single feature (regularization).
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        # forward() defines how an input batch is turned into class scores.
        return self.head(self.pool(self.features(x)))


def build_model(name, num_classes=10):
    """Create one of the three models by name."""
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    # Both ResNet variants use the SAME architecture.  The only difference is
    # whether we start from ImageNet-trained weights or from random weights.
    weights = torchvision.models.ResNet18_Weights.DEFAULT if name == "resnet18_pre" else None
    m = torchvision.models.resnet18(weights=weights)
    # The original ResNet-18 ends with a layer that outputs 1,000 ImageNet
    # classes.  We replace it with a new, randomly initialized layer that
    # outputs our 10 CIFAR classes.  (This is the "new head".)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build_optimizer(name, model, lr, wd):
    """Create the optimizer (the algorithm that updates the weights).

    We use AdamW for every model.  `lr` is the learning rate (step size) and
    `wd` is weight decay, a small penalty on large weights that reduces overfitting.

    For the PRETRAINED model we use DISCRIMINATIVE learning rates:
        * the backbone (pretrained layers) gets lr/10 -> small, careful updates,
          because these weights are already good and we do not want to destroy
          what they learned on ImageNet;
        * the new head gets the full lr -> it starts random and must learn fast.
    """
    if name == "resnet18_pre":
        # lower LR for pretrained backbone, higher for the new classifier head
        head = list(model.fc.parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        groups = [{"params": backbone, "lr": lr / 10}, {"params": head, "lr": lr}]
        return torch.optim.AdamW(groups, weight_decay=wd)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


# ----------------------------------------------------------------------------
# Train / evaluate
# ----------------------------------------------------------------------------
@torch.no_grad()  # during evaluation we do not need gradients: saves memory and time
def evaluate(model, loader, device, criterion):
    """Run the model on a dataset and return (loss, accuracy, predictions, true labels)."""
    model.eval()  # eval mode: turns OFF dropout and makes BatchNorm use its running statistics
    total_loss, preds, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        # autocast runs the math in 16-bit precision on the GPU: faster, less memory.
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)              # class scores ("logits"), shape (batch, 10)
            loss = criterion(out, y)
        total_loss += loss.item() * x.size(0)   # weight by batch size to get a correct average
        preds.append(out.argmax(1).cpu())       # predicted class = highest score
        labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return total_loss / len(labels), float((preds == labels).mean()), preds, labels


def train_one(name, train_ds, val_ds, test_ds, args, device, seed):
    """Train ONE model on ONE training subset and return its test results.

    Steps:
        1. build the model, loss, optimizer and learning-rate scheduler
        2. for each epoch: train on the training set, measure on validation
        3. remember the weights of the best validation epoch
        4. load those best weights and measure accuracy on the test set
    """
    # Fix the random seeds so this run is reproducible.
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_model(name).to(device)  # move the model to the GPU
    n_params = sum(p.numel() for p in model.parameters())  # parameter count, for the report

    # Cross-entropy: the standard loss for multi-class classification.  It is
    # small when the model gives a high score to the correct class.
    criterion = nn.CrossEntropyLoss()
    opt = build_optimizer(name, model, args.lr, args.wd)

    # OneCycleLR changes the learning rate during training: it starts low,
    # rises to a peak (max_lr), then decays smoothly to nearly zero.  This
    # usually trains faster and ends at a better solution than a constant rate.
    # It needs to know the total number of steps = epochs x batches per epoch.
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups],
        epochs=args.epochs, steps_per_epoch=max(1, len(train_ds) // args.batch_size + 1))

    # GradScaler is the companion of 16-bit training: it scales the loss so that
    # tiny gradients do not round to zero in 16-bit numbers.
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    # DataLoaders feed the data to the model in mini-batches.  shuffle=True for
    # training so each epoch sees the images in a different order.
    mk = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                                        num_workers=args.workers, pin_memory=True)
    train_loader, val_loader, test_loader = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

    # Per-epoch record of loss and accuracy, used to draw the training curves.
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_state = -1.0, None

    for epoch in range(args.epochs):
        model.train()  # train mode: dropout ON, BatchNorm uses batch statistics
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)   # clear gradients left from the previous step
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)                # forward pass: compute predictions
                loss = criterion(out, y)      # how wrong are they?
            scaler.scale(loss).backward()     # backward pass: compute gradients of the loss
            scaler.step(opt)                  # update the weights using the gradients
            scaler.update()                   # adjust the loss scale for the next step
            sched.step()                      # advance the learning-rate schedule
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)

        # End of epoch: measure performance on the validation set.
        v_loss, v_acc, _, _ = evaluate(model, val_loader, device, criterion)
        hist["train_loss"].append(loss_sum / n)
        hist["train_acc"].append(correct / n)
        hist["val_loss"].append(v_loss)
        hist["val_acc"].append(v_acc)

        # Model selection: keep a copy of the weights from the best validation epoch.
        # We choose with VALIDATION accuracy, never test accuracy, so the test
        # score stays an honest, unbiased estimate.
        if v_acc > best_val:  # model selection on validation, never on test
            best_val = v_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Restore the best weights and measure the final test accuracy ONCE.
    model.load_state_dict(best_state)
    t_loss, t_acc, preds, labels = evaluate(model, test_loader, device, criterion)
    return {"test_acc": t_acc, "test_loss": t_loss, "best_val_acc": best_val,
            "params": n_params, "history": hist, "preds": preds, "labels": labels}


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_accuracy_vs_size(df, out):
    """Main figure: test accuracy vs. number of training images, one line per model.

    Points are the mean over seeds; error bars are the standard deviation.
    The x axis is logarithmic because the training sizes grow by multiples.
    """
    plt.figure(figsize=(7, 4.5))
    for m in MODELS:
        g = df[df.model == m].groupby("n_train").test_acc.agg(["mean", "std"]).fillna(0)
        plt.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, marker="o", capsize=3, label=LABELS[m])
    plt.xscale("log")
    plt.xlabel("Number of training images (log scale)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Transfer learning vs. training from scratch")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "accuracy_vs_size.png"), dpi=200)
    plt.close()


def plot_curves(histories, out):
    """Training curves for the largest training set (first seed).

    Left : training loss (solid) and validation loss (dashed) per epoch.
           A growing gap between them means overfitting.
    Right: validation accuracy per epoch, showing how fast each model learns.
    """
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m, h in histories.items():
        ax[0].plot(h["train_loss"], label=f"{LABELS[m]} train")
        ax[0].plot(h["val_loss"], "--", label=f"{LABELS[m]} val")
        ax[1].plot(h["val_acc"], label=LABELS[m])
    ax[0].set(title="Loss (full training subset)", xlabel="Epoch", ylabel="Cross-entropy")
    ax[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "curves_full_data.png"), dpi=200)
    plt.close()


def plot_confusion(name, preds, labels, out):
    """Normalized confusion matrix: rows = true class, columns = predicted class.

    Each row sums to 1, so the diagonal shows the per-class accuracy (recall)
    and off-diagonal cells show which classes get mistaken for which.
    (For CIFAR-10 the typical confusions are cat <-> dog.)
    """
    cm = confusion_matrix(labels, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xlabel="Predicted", ylabel="True", title=f"{LABELS[name]} - confusion matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"confusion_{name}.png"), dpi=200)
    plt.close()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    # ---- command-line options (all have sensible defaults) -------------------
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="./data")                  # where CIFAR-10 is downloaded
    p.add_argument("--out", default="./results")                # where results are saved
    p.add_argument("--img-size", type=int, default=64)          # images are resized to this
    p.add_argument("--pool", type=int, default=5000, help="largest training subset (images)")
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])  # of the pool
    p.add_argument("--n-val", type=int, default=1000)           # validation set size
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)            # peak learning rate
    p.add_argument("--wd", type=float, default=1e-2)            # weight decay
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=2)            # parallel data-loading processes
    p.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    args = p.parse_args()
    if args.quick:
        # Tiny settings just to check that the whole pipeline runs without errors.
        args.epochs, args.seeds, args.fractions, args.pool = 2, [0], [0.1, 1.0], 1000

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ---- data ---------------------------------------------------------------
    train_tf, eval_tf = make_transforms(args.img_size)
    # download=True fetches CIFAR-10 the first time (needs internet).
    train_base = torchvision.datasets.CIFAR10(args.data, train=True, download=True)
    test_base = torchvision.datasets.CIFAR10(args.data, train=False, download=True)
    test_idx = list(range(len(test_base)))
    if args.quick:
        test_idx = test_idx[:2000]
    test_ds = SubsetDS(test_base, test_idx, eval_tf)  # test images: no augmentation

    # rows       : one dictionary per finished run (becomes results.csv)
    # histories  : the learning curves of every run
    # last_full  : results of the largest-size run (first seed), used for the
    #              curves and confusion-matrix figures
    rows, histories, last_full = [], {}, {}

    # ---- the experiment: seeds x training sizes x models ---------------------
    for seed in args.seeds:
        val_idx, per_class = build_splits(train_base, args.pool, args.n_val, seed)
        val_ds = SubsetDS(train_base, val_idx, eval_tf)  # validation: no augmentation
        for frac in args.fractions:
            n_train = int(args.pool * frac)
            tr_idx = subset_indices(per_class, n_train)
            train_ds = SubsetDS(train_base, tr_idx, train_tf)  # training: WITH augmentation
            for name in MODELS:
                t0 = time.time()
                r = train_one(name, train_ds, val_ds, test_ds, args, device, seed)
                print(f"seed={seed} n={len(tr_idx):5d} {name:17s} "
                      f"test_acc={r['test_acc']:.4f} val_acc={r['best_val_acc']:.4f} "
                      f"({time.time() - t0:.0f}s)")
                rows.append({"seed": seed, "fraction": frac, "n_train": len(tr_idx), "model": name,
                             "test_acc": r["test_acc"], "test_loss": r["test_loss"],
                             "best_val_acc": r["best_val_acc"], "params": r["params"]})
                histories[f"{name}|seed{seed}|n{len(tr_idx)}"] = r["history"]
                if frac == max(args.fractions) and seed == args.seeds[0]:
                    last_full[name] = r
                # Save after EVERY run, so partial results survive a crash or timeout.
                pd.DataFrame(rows).to_csv(os.path.join(args.out, "results.csv"), index=False)

    # ---- save results and make the figures -----------------------------------
    df = pd.DataFrame(rows)
    with open(os.path.join(args.out, "histories.json"), "w") as f:
        json.dump(histories, f)
    plot_accuracy_vs_size(df, args.out)
    plot_curves({m: r["history"] for m, r in last_full.items()}, args.out)
    for m, r in last_full.items():
        plot_confusion(m, r["preds"], r["labels"], args.out)

    # Mean and standard deviation of test accuracy across seeds.
    summary = df.groupby(["model", "n_train"]).test_acc.agg(["mean", "std"]).round(4)
    print("\nTest accuracy (mean/std over seeds):\n", summary)
    summary.to_csv(os.path.join(args.out, "summary.csv"))


if __name__ == "__main__":
    main()


# ============================================================================
# DISCUSSION CHEAT SHEET (questions you may be asked, and short answers)
# ============================================================================
# Q: Why did you normalize with the ImageNet mean/std?
#    The pretrained ResNet was trained on images normalized that way. Feeding it
#    differently scaled inputs would hurt it. We use the same for all models so
#    the comparison stays fair.
#
# Q: Why is the pretrained model better with little data?
#    Its early layers already detect general features (edges, textures, shapes)
#    learned from 1.2 million ImageNet images. It only has to adapt them, instead
#    of learning everything from a few hundred images.
#
# Q: Why does the gap shrink with more data?
#    Scratch models can learn good features themselves once they see enough
#    images, so the head start from pretraining matters less.
#
# Q: Why does ResNet-18 from scratch lose to the small custom CNN?
#    ResNet-18 has about 11 million parameters; on a few thousand images it is
#    harder to train and overfits more. The small CNN fits this data size better.
#    So the gain comes from the pretrained WEIGHTS, not from the architecture.
#
# Q: Why use a validation set? Why not pick the best epoch on the test set?
#    Choosing on the test set would leak information and make the reported
#    accuracy optimistic. Validation is for decisions; test is for the final report.
#
# Q: What is the point of data augmentation?
#    It shows the model slightly different versions of each image every epoch,
#    which reduces overfitting when training data is scarce.
#
# Q: Why a lower learning rate for the pretrained backbone?
#    Its weights are already good. Big updates would destroy that knowledge
#    ("catastrophic forgetting"); the new head starts random and needs larger updates.
#
# Q: What are the limitations of your study?
#    Images are small (32x32 upsampled to 64x64), 20 epochs, no per-model
#    hyperparameter tuning, and training sets up to only 5,000 images, so we cannot
#    say whether scratch training would catch up with much more data.
