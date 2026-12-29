"""
Extension experiments for "Transfer Learning vs. Training from Scratch"
=======================================================================

WHERE THIS FILE FITS
    The first script (transfer_vs_scratch.py) compared three models on CIFAR-10
    subsets of 500 to 5,000 images:
        custom_cnn, resnet18_scratch, resnet18_pre (pretrained, fine-tuned).
    This script goes further and answers three follow-up questions.  It REUSES
    code from the first script (data splits, augmentation, the custom CNN, the
    evaluation function), so BOTH files must be in the same folder.

    NOTE ON FILE NAMES: this script does `import transfer_vs_scratch`.  The
    documented copy of the first script is called
    transfer_vs_scratch_documented.py (identical code, more comments).  If you
    run from the documented files, rename that copy to transfer_vs_scratch.py.

THE THREE EXPERIMENTS
    1. STRATEGIES  - "How should we fine-tune?"
         scratch      : ResNet-18, random weights, everything trained (baseline)
         linear_probe : pretrained ResNet-18, backbone FROZEN, only the new
                        last layer is trained (5,130 trainable parameters)
         layer4       : pretrained, only the last stage (layer4) and the new
                        last layer are trained (about 8.4M parameters)
         full         : pretrained, the whole network is fine-tuned (11.2M)
       Question: how much of the benefit comes from simply REUSING pretrained
       features, and how much from ADAPTING them to the new task?

    2. RESOLUTION  - "Was 64x64 a handicap?"
       The pretrained ResNet saw large images (about 224x224) on ImageNet.
       CIFAR images are only 32x32.  We train the custom CNN and the
       pretrained ResNet at 32, 64 and 128 pixels (images are resized up).

    3. FEATURES    - "WHY does transfer learning work?"
       Trains the three models once (5,000 images, 64x64), then
         * t-SNE: squashes each model's learned features into a 2-D picture;
         * silhouette score: ONE number for how well classes separate in
           feature space (-1 to 1, higher = better separated clusters);
         * Grad-CAM: heatmaps of which image regions drive the prediction.

USAGE (Kaggle / Colab with a GPU)
    python extension_experiments.py --quick              # smoke test, minutes
    python extension_experiments.py --only features      # fastest, best figures
    python extension_experiments.py --only strategies
    python extension_experiments.py --only resolution    # slowest (128-pixel runs)
    python extension_experiments.py                      # all three

OUTPUTS (written to --out, default ./results_ext)
    strategies.csv / strategies.png    resolution.csv / resolution.png
    silhouette.csv / tsne.png          gradcam.png

RESULTS WE OBTAINED (for reference when presenting)
    Strategies (accuracy at 500 / 5,000 training images):
        scratch 42.3 / 68.4   linear probe 57.5 / 68.8
        layer4  61.6 / 77.6   full fine-tune 61.6 / 83.2
    Resolution (5,000 images): custom CNN 75.4 / 74.2 / 68.5 at 32 / 64 / 128 px;
        pretrained ResNet 70.0 / 83.1 / 90.4 at 32 / 64 / 128 px.
    Silhouette: custom CNN 0.11, ResNet scratch 0.07, ResNet pretrained 0.07.
"""

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import argparse  # command-line options such as --only features
import os        # folders and file paths
import time      # timing each run

import matplotlib
matplotlib.use("Agg")  # draw plots straight to image files (no screen needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.manifold import TSNE                 # 2-D embedding of high-dimensional features
from sklearn.metrics import silhouette_score      # cluster-separation score
from torch.utils.data import DataLoader

import transfer_vs_scratch as tvs  # data splits, augmentation, CustomCNN, evaluate(), constants

# ----------------------------------------------------------------------------
# Experiment 1 settings: which "strategy" means which model + freezing rule
# ----------------------------------------------------------------------------
# strategy name -> (model kind from transfer_vs_scratch.py, freezing rule)
# "scratch" uses the randomly initialised ResNet-18 and trains everything.
STRATEGIES = {
    "scratch": ("resnet18_scratch", "full"),
    "linear_probe": ("resnet18_pre", "linear_probe"),
    "layer4": ("resnet18_pre", "layer4"),
    "full": ("resnet18_pre", "full"),
}
# Names used in the plot legend.
STRAT_LABELS = {
    "scratch": "ResNet-18 scratch",
    "linear_probe": "Pretrained, frozen backbone (linear probe)",
    "layer4": "Pretrained, fine-tune last stage only",
    "full": "Pretrained, fine-tune everything",
}


# ----------------------------------------------------------------------------
# Building models with a freezing rule
# ----------------------------------------------------------------------------
def make_model(kind, strategy):
    """Create a model and freeze the parts the strategy says to freeze.

    "Freezing" means setting requires_grad=False on a weight, so the optimizer
    never changes it.  Parameter names in torchvision's ResNet look like
    'layer4.1.conv2.weight' or 'fc.weight', so we can choose by name prefix:
        'fc.'     = the final classification layer (the one we replaced)
        'layer4'  = the last of the four residual stages
    """
    if kind == "custom_cnn":
        return tvs.CustomCNN(10)           # the custom CNN is always trained fully
    model = tvs.build_model(kind)          # ResNet-18 (random or ImageNet weights)
    if kind == "resnet18_pre" and strategy != "full":
        # name prefixes of the parameters that STAY trainable
        trainable = ("fc.",) if strategy == "linear_probe" else ("layer4", "fc.")
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(trainable)  # everything else is frozen
    return model


def make_optimizer(model, kind, strategy, args):
    """AdamW, using the same learning-rate convention as the first experiment.

    * new head                           -> learning rate lr
    * pretrained layers being fine-tuned -> lr / 10 (small, careful updates so
      we do not destroy what ImageNet training taught them)
    Frozen parameters are simply not given to the optimizer.
    """
    if kind != "resnet18_pre" or strategy == "full":
        # Custom CNN, ResNet scratch and full fine-tuning: exactly like experiment 1.
        return tvs.build_optimizer(kind, model, args.lr, args.wd)
    head = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    groups = [{"params": head, "lr": args.lr}]
    if strategy == "layer4":
        l4 = [p for n, p in model.named_parameters() if n.startswith("layer4")]
        groups.append({"params": l4, "lr": args.lr / 10})
    return torch.optim.AdamW(groups, weight_decay=args.wd)


def freeze_bn_if_frozen(model):
    """Put BatchNorm layers whose weights are frozen into eval mode.

    Subtle point: even with requires_grad=False, a BatchNorm layer in TRAIN mode
    still updates its running mean/variance from the new images.  For a truly
    frozen backbone we want those statistics to stay exactly as learned on
    ImageNet, so frozen BatchNorm layers are switched to eval mode.
    """
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def make_datasets(train_base, test_base, args, seed, n_train, img_size):
    """Build train / validation / test datasets at a chosen image size.

    Uses the same splitting logic as the first experiment (stratified, nested
    training subsets, fixed validation set), so results are comparable.
    """
    train_tf, eval_tf = tvs.make_transforms(img_size)
    val_idx, per_class = tvs.build_splits(train_base, args.pool, args.n_val, seed)
    tr_idx = tvs.subset_indices(per_class, n_train)
    test_idx = list(range(len(test_base)))[: args.n_test]
    return (tvs.SubsetDS(train_base, tr_idx, train_tf),   # training: WITH augmentation
            tvs.SubsetDS(train_base, val_idx, eval_tf),   # validation: no augmentation
            tvs.SubsetDS(test_base, test_idx, eval_tf))   # test: no augmentation


# ----------------------------------------------------------------------------
# Training (same recipe as transfer_vs_scratch.train_one, plus freezing,
# and it RETURNS the trained model so we can analyse it afterwards)
# ----------------------------------------------------------------------------
def train_model(kind, strategy, datasets, args, device, seed):
    """Train one model and return its test accuracy and the trained model.

    Same recipe as the first experiment: AdamW + OneCycle learning-rate schedule,
    16-bit mixed precision on the GPU, best epoch chosen on the VALIDATION set,
    test accuracy measured once at the end.
    """
    train_ds, val_ds, test_ds = datasets
    torch.manual_seed(seed)   # reproducible weight initialisation and shuffling
    np.random.seed(seed)
    model = make_model(kind, strategy).to(device)
    # Count only the weights that can actually change (frozen ones are excluded).
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss()
    opt = make_optimizer(model, kind, strategy, args)
    # OneCycleLR: learning rate rises to a peak then decays smoothly towards zero.
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups],
        epochs=args.epochs, steps_per_epoch=max(1, len(train_ds) // args.batch_size + 1))
    # GradScaler protects tiny gradients from rounding to zero in 16-bit maths.
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    mk = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                                        num_workers=args.workers, pin_memory=True)
    train_loader, val_loader, test_loader = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

    best_val, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()                # train mode: dropout on, BatchNorm uses batch statistics
        freeze_bn_if_frozen(model)   # ...except BatchNorm layers that belong to the frozen part
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)            # clear old gradients
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(x), y)          # forward pass + loss
            scaler.scale(loss).backward()              # backward pass (gradients)
            scaler.step(opt)                           # update the trainable weights
            scaler.update()
            sched.step()                               # move along the learning-rate schedule
        _, v_acc, _, _ = tvs.evaluate(model, val_loader, device, criterion)
        if v_acc > best_val:  # choose the best epoch on validation, never on test
            best_val = v_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)  # go back to the best epoch
    _, t_acc, _, _ = tvs.evaluate(model, test_loader, device, criterion)  # the single test measurement
    return {"test_acc": t_acc, "best_val_acc": best_val, "trainable": n_trainable, "model": model}


# ----------------------------------------------------------------------------
# Experiment 1: fine-tuning strategies
# ----------------------------------------------------------------------------
def exp_strategies(args, train_base, test_base, device):
    """Train every strategy at every training size and seed; plot accuracy vs size."""
    rows = []
    for seed in args.seeds:
        for n in args.sizes:
            ds = make_datasets(train_base, test_base, args, seed, n, args.img_size)
            for strat, (kind, rule) in STRATEGIES.items():
                t0 = time.time()
                r = train_model(kind, rule, ds, args, device, seed)
                print(f"[strategies] seed={seed} n={n:5d} {strat:13s} test_acc={r['test_acc']:.4f} "
                      f"trainable={r['trainable']:,} ({time.time() - t0:.0f}s)")
                rows.append({"seed": seed, "n_train": n, "strategy": strat,
                             "test_acc": r["test_acc"], "trainable_params": r["trainable"]})
                # Save after every run so partial results survive a crash or timeout.
                pd.DataFrame(rows).to_csv(os.path.join(args.out, "strategies.csv"), index=False)
    df = pd.DataFrame(rows)
    # Plot: mean accuracy over seeds, error bars = standard deviation.
    plt.figure(figsize=(7.5, 4.8))
    for strat in STRATEGIES:
        g = df[df.strategy == strat].groupby("n_train").test_acc.agg(["mean", "std"]).fillna(0)
        plt.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, marker="o", capsize=3,
                     label=STRAT_LABELS[strat])
    plt.xscale("log")
    plt.xlabel("Number of training images (log scale)")
    plt.ylabel("Test accuracy (%)")
    plt.title("How should we fine-tune? (ResNet-18)")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "strategies.png"), dpi=200)
    plt.close()
    print("\nStrategies - test accuracy (mean/std):\n",
          df.groupby(["strategy", "n_train"]).test_acc.agg(["mean", "std"]).round(4))


# ----------------------------------------------------------------------------
# Experiment 2: input resolution
# ----------------------------------------------------------------------------
def exp_resolution(args, train_base, test_base, device):
    """Train the custom CNN and the pretrained ResNet at several image sizes."""
    rows = []
    for seed in args.seeds[:2]:  # 2 seeds only: 128-pixel runs are slow
        for res in args.resolutions:
            for n in args.res_sizes:
                ds = make_datasets(train_base, test_base, args, seed, n, res)
                for kind in ["custom_cnn", "resnet18_pre"]:
                    t0 = time.time()
                    r = train_model(kind, "full", ds, args, device, seed)
                    print(f"[resolution] seed={seed} res={res:3d} n={n:5d} {kind:13s} "
                          f"test_acc={r['test_acc']:.4f} ({time.time() - t0:.0f}s)")
                    rows.append({"seed": seed, "resolution": res, "n_train": n, "model": kind,
                                 "test_acc": r["test_acc"]})
                    pd.DataFrame(rows).to_csv(os.path.join(args.out, "resolution.csv"), index=False)
    df = pd.DataFrame(rows)
    # One panel per training-set size, accuracy vs image size, one line per model.
    fig, axes = plt.subplots(1, len(args.res_sizes), figsize=(5.5 * len(args.res_sizes), 4.2), squeeze=False)
    for ax, n in zip(axes[0], args.res_sizes):
        for kind in ["custom_cnn", "resnet18_pre"]:
            g = df[(df.model == kind) & (df.n_train == n)].groupby("resolution").test_acc.agg(["mean", "std"]).fillna(0)
            ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"] * 100, marker="o", capsize=3,
                        label=tvs.LABELS[kind])
        ax.set_xscale("log", base=2)
        ax.set_xticks(args.resolutions, [str(r) for r in args.resolutions])
        ax.set(title=f"{n} training images", xlabel="Image size (pixels)", ylabel="Test accuracy (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "resolution.png"), dpi=200)
    plt.close()
    print("\nResolution - test accuracy (mean/std):\n",
          df.groupby(["model", "n_train", "resolution"]).test_acc.agg(["mean", "std"]).round(4))


# ----------------------------------------------------------------------------
# Experiment 3: features (t-SNE, silhouette) and Grad-CAM
# ----------------------------------------------------------------------------
@torch.no_grad()  # no gradients needed when we only read features
def extract_features(model, kind, xs, device, bs=256):
    """Return the feature vector each model computes just BEFORE its last layer.

    custom CNN : 256 numbers after global pooling
    ResNet-18  : 512 numbers after global pooling
    The final linear layer uses exactly these vectors to decide the class, so
    well-separated classes here = an easy job for the classifier.
    """
    model.eval()
    out = []
    for i in range(0, len(xs), bs):   # process in batches to save GPU memory
        x = xs[i:i + bs].to(device)
        if kind == "custom_cnn":
            f = model.pool(model.features(x))
        else:
            f = nn.Sequential(*list(model.children())[:-1])(x)  # everything except fc
        out.append(f.flatten(1).cpu())
    return torch.cat(out).numpy()


def grad_cam(model, layer, x, target, device):
    """Grad-CAM: highlight where the model looks to support class `target`.

    1. Run the image forward and remember the feature maps of `layer`.
    2. Back-propagate the score of the target class to get gradients on them.
    3. Weight each feature map by its average gradient, sum them, keep the
       positive part (ReLU).  Large values = regions that push towards `target`.
    The result is a coarse heatmap that we upsample to the image size.
    NOTE: the heatmap can only be as detailed as the feature map of `layer`.
    ResNet-18's layer4 is only 2x2 for a 64x64 input, so its maps are blocky.
    """
    store = {}  # holds the activations and their gradients

    def fwd_hook(_, __, output):
        store["act"] = output                                           # remember the feature maps
        output.register_hook(lambda g: store.__setitem__("grad", g))    # and capture their gradient later

    handle = layer.register_forward_hook(fwd_hook)
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = model(x.unsqueeze(0).to(device))   # add a batch dimension of 1
        out[0, target].backward()                # gradient of the target class score
    handle.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)              # importance of each feature map
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))     # weighted sum, positives only
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]  # upsample
    cam = cam / (cam.max() + 1e-8)               # scale to 0..1 for display
    return cam.detach().cpu().numpy()


def exp_features(args, train_base, test_base, device):
    """Train the three models once, then analyse the features they learned."""
    ds = make_datasets(train_base, test_base, args, seed=0, n_train=args.feat_n, img_size=args.img_size)
    test_ds = ds[2]
    kinds = tvs.MODELS
    models = {}
    for kind in kinds:
        r = train_model(kind, "full", ds, args, device, seed=0)
        models[kind] = r["model"]
        print(f"[features] trained {kind:17s} test_acc={r['test_acc']:.4f}")

    # --- t-SNE and silhouette on a random sample of test images -----------------
    rng = np.random.RandomState(0)
    idx = rng.choice(len(test_ds), min(args.n_tsne, len(test_ds)), replace=False)
    xs = torch.stack([test_ds[i][0] for i in idx])    # the chosen images as one tensor
    ys = np.array([test_ds[i][1] for i in idx])       # their true labels
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    sil_rows = []
    for ax, kind in zip(axes, kinds):
        feats = extract_features(models[kind], kind, xs, device)
        # Silhouette is computed on the ORIGINAL feature vectors, not on the 2-D
        # picture. Values near 0 mean overlapping classes; near 1 well separated.
        sil = float(silhouette_score(feats, ys))
        sil_rows.append({"model": kind, "silhouette": sil})
        print(f"[features] {kind:17s} silhouette={sil:.3f}")
        # t-SNE squashes the 256/512-D features to 2-D while keeping neighbours close.
        # It is a VISUAL tool: distances between clusters in the picture are not exact.
        emb = TSNE(n_components=2, perplexity=min(30, len(idx) - 2), init="pca",
                   random_state=0).fit_transform(feats)
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=ys, cmap="tab10", s=7)
        ax.set_title(f"{tvs.LABELS[kind]}\nsilhouette = {sil:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(c / 9), label=tvs.CLASSES[c])
               for c in range(10)]
    fig.legend(handles=handles, loc="lower center", ncol=10, fontsize=9)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(os.path.join(args.out, "tsne.png"), dpi=200)
    plt.close()
    pd.DataFrame(sil_rows).to_csv(os.path.join(args.out, "silhouette.csv"), index=False)

    # --- Grad-CAM on one test image of six classes --------------------------------
    test_targets = list(test_base.targets)[: len(test_ds)]
    show = [c for c in [0, 2, 3, 5, 7, 9] if c in test_targets]  # airplane, bird, cat, dog, horse, truck
    # Which layer's feature maps to use for each model (the last convolutional output).
    layers = {"custom_cnn": models["custom_cnn"].features[3][5],   # last ReLU before the final pooling
              "resnet18_scratch": models["resnet18_scratch"].layer4,
              "resnet18_pre": models["resnet18_pre"].layer4}
    mean = torch.tensor(tvs.MEAN).view(3, 1, 1)
    std = torch.tensor(tvs.STD).view(3, 1, 1)
    fig, axes = plt.subplots(1 + len(kinds), len(show), figsize=(2.4 * len(show), 2.4 * (1 + len(kinds))),
                             squeeze=False)
    for j, c in enumerate(show):
        i = test_targets.index(c)     # first test image of class c
        x, y = test_ds[i]
        img = (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()  # undo normalization for display
        axes[0, j].imshow(img)
        axes[0, j].set_title(tvs.CLASSES[y], fontsize=10)
        for r, kind in enumerate(kinds, start=1):
            cam = grad_cam(models[kind], layers[kind], x, y, device)
            axes[r, j].imshow(img)
            axes[r, j].imshow(cam, cmap="jet", alpha=0.5)   # heatmap drawn over the image
    for r, name in enumerate(["Image"] + [tvs.LABELS[k] for k in kinds]):
        axes[r, 0].set_ylabel(name, fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "gradcam.png"), dpi=200)
    plt.close()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    # ---- command-line options (all have defaults) ---------------------------
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="./data")              # CIFAR-10 download folder
    p.add_argument("--out", default="./results_ext")        # where results are saved
    p.add_argument("--only", default="all", choices=["all", "strategies", "resolution", "features"])
    p.add_argument("--img-size", type=int, default=64)      # default image size
    p.add_argument("--pool", type=int, default=5000)        # largest training subset
    p.add_argument("--n-val", type=int, default=1000)       # validation images
    p.add_argument("--n-test", type=int, default=10000)     # test images
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)        # peak learning rate
    p.add_argument("--wd", type=float, default=1e-2)        # weight decay
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sizes", type=int, nargs="+", default=[500, 1250, 2500, 5000])  # strategies experiment
    p.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--res-sizes", type=int, nargs="+", default=[500, 5000])
    p.add_argument("--feat-n", type=int, default=5000, help="training images for the features experiment")
    p.add_argument("--n-tsne", type=int, default=2000, help="test images used for t-SNE / silhouette")
    p.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    args = p.parse_args()
    if args.quick:
        # Tiny settings just to check the whole pipeline runs without errors.
        args.epochs, args.seeds, args.n_test = 2, [0], 2000
        args.sizes, args.res_sizes, args.feat_n, args.n_tsne = [100, 200], [100, 200], 200, 300

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    # download=True fetches CIFAR-10 the first time (needs internet).
    train_base = torchvision.datasets.CIFAR10(args.data, train=True, download=True)
    test_base = torchvision.datasets.CIFAR10(args.data, train=False, download=True)

    # Run the chosen experiment(s).
    if args.only in ("all", "strategies"):
        exp_strategies(args, train_base, test_base, device)
    if args.only in ("all", "resolution"):
        exp_resolution(args, train_base, test_base, device)
    if args.only in ("all", "features"):
        exp_features(args, train_base, test_base, device)


if __name__ == "__main__":
    main()


# ============================================================================
# DISCUSSION CHEAT SHEET (likely questions and honest short answers)
# ============================================================================
# Q: What is the difference between linear probe and fine-tuning?
#    Linear probe freezes the pretrained backbone and trains only the new last
#    layer (5,130 parameters). Fine-tuning also updates the backbone weights.
#
# Q: What did the strategies experiment show?
#    With 500 images, a frozen backbone already beats scratch by about 15 points
#    (57.5% vs 42.3%), but with 5,000 images it gives almost no gain (68.8% vs
#    68.4%). Fine-tuning only the last stage equals full fine-tuning at 500
#    images but is clearly worse at 5,000 (77.6% vs 83.2%). More data makes it
#    worthwhile to adapt more layers.
#
# Q: Why did the custom CNN beat the pretrained model at 32x32?
#    At the native size the pretrained network gets very small feature maps and
#    its ImageNet features, learned on large images, are mismatched. We did not
#    test the exact cause, so say it is a plausible explanation, not a proven one.
#
# Q: Why does the custom CNN get WORSE at higher resolution?
#    Upsampling adds no new information, and our fixed-depth CNN's filters then
#    cover a smaller part of the object. This is a hypothesis we did not test.
#
# Q: Why are the silhouette scores so low, and what do they tell us?
#    All three are near 0.1, so classes overlap heavily in feature space. The
#    custom CNN scored highest, so silhouette does NOT show pretrained features
#    are better. The t-SNE picture looks cleaner for the pretrained model, but
#    t-SNE is a visual impression only.
#
# Q: Why are the ResNet Grad-CAM maps blocky?
#    ResNet-18 downsamples by 32, so a 64x64 input gives a 2x2 feature map at
#    layer4. A heatmap cannot be more detailed than that. We therefore draw no
#    conclusion from them.
#
# Q: Why freeze BatchNorm layers in the frozen parts?
#    Otherwise their running statistics would still change when training on
#    the new data, so the backbone would not really be frozen.
#
# Q: What are the limitations?
#    One dataset (CIFAR-10), one pretrained model (ResNet-18), 20 epochs, no
#    per-model hyperparameter tuning, and training sets of at most 5,000 images.
