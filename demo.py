"""
Live demo: the pretrained ResNet-18 classifying images, shown as a video
========================================================================

WHAT THIS DOES
    1. Trains the pretrained ResNet-18 (ImageNet weights, fine-tuned) on 5,000
       CIFAR-10 images, exactly like the main experiment (about 1 to 2 minutes
       on a Kaggle GPU).  The weights are saved to demo_model.pt, so the next
       run skips training.
    2. SLIDESHOW VIDEO: shows test images (mostly vehicles: automobile, truck,
       airplane, ship, plus a few animals) one by one.  For each image the video
       first says "Analyzing...", then shows the model's prediction, its
       confidence, the top-3 classes and the true label.  Correct = green,
       wrong = red.  Saved as demo_out/demo.mp4 and demo_out/demo.gif.
    3. OPTIONAL CLIP MODE (--video my_clip.mp4): runs the model on every frame of
       a video you give it (for example cars driving by) and writes a copy with
       the prediction written on each frame.

IMPORTANT LIMITATION (say this in the demo)
    Our model is an IMAGE CLASSIFIER: one image in, ONE label out.  It does not
    find or track objects, so it cannot say "there is a car on the left".  In
    clip mode it classifies the CENTRE SQUARE of each frame (drawn as a white
    box), so it works best when one vehicle fills most of that square.  A real
    driving scene with many objects needs an object detector such as YOLO.

USAGE (same folder as transfer_vs_scratch.py and extension_experiments.py)
    python demo.py --quick                      # tiny smoke test
    python demo.py                              # train + slideshow video
    python demo.py --video my_clip.mp4          # also process a clip
    python demo.py --img-size 128 --epochs 20   # slower, more accurate (about 90%)

OUTPUTS (in --out, default ./demo_out)
    demo.mp4, demo.gif       the slideshow video
    clip_predictions.mp4     only if --video is given
"""

import argparse
import os
from collections import deque
from types import SimpleNamespace

import matplotlib
import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont

import extension_experiments as ext   # reuse the training function and data helpers
import transfer_vs_scratch as tvs     # CLASSES, transforms, model builder

CANVAS_W, CANVAS_H = 960, 540  # size of each slideshow frame


def load_font(size, bold=False):
    """DejaVu Sans ships with matplotlib, so it exists on every machine that runs this."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), size)


# ----------------------------------------------------------------------------
# Model: train once, then reuse
# ----------------------------------------------------------------------------
def get_model(args, device, train_base, test_base):
    """Load saved weights if they exist, otherwise train the pretrained ResNet-18."""
    if os.path.exists(args.weights):
        model = tvs.build_model("resnet18_pre")        # same architecture ...
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))  # ... with our trained weights
        print("Loaded", args.weights)
        return model.to(device).eval()
    # Settings the training function from extension_experiments.py expects.
    ns = SimpleNamespace(lr=1e-3, wd=1e-2, epochs=args.epochs, batch_size=64, workers=2,
                         pool=5000, n_val=1000, n_test=2000 if args.quick else 10000)
    n_train = 200 if args.quick else 5000
    ds = ext.make_datasets(train_base, test_base, ns, seed=args.seed, n_train=n_train, img_size=args.img_size)
    r = ext.train_model("resnet18_pre", "full", ds, ns, device, args.seed)
    print(f"Trained pretrained ResNet-18: test accuracy = {r['test_acc'] * 100:.1f}%")
    torch.save(r["model"].state_dict(), args.weights)
    return r["model"].eval()


@torch.no_grad()
def predict(model, pil_images, tf, device):
    """Class probabilities for a list of PIL images (softmax turns scores into probabilities)."""
    x = torch.stack([tf(im) for im in pil_images]).to(device)
    return torch.softmax(model(x), dim=1).cpu().numpy()


# ----------------------------------------------------------------------------
# Slideshow video
# ----------------------------------------------------------------------------
def draw_card(img, probs, true_label, ready):
    """One frame: the image on the left, the model's answer on the right."""
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (15, 20, 28))
    d = ImageDraw.Draw(canvas)
    d.text((30, 12), "ResNet-18 (pretrained on ImageNet, fine-tuned on 5,000 CIFAR-10 images)",
           font=load_font(24), fill=(200, 205, 215))
    canvas.paste(img.resize((470, 470), Image.BICUBIC), (30, 52))   # enlarge the 32x32 image
    x0 = 530
    if not ready:
        d.text((x0, 220), "Analyzing...", font=load_font(52, True), fill=(240, 200, 90))
        return canvas
    order = np.argsort(probs)[::-1]               # classes from most to least likely
    pred = int(order[0])
    ok = pred == true_label
    color = (90, 220, 130) if ok else (255, 100, 90)
    d.text((x0, 70), "Prediction", font=load_font(26), fill=(160, 165, 175))
    d.text((x0, 104), tvs.CLASSES[pred], font=load_font(62, True), fill=color)
    d.text((x0, 190), f"Confidence: {probs[pred] * 100:.1f}%", font=load_font(32), fill=(235, 235, 235))
    d.text((x0, 240), f"True: {tvs.CLASSES[true_label]} ({'correct' if ok else 'wrong'})",
           font=load_font(28), fill=color)
    d.text((x0, 308), "Top 3", font=load_font(24), fill=(160, 165, 175))
    for row, k in enumerate(order[:3]):          # one bar per top-3 class
        y = 344 + row * 56
        d.text((x0, y), tvs.CLASSES[int(k)], font=load_font(26), fill=(235, 235, 235))
        d.rectangle([x0 + 160, y + 6, x0 + 160 + int(170 * probs[k]), y + 30], fill=color if row == 0 else (100, 110, 130))
        d.text((x0 + 345, y), f"{probs[k] * 100:.0f}%", font=load_font(24), fill=(200, 205, 215))
    return canvas


def summary_card(correct, total):
    """Last frame: how many of the shown images were classified correctly."""
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (15, 20, 28))
    d = ImageDraw.Draw(canvas)
    d.text((60, 170), f"{correct} of {total} correct", font=load_font(80, True), fill=(90, 220, 130))
    d.text((60, 300), "on this random sample of CIFAR-10 test images", font=load_font(32), fill=(220, 225, 235))
    d.text((60, 360), "(one image in, one label out: not an object detector)", font=load_font(28), fill=(160, 165, 175))
    return canvas


def make_slideshow(model, test_base, tf, args, device):
    rng = np.random.RandomState(args.seed + 1)
    targets = np.array(test_base.targets)
    chosen = []
    for c in [1, 9, 0, 8]:   # automobile, truck, airplane, ship: the "vehicles"
        chosen += list(rng.choice(np.where(targets == c)[0], args.per_class, replace=False))
    for c in [3, 5, 7]:      # a few animals (cat, dog, horse) for variety
        chosen += list(rng.choice(np.where(targets == c)[0], 2, replace=False))
    rng.shuffle(chosen)
    images = [test_base[int(i)][0] for i in chosen]
    labels = [int(targets[i]) for i in chosen]
    probs = predict(model, images, tf, device)

    frames = []   # (PIL frame, how many video frames to hold it, gif duration in ms)
    correct = 0
    for img, y, p in zip(images, labels, probs):
        correct += int(p.argmax()) == y
        frames.append((draw_card(img, p, y, ready=False), max(1, int(0.5 * args.fps)), 500))
        frames.append((draw_card(img, p, y, ready=True), max(1, int(1.0 * args.fps)), 1000))
    frames.append((summary_card(correct, len(images)), 2 * args.fps, 2500))
    print(f"Slideshow: {correct} of {len(images)} correct")

    # Animated GIF (always works, half size to keep it small).
    small = [f.resize((CANVAS_W // 2, CANVAS_H // 2), Image.LANCZOS) for f, _, _ in frames]
    gif_path = os.path.join(args.out, "demo.gif")
    small[0].save(gif_path, save_all=True, append_images=small[1:], duration=[d for _, _, d in frames], loop=0)
    print("Saved", gif_path)

    # MP4 video (needs OpenCV, which Kaggle and Colab have).
    try:
        import cv2
    except ImportError:
        print("OpenCV not installed: skipped demo.mp4 (the GIF was saved).")
        return
    mp4_path = os.path.join(args.out, "demo.mp4")
    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (CANVAS_W, CANVAS_H))
    for frame, n, _ in frames:
        arr = np.array(frame)[:, :, ::-1]   # RGB -> BGR, the order OpenCV expects
        for _ in range(n):
            writer.write(arr)
    writer.release()
    print("Saved", mp4_path)


# ----------------------------------------------------------------------------
# Clip mode: classify every frame of your own video
# ----------------------------------------------------------------------------
def process_video(model, path, tf, args, device):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = os.path.join(args.out, "clip_predictions.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    recent = deque(maxlen=args.smooth)   # last few predictions, averaged to stop the label flickering
    counts = np.zeros(10, dtype=int)
    n = 0
    while n < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = min(h, w)                                    # the model sees the centre SQUARE only
        y0, x0 = (h - s) // 2, (w - s) // 2
        square = np.ascontiguousarray(frame[y0:y0 + s, x0:x0 + s, ::-1])   # crop, BGR -> RGB
        recent.append(predict(model, [Image.fromarray(square)], tf, device)[0])
        avg = np.mean(recent, axis=0)
        k = int(avg.argmax())
        counts[k] += 1
        text = f"{tvs.CLASSES[k]}  {avg[k] * 100:.0f}%"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        cv2.rectangle(frame, (x0, y0), (x0 + s - 1, y0 + s - 1), (255, 255, 255), 2)   # what the model sees
        cv2.rectangle(frame, (0, 0), (tw + 20, 60), (0, 0, 0), -1)
        cv2.putText(frame, text, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()
    print(f"Clip: {n} frames processed. Saved {out_path}")
    for k in np.argsort(counts)[::-1][:3]:
        print(f"   predicted '{tvs.CLASSES[int(k)]}' in {counts[k] / max(n, 1) * 100:.0f}% of frames")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./demo_out")
    p.add_argument("--weights", default="demo_model.pt")
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-class", type=int, default=8, help="images per vehicle class in the slideshow")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--video", default=None, help="optional: path of your own clip to classify")
    p.add_argument("--max-frames", type=int, default=900)
    p.add_argument("--smooth", type=int, default=5, help="frames averaged to steady the label")
    p.add_argument("--quick", action="store_true", help="tiny smoke test")
    args = p.parse_args()
    if args.quick:
        args.epochs, args.per_class = 1, 2

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_base = torchvision.datasets.CIFAR10(args.data, train=True, download=True)
    test_base = torchvision.datasets.CIFAR10(args.data, train=False, download=True)
    model = get_model(args, device, train_base, test_base)
    tf = tvs.make_transforms(args.img_size)[1]   # evaluation transform: resize + normalize, no augmentation
    make_slideshow(model, test_base, tf, args, device)
    if args.video:
        process_video(model, args.video, tf, args, device)


if __name__ == "__main__":
    main()
