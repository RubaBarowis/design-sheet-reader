"""
Train + evaluate the Idea 2 CNN on MNIST.

    python train_digits.py --epochs 4

Outputs:
    models/digit_cnn.pt                 trained weights
    results/digits_training_curve.png   loss / accuracy per epoch
    results/digits_confusion_matrix.png confusion matrix on the 10,000 test images
    results/digits_examples.png         test samples with predictions
    results/digits_metrics.json         final numbers
"""
import argparse
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.digits import DigitCNN, load_mnist, MODEL_PATH, ROOT

torch.manual_seed(0)
np.random.seed(0)


def augment(x):
    """Random small rotation / scale / shift so the model copes with real
    handwriting that is never perfectly upright or centred like MNIST."""
    n = x.size(0)
    ang = (torch.rand(n) - 0.5) * 2 * math.radians(12)
    sc = 1 + (torch.rand(n) - 0.5) * 0.25
    tx, ty = (torch.rand(n) - 0.5) * 0.2, (torch.rand(n) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1),
                         torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="border")


def to_tensor(images):
    x = torch.from_numpy(images).float().div(255.0).unsqueeze(1)
    return (x - 0.1307) / 0.3081


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "mnist"))
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 2)

    xtr, ytr = load_mnist(args.data, "train")
    xte, yte = load_mnist(args.data, "test")
    print(f"train {xtr.shape}  test {xte.shape}")
    Xtr, Ytr = to_tensor(xtr), torch.from_numpy(ytr.astype(np.int64))
    Xte, Yte = to_tensor(xte), torch.from_numpy(yte.astype(np.int64))

    model = DigitCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-3, total_steps=args.epochs * math.ceil(len(Xtr) / args.batch))
    hist = {"train_loss": [], "train_acc": [], "test_acc": []}

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot_loss = correct = 0
        t0 = time.time()
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            xb, yb = augment(Xtr[idx]), Ytr[idx]
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
        test_acc, _ = evaluate(model, Xte, Yte)
        hist["train_loss"].append(tot_loss / len(Xtr))
        hist["train_acc"].append(correct / len(Xtr))
        hist["test_acc"].append(test_acc)
        print(f"epoch {ep + 1}: loss {hist['train_loss'][-1]:.4f} "
              f"train acc {hist['train_acc'][-1]:.4f} test acc {test_acc:.4f} "
              f"({time.time() - t0:.0f}s)")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    test_acc, preds = evaluate(model, Xte, Yte)
    report(hist, yte, preds.numpy(), xte, test_acc)


@torch.no_grad()
def evaluate(model, X, Y):
    model.eval()
    preds = torch.cat([model(X[i:i + 1000]).argmax(1) for i in range(0, len(X), 1000)])
    return (preds == Y).float().mean().item(), preds


def report(hist, y, p, images, acc):
    out = os.path.join(ROOT, "results")
    os.makedirs(out, exist_ok=True)
    ep = range(1, len(hist["train_loss"]) + 1)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, hist["train_loss"], "o-", color="#2a6f97")
    ax[0].set(title="Training loss", xlabel="epoch")
    ax[1].plot(ep, hist["train_acc"], "o-", label="train (augmented)", color="#2a6f97")
    ax[1].plot(ep, hist["test_acc"], "o-", label="test", color="#c8553d")
    ax[1].set(title="Accuracy", xlabel="epoch")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "digits_training_curve.png"), dpi=150)

    cm = np.zeros((10, 10), int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    fig, a = plt.subplots(figsize=(5.5, 5))
    a.imshow(np.log1p(cm), cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                       color="white" if i == j else "black")
    a.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true",
          title=f"MNIST test confusion matrix (acc {acc * 100:.2f}%)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "digits_confusion_matrix.png"), dpi=150)

    wrong = np.nonzero(y != p)[0][:8]
    right = np.nonzero(y == p)[0][:8]
    fig, axs = plt.subplots(2, 8, figsize=(10, 3))
    for row, ids, name in [(0, right, "correct"), (1, wrong, "mistakes")]:
        for k, i in enumerate(ids):
            axs[row, k].imshow(images[i], cmap="gray")
            axs[row, k].set_title(f"true {y[i]} / pred {p[i]}", fontsize=7,
                                  color="green" if row == 0 else "red")
        for a in axs[row]:
            a.axis("off")
        axs[row, 0].text(-12, 14, name, rotation=90, va="center")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "digits_examples.png"), dpi=150)

    per_class = {str(c): round(cm[c, c] / cm[c].sum(), 4) for c in range(10)}
    json.dump({"test_accuracy": round(acc, 4), "test_errors": int((y != p).sum()),
               "test_images": int(len(y)), "per_class_accuracy": per_class,
               "epochs": len(hist["test_acc"]), "history": hist},
              open(os.path.join(out, "digits_metrics.json"), "w"), indent=2)
    print("saved results to", out)


if __name__ == "__main__":
    main()
