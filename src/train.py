"""
Benchmark d'architectures + transfer learning sur le dataset NBA (reconnaissance de joueurs).

Contexte (cf. EDA) : 5 images max par joueur -> après split 3 train / 1 val / 1 test par classe.
C'est un problème "few-shot" : on compare donc plusieurs stratégies.

  Expérience              | Stratégie
  ------------------------|----------------------------------------------------------------
  cnn_scratch             | Petit CNN entraîné from scratch (baseline : montre l'overfitting)
  resnet18_frozen         | ResNet18 ImageNet, backbone gelé, seule la tête est entraînée
  resnet18_finetune       | ResNet18 ImageNet, fine-tuning complet (LR différenciés)
  efficientnet_b0_frozen  | EfficientNet-B0 ImageNet, backbone gelé
  efficientnet_b0_finetune| EfficientNet-B0 ImageNet, fine-tuning complet
  mobilenet_v3_finetune   | MobileNetV3-Large ImageNet, fine-tuning complet (modèle léger)
  resnet50_ncm            | Embeddings ResNet50 ImageNet + plus proche centroïde (0 entraînement)
  facenet_ncm             | Embeddings FaceNet (VGGFace2) + plus proche centroïde (optionnel,
                          | nécessite `pip install facenet-pytorch`)

Tout est loggué dans TensorBoard (runs/02_benchmark/<expérience>) :
  - Scalars : Loss/train, Loss/val, Acc/train, Acc/val_top1, Acc/val_top5, LR, temps/epoch
  - Test final (meilleur checkpoint selon val) : top1 / top5 + matrice de confusion
  - HParams : tableau comparatif de toutes les expériences
  - Benchmark/summary : graphique en barres + tableau récapitulatif

Usage :
    python src/train.py                                   # toutes les expériences
    python src/train.py --models resnet18_frozen resnet18_finetune --epochs 20
    python src/train.py --quick                           # test rapide (2 epochs)
    tensorboard --logdir runs
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import models, transforms

DATASET_DIR = Path("nba_player_images/dataset")
SPLITS_CSV = Path("data/processed/splits.csv")
META_JSON = Path("data/processed/preprocessing_meta.json")
TB_ROOT = Path("runs/02_benchmark")
OUT_DIR = Path("reports/benchmark")
CKPT_DIR = Path("checkpoints")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ALL_EXPERIMENTS = [
    "cnn_scratch",
    "resnet18_frozen",
    "resnet18_finetune",
    "efficientnet_b0_frozen",
    "efficientnet_b0_finetune",
    "mobilenet_v3_finetune",
    "resnet50_ncm",
    "facenet_ncm",
]


# --------------------------------------------------------------------------- data
class PlayerDataset(Dataset):
    """Images préchargées en mémoire (petit dataset) -> évite de relire le disque à chaque epoch."""

    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def load_split(df: pd.DataFrame, split: str, preload_size: int):
    sub = df[df["split"] == split]
    images = []
    for rel in sub["rel_path"]:
        with Image.open(DATASET_DIR / Path(rel.replace("\\", "/"))) as img:
            images.append(img.convert("RGB").resize((preload_size, preload_size), Image.BILINEAR))
    return images, sub["label"].astype(int).tolist()


def build_transforms(image_size: int, mean, std, augment: bool):
    norm = transforms.Normalize(mean, std)
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        norm,
    ])


# --------------------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """Baseline from scratch : 4 blocs conv-BN-ReLU-pool + GAP + dropout."""

    def __init__(self, num_classes: int):
        super().__init__()
        chans = [3, 32, 64, 128, 256]
        layers = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(chans[-1], num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_classifier(exp: str, num_classes: int):
    """Retourne (modèle, paramètres de la tête, paramètres du backbone, backbone_gelé)."""
    if exp == "cnn_scratch":
        m = SmallCNN(num_classes)
        return m, list(m.parameters()), [], False

    arch, mode = exp.rsplit("_", 1)
    frozen = mode == "frozen"
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
        head = m.fc
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        head = m.classifier
    elif arch == "mobilenet_v3":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        head = m.classifier
    else:
        raise ValueError(f"Expérience inconnue : {exp}")

    head_params = list(head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in m.parameters() if id(p) not in head_ids]
    if frozen:
        for p in backbone_params:
            p.requires_grad = False
    return m, head_params, backbone_params, frozen


# --------------------------------------------------------------------------- metrics
def topk_correct(logits, targets, k):
    k = min(k, logits.shape[1])
    topk = logits.topk(k, dim=1).indices
    return (topk == targets.unsqueeze(1)).any(dim=1).sum().item()


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    tot, loss_sum, c1, c5 = 0, 0.0, 0, 0
    preds, targets = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * y.size(0)
        c1 += topk_correct(logits, y, 1)
        c5 += topk_correct(logits, y, 5)
        tot += y.size(0)
        preds.append(logits.argmax(1).cpu())
        targets.append(y.cpu())
    return {
        "loss": loss_sum / tot if criterion is not None else float("nan"),
        "top1": c1 / tot,
        "top5": c5 / tot,
        "preds": torch.cat(preds).numpy(),
        "targets": torch.cat(targets).numpy(),
    }


def confusion_figure(targets, preds, num_classes, title):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------- runs
def run_classifier(exp, data, num_classes, args, device, train_mean, train_std):
    # Normalisation : stats du train pour le modèle from scratch, ImageNet pour les modèles
    # pré-entraînés (leurs poids ont appris sur des entrées normalisées ainsi).
    mean, std = (train_mean, train_std) if exp == "cnn_scratch" else (IMAGENET_MEAN, IMAGENET_STD)
    t_train = build_transforms(args.image_size, mean, std, augment=not args.no_augment)
    t_eval = build_transforms(args.image_size, mean, std, augment=False)

    loaders = {
        "train": DataLoader(PlayerDataset(*data["train"], t_train), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.workers),
        "train_eval": DataLoader(PlayerDataset(*data["train"], t_eval), batch_size=args.batch_size,
                                 num_workers=args.workers),
        "val": DataLoader(PlayerDataset(*data["val"], t_eval), batch_size=args.batch_size,
                          num_workers=args.workers),
        "test": DataLoader(PlayerDataset(*data["test"], t_eval), batch_size=args.batch_size,
                           num_workers=args.workers),
    }

    model, head_params, backbone_params, frozen = build_classifier(exp, num_classes)
    model.to(device)
    total_p, trainable_p = count_params(model)

    if exp == "cnn_scratch":
        param_groups = [{"params": head_params, "lr": args.lr_scratch}]
    elif frozen:
        param_groups = [{"params": head_params, "lr": args.lr_head}]
    else:
        # LR différenciés : on bouge peu le backbone pré-entraîné, beaucoup la tête neuve.
        param_groups = [{"params": backbone_params, "lr": args.lr_backbone},
                        {"params": head_params, "lr": args.lr_head}]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    writer = SummaryWriter(log_dir=str(TB_ROOT / exp))
    writer.add_text("Config", f"exp={exp} | params total={total_p:,} | entraînables={trainable_p:,} | "
                              f"norm mean={mean} std={std} | augment={not args.no_augment}", 0)

    best = {"val_top1": -1.0, "epoch": -1, "state": None}
    bad_epochs = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if frozen:  # garder les BatchNorm du backbone gelé en mode eval (stats ImageNet)
            for mod in model.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        ep_start = time.time()
        loss_sum, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
            n += y.size(0)
        scheduler.step()

        train_eval = evaluate(model, loaders["train_eval"], device, criterion)
        val = evaluate(model, loaders["val"], device, criterion)
        ep_time = time.time() - ep_start

        writer.add_scalar("Loss/train", loss_sum / n, epoch)
        writer.add_scalar("Loss/val", val["loss"], epoch)
        writer.add_scalar("Acc/train_top1", train_eval["top1"], epoch)
        writer.add_scalar("Acc/val_top1", val["top1"], epoch)
        writer.add_scalar("Acc/val_top5", val["top5"], epoch)
        writer.add_scalar("Gap/train_minus_val_top1", train_eval["top1"] - val["top1"], epoch)
        writer.add_scalar("LR/head", optimizer.param_groups[-1]["lr"], epoch)
        writer.add_scalar("Time/epoch_seconds", ep_time, epoch)
        print(f"  [{exp}] epoch {epoch:3d}/{args.epochs} | loss {loss_sum / n:.3f} | "
              f"train {train_eval['top1']:.3f} | val top1 {val['top1']:.3f} top5 {val['top5']:.3f} | {ep_time:.1f}s")

        if val["top1"] > best["val_top1"]:
            best = {"val_top1": val["top1"], "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  [{exp}] early stopping (pas d'amélioration depuis {args.patience} epochs)")
                break

    train_time = time.time() - t0
    model.load_state_dict(best["state"])
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], CKPT_DIR / f"{exp}.pt")

    val = evaluate(model, loaders["val"], device)
    test = evaluate(model, loaders["test"], device)
    writer.add_figure("Test/confusion_matrix",
                      confusion_figure(test["targets"], test["preds"], num_classes,
                                       f"{exp} - test top1={test['top1']:.2f}"), 0)
    result = {
        "experiment": exp, "strategy": "frozen" if frozen else ("scratch" if exp == "cnn_scratch" else "finetune"),
        "best_epoch": best["epoch"], "val_top1": val["top1"], "val_top5": val["top5"],
        "test_top1": test["top1"], "test_top5": test["top5"],
        "params_total": total_p, "params_trainable": trainable_p, "train_time_s": round(train_time, 1),
    }
    writer.add_hparams(
        {"experiment": exp, "strategy": result["strategy"], "epochs": args.epochs,
         "lr_head": args.lr_head, "lr_backbone": args.lr_backbone},
        {"hparam/val_top1": val["top1"], "hparam/test_top1": test["top1"], "hparam/test_top5": test["top5"]},
        run_name=".",
    )
    writer.close()
    return result


@torch.no_grad()
def extract_embeddings(backbone, images, transform, device, batch_size):
    backbone.eval()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        x = torch.stack([transform(img) for img in batch]).to(device)
        # TTA : moyenne des embeddings image + image retournée
        f = backbone(x) + backbone(torch.flip(x, dims=[3]))
        feats.append(F.normalize(f, dim=1).cpu())
    return torch.cat(feats)


def run_ncm(exp, data, num_classes, args, device):
    """Nearest Class Mean : moyenne des embeddings train par classe, prédiction par similarité cosinus."""
    if exp == "resnet50_ncm":
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        backbone.fc = nn.Identity()
        transform = build_transforms(args.image_size, IMAGENET_MEAN, IMAGENET_STD, augment=False)
    elif exp == "facenet_ncm":
        try:
            from facenet_pytorch import InceptionResnetV1
        except ImportError:
            print("  [facenet_ncm] ignoré : `pip install facenet-pytorch` pour l'activer.")
            return None
        backbone = InceptionResnetV1(pretrained="vggface2")
        transform = build_transforms(160, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], augment=False)
    else:
        raise ValueError(exp)
    backbone.to(device)

    t0 = time.time()
    emb = {s: extract_embeddings(backbone, data[s][0], transform, device, args.batch_size)
           for s in ("train", "val", "test")}
    labels = {s: torch.tensor(data[s][1]) for s in ("train", "val", "test")}
    centroids = torch.zeros(num_classes, emb["train"].shape[1])
    centroids.index_add_(0, labels["train"], emb["train"])
    centroids = F.normalize(centroids, dim=1)

    writer = SummaryWriter(log_dir=str(TB_ROOT / exp))
    scores = {}
    for s in ("val", "test"):
        logits = emb[s] @ centroids.T
        scores[s] = {"top1": topk_correct(logits, labels[s], 1) / len(labels[s]),
                     "top5": topk_correct(logits, labels[s], 5) / len(labels[s]),
                     "preds": logits.argmax(1).numpy(), "targets": labels[s].numpy()}
    writer.add_figure("Test/confusion_matrix",
                      confusion_figure(scores["test"]["targets"], scores["test"]["preds"], num_classes,
                                       f"{exp} - test top1={scores['test']['top1']:.2f}"), 0)
    # Projecteur TensorBoard : visualiser l'espace des embeddings (onglet PROJECTOR)
    all_emb = torch.cat([emb["train"], emb["val"], emb["test"]])
    meta = ([f"{c}|train" for c in data["train_names"]] + [f"{c}|val" for c in data["val_names"]]
            + [f"{c}|test" for c in data["test_names"]])
    writer.add_embedding(all_emb, metadata=meta, tag=f"{exp}_embeddings")
    total_p, _ = count_params(backbone)
    result = {
        "experiment": exp, "strategy": "embeddings+NCM", "best_epoch": 0,
        "val_top1": scores["val"]["top1"], "val_top5": scores["val"]["top5"],
        "test_top1": scores["test"]["top1"], "test_top5": scores["test"]["top5"],
        "params_total": total_p, "params_trainable": 0, "train_time_s": round(time.time() - t0, 1),
    }
    writer.add_hparams({"experiment": exp, "strategy": result["strategy"]},
                       {"hparam/val_top1": result["val_top1"], "hparam/test_top1": result["test_top1"],
                        "hparam/test_top5": result["test_top5"]}, run_name=".")
    writer.close()
    print(f"  [{exp}] val top1 {result['val_top1']:.3f} | test top1 {result['test_top1']:.3f} "
          f"top5 {result['test_top5']:.3f}")
    return result


def log_summary(results):
    df = pd.DataFrame(results).sort_values("test_top1", ascending=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "benchmark_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["test_top1"], 0.4, label="Test top-1")
    ax.bar(x + 0.2, df["test_top5"], 0.4, label="Test top-5")
    ax.set_xticks(x)
    ax.set_xticklabels(df["experiment"], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Benchmark des architectures (test, meilleur checkpoint val)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "benchmark_results.png", dpi=150)

    writer = SummaryWriter(log_dir=str(TB_ROOT / "_summary"))
    writer.add_figure("Benchmark/test_accuracy", fig, 0)
    writer.add_text("Benchmark/table", df.to_markdown(index=False) if _has_tabulate() else
                    "```\n" + df.to_string(index=False) + "\n```", 0)
    writer.close()
    print("\n=== RÉSULTATS DU BENCHMARK ===")
    print(df.to_string(index=False))
    print(f"\n-> {OUT_DIR / 'benchmark_results.csv'} et {OUT_DIR / 'benchmark_results.png'}")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    p = argparse.ArgumentParser(description="Benchmark d'architectures (NBA players)")
    p.add_argument("--models", nargs="+", default=ALL_EXPERIMENTS, choices=ALL_EXPERIMENTS)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8, help="Early stopping sur val top-1")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-scratch", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--no-augment", action="store_true", help="Désactiver l'augmentation (pour ablation)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="2 epochs, pour vérifier que tout tourne")
    args = p.parse_args()
    if args.quick:
        args.epochs, args.patience = 2, 2

    if not SPLITS_CSV.exists():
        raise FileNotFoundError("Lancez d'abord : python src/preprocess.py")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    df = pd.read_csv(SPLITS_CSV)
    num_classes = df["label"].nunique()
    preload = int(args.image_size * 256 / 224)
    data = {}
    for s in ("train", "val", "test"):
        data[s] = load_split(df, s, preload)
        data[f"{s}_names"] = df[df["split"] == s]["class"].tolist()
    print(f"{num_classes} classes | train {len(data['train'][0])} | val {len(data['val'][0])} | "
          f"test {len(data['test'][0])}")

    results = []
    for exp in args.models:
        print(f"\n>>> {exp}")
        torch.manual_seed(args.seed)
        if exp.endswith("_ncm"):
            r = run_ncm(exp, data, num_classes, args, device)
        else:
            r = run_classifier(exp, data, num_classes, args, device,
                               meta["train_rgb_mean"], meta["train_rgb_std"])
        if r is not None:
            results.append(r)

    if results:
        log_summary(results)
    print(f"\nVisualiser : tensorboard --logdir runs  (puis http://localhost:6006)")


if __name__ == "__main__":
    main()
