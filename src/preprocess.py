"""
Pipeline de preprocessing propre & reproductible :
1. Nettoyage des défauts identifiés lors de l'EDA :
   - Suppression des doublons exacts inter-classes (labels contradictoires / erreurs de scraping)
   - Déduplication intra-classe (évite le data leakage entre train / val / test)
   - Filtrage des classes exploitables (>= 5 images propres pour un split stratifié 3 / 1 / 1)
2. Split stratifié strict Train / Val / Test (60% / 20% / 20%) + vérification anti-leakage (MD5)
3. Calcul de la normalisation (mean/std RGB) UNIQUEMENT sur le Train set (et comparaison ImageNet)
4. Prévisualisation du pipeline de Data Augmentation (sauvegardée en PNG et logguée dans TensorBoard)
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

DATASET_DIR = Path("nba_player_images/dataset")
INVENTORY_CSV = Path("reports/eda/dataset_inventory.csv")
OUT_DATA_DIR = Path("data/processed")
OUT_REPORT_DIR = Path("reports/preprocessing")
TB_DIR = Path("runs/01_preprocessing")


def compute_train_mean_std(df_train: pd.DataFrame, image_size: int = 224):
    """Calcule mean et std RGB (échelle [0, 1]) uniquement sur le split train."""
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for rel_path in df_train["rel_path"]:
        with Image.open(DATASET_DIR / rel_path) as img:
            rgb = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float64) / 255.0
            channel_sum += arr.sum(axis=(0, 1))
            channel_sq_sum += (arr ** 2).sum(axis=(0, 1))
            total_pixels += arr.shape[0] * arr.shape[1]

    mean = channel_sum / total_pixels
    std = np.sqrt(np.maximum(channel_sq_sum / total_pixels - mean ** 2, 1e-12))
    return [round(float(x), 4) for x in mean], [round(float(x), 4) for x in std]


def save_augmentation_preview(df_train: pd.DataFrame, writer: SummaryWriter):
    """Génère une planche comparant des images originales vs augmentées."""
    try:
        from torchvision import transforms
    except ImportError:
        print("[INFO] torchvision non installé : aperçu des augmentations ignoré pour le moment.")
        return

    aug = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
    ])

    sample_rows = df_train.sample(n=min(4, len(df_train)), random_state=42)
    n_rows = len(sample_rows)
    n_augs = 4
    fig, axes = plt.subplots(n_rows, n_augs + 1, figsize=(14, 3.0 * n_rows))
    axes = np.atleast_2d(axes)

    for r, (_, row) in enumerate(sample_rows.iterrows()):
        img = Image.open(DATASET_DIR / row["rel_path"]).convert("RGB")
        axes[r, 0].imshow(img.resize((224, 224)))
        axes[r, 0].set_title(f"Original\n{row['class']}", fontsize=9, fontweight="bold")
        axes[r, 0].axis("off")

        for c in range(1, n_augs + 1):
            aug_img = aug(img)
            axes[r, c].imshow(aug_img)
            axes[r, c].set_title(f"Aug #{c}", fontsize=9)
            axes[r, c].axis("off")

    fig.suptitle("Exemples de Data Augmentation (appliquée uniquement sur le Train)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = OUT_REPORT_DIR / "augmentation_preview.png"
    fig.savefig(out, dpi=150)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    chw = np.transpose(rgba[:, :, :3].copy(), (2, 0, 1))
    writer.add_image("Preprocessing/augmentation_preview", chw, 0)
    plt.close(fig)
    print(f"[OK] {out}")


def main():
    parser = argparse.ArgumentParser(description="Nettoyage et split stratifié Train/Val/Test")
    parser.add_argument("--num-classes", type=int, default=50, help="Nombre de classes à retenir pour le benchmark (0 = toutes les classes à 5 images)")
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire pour reproductibilité")
    parser.add_argument("--only-256", action="store_true", help="Optionnel : exclure les 120 images non-256x256 (par défaut elles sont conservées et redimensionnées proprement)")
    args = parser.parse_args()

    if not INVENTORY_CSV.exists():
        raise FileNotFoundError("Lancez d'abord: python src/explore_dataset.py")

    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TB_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INVENTORY_CSV)
    initial_n = len(df)
    initial_classes = df["class"].nunique()

    # 1. Supprimer les doublons exacts INTER-CLASSES (labels ambigus)
    md5_nclasses = df.groupby("md5")["class"].nunique()
    cross_class_md5 = set(md5_nclasses[md5_nclasses > 1].index)
    removed_cross = int(df["md5"].isin(cross_class_md5).sum())
    df = df[~df["md5"].isin(cross_class_md5)].copy()

    # 2. Dédupliquer les doublons exacts INTRA-CLASSE (garder la 1ère occurrence)
    before_intra = len(df)
    df = df.drop_duplicates(subset=["class", "md5"], keep="first").copy()
    removed_intra = before_intra - len(df)

    # Optionnel : filtrer les non-256x256 si demandé
    removed_non256 = 0
    if args.only_256:
        before = len(df)
        df = df[(df["width"] == 256) & (df["height"] == 256)].copy()
        removed_non256 = before - len(df)

    # 3. Filtrer les classes ayant exactement 5 images propres (pour split stratifié 3 / 1 / 1)
    class_counts = df["class"].value_counts()
    eligible_classes = sorted(class_counts[class_counts == 5].index.tolist())
    df_eligible = df[df["class"].isin(eligible_classes)].copy()

    rng = np.random.default_rng(args.seed)

    def build_stratified_splits(sub_df: pd.DataFrame) -> pd.DataFrame:
        parts = []
        classes_sorted = sorted(sub_df["class"].unique())
        class_to_idx = {c: i for i, c in enumerate(classes_sorted)}
        for cname, group in sub_df.groupby("class", sort=True):
            g = group.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)
            g["split"] = ["train", "train", "train", "val", "test"]
            g["label"] = class_to_idx[cname]
            parts.append(g)
        res = pd.concat(parts, ignore_index=True)
        # Vérification stricte anti-leakage
        tr_md5 = set(res[res["split"] == "train"]["md5"])
        va_md5 = set(res[res["split"] == "val"]["md5"])
        te_md5 = set(res[res["split"] == "test"]["md5"])
        assert len(tr_md5 & va_md5) == 0, "Data leakage détecté entre train et val !"
        assert len(tr_md5 & te_md5) == 0, "Data leakage détecté entre train et test !"
        assert len(va_md5 & te_md5) == 0, "Data leakage détecté entre val et test !"
        return res

    # Sauvegarde du split complet (toutes les classes à 5 images, utile pour le benchmark embeddings/retrieval)
    splits_all = build_stratified_splits(df_eligible)
    splits_all.to_csv(OUT_DATA_DIR / "splits_all_5img.csv", index=False)

    # Sélection du sous-ensemble pour le benchmark de classification
    if args.num_classes > 0 and args.num_classes < len(eligible_classes):
        chosen_classes = sorted(rng.choice(eligible_classes, size=args.num_classes, replace=False).tolist())
        df_bench = df_eligible[df_eligible["class"].isin(chosen_classes)].copy()
    else:
        df_bench = df_eligible.copy()

    splits_bench = build_stratified_splits(df_bench)
    splits_bench.to_csv(OUT_DATA_DIR / "splits.csv", index=False)

    # 4. Calcul des statistiques de normalisation sur le TRAIN uniquement
    df_train = splits_bench[splits_bench["split"] == "train"]
    train_mean, train_std = compute_train_mean_std(df_train, image_size=224)

    meta = {
        "seed": args.seed,
        "initial_images": initial_n,
        "initial_classes": initial_classes,
        "removed_cross_class_duplicates": removed_cross,
        "removed_intra_class_duplicates": removed_intra,
        "removed_non256": removed_non256,
        "eligible_5img_classes": len(eligible_classes),
        "benchmark_classes": int(splits_bench["class"].nunique()),
        "benchmark_split_counts": splits_bench["split"].value_counts().to_dict(),
        "train_rgb_mean": train_mean,
        "train_rgb_std": train_std,
        "imagenet_rgb_mean": [0.485, 0.456, 0.406],
        "imagenet_rgb_std": [0.229, 0.224, 0.225],
        "leakage_check_passed": True,
    }

    with open(OUT_DATA_DIR / "preprocessing_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    writer = SummaryWriter(log_dir=str(TB_DIR))
    save_augmentation_preview(df_train, writer)
    writer.add_text("Preprocessing/Summary", f"```json\n{json.dumps(meta, indent=2, ensure_ascii=False)}\n```", 0)
    writer.close()

    print("\n=== RÉSUMÉ DU PREPROCESSING ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nFichiers générés :")
    print(f"  - {OUT_DATA_DIR / 'splits.csv'} (benchmark classification)")
    print(f"  - {OUT_DATA_DIR / 'splits_all_5img.csv'} (toutes classes à 5 images pour retrieval)")
    print(f"  - {OUT_DATA_DIR / 'preprocessing_meta.json'}")


if __name__ == "__main__":
    main()
