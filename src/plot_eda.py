"""
Génère les visualisations d'exploration (EDA) du dataset NBA Player Images
à partir de reports/eda/dataset_inventory.csv et eda_summary.json,
et les loggue aussi dans TensorBoard (runs/00_eda).
"""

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
EDA_DIR = Path("reports/eda")
TB_DIR = Path("runs/00_eda")


def fig_to_chw_uint8(fig) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    return np.transpose(rgb, (2, 0, 1))


def plot_class_distribution(df: pd.DataFrame, writer: SummaryWriter):
    cc = df["class"].value_counts()
    dist = cc.value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Gauche : nombre de classes par effectif (1 à 5 images)
    colors = ["#e74c3c", "#e67e22", "#f1c40f", "#3498db", "#2ecc71"]
    bars = axes[0].bar(dist.index.astype(str), dist.values, color=colors[: len(dist)], edgecolor="black", alpha=0.88)
    for bar, val in zip(bars, dist.values):
        pct = 100.0 * val / len(cc)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 25,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_title(f"Répartition du nombre d'images par classe\n({len(cc)} classes, {len(df)} images au total)", fontweight="bold")
    axes[0].set_xlabel("Nombre d'images dans le dossier joueur")
    axes[0].set_ylabel("Nombre de classes (joueurs)")
    axes[0].set_ylim(0, dist.max() * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Droite : classes exploitables pour un split stratifié train/val/test
    categories = [
        "1 image\n(split impossible)",
        "2 images\n(pas de test)",
        "3-4 images\n(split minimal)",
        "5 images\n(split 3/1/1 idéal)",
    ]
    counts = [
        int((cc == 1).sum()),
        int((cc == 2).sum()),
        int(((cc >= 3) & (cc <= 4)).sum()),
        int((cc == 5).sum()),
    ]
    bars2 = axes[1].bar(categories, counts, color=["#c0392b", "#d35400", "#2980b9", "#27ae60"], edgecolor="black", alpha=0.88)
    for bar, val in zip(bars2, counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 20, str(val), ha="center", va="bottom", fontweight="bold")
    axes[1].set_title("Exploitabilité des classes pour un split Train/Val/Test", fontweight="bold")
    axes[1].set_ylabel("Nombre de classes")
    axes[1].set_ylim(0, max(counts) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = EDA_DIR / "01_class_distribution.png"
    fig.savefig(out, dpi=150)
    writer.add_image("EDA/01_class_distribution", fig_to_chw_uint8(fig), 0)
    plt.close(fig)
    print(f"[OK] {out}")


def plot_resolutions_and_extensions(df: pd.DataFrame, writer: SummaryWriter):
    df = df.copy()
    df["raw_ext"] = df["filename"].apply(lambda x: Path(x).suffix)
    df["is_256"] = (df["width"] == 256) & (df["height"] == 256)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Gauche : scatter width vs height pour les images non 256x256 + point 256x256
    non_256 = df[~df["is_256"]]
    axes[0].scatter([256], [256], s=180, c="#2ecc71", edgecolors="black", zorder=5, label=f"256x256 (.jpg) : {int(df['is_256'].sum())} imgs")
    axes[0].scatter(non_256["width"], non_256["height"], s=35, c="#e74c3c", alpha=0.75, edgecolors="black", linewidth=0.4, label=f"Autres tailles : {len(non_256)} imgs")
    axes[0].plot([0, 6200], [0, 6200], "k--", alpha=0.35, label="Ratio 1:1 (carré)")
    axes[0].set_title("Dispersion des résolutions (largeur vs hauteur)", fontweight="bold")
    axes[0].set_xlabel("Largeur (pixels)")
    axes[0].set_ylabel("Hauteur (pixels)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Droite : corrélation exacte extension brute (sensible à la casse) vs non-256x256
    non_256_exts = non_256["raw_ext"].value_counts()
    bars = axes[1].bar(non_256_exts.index, non_256_exts.values, color="#e74c3c", edgecolor="black", alpha=0.85)
    for bar, val in zip(bars, non_256_exts.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, str(val), ha="center", va="bottom", fontweight="bold")
    axes[1].set_title("Les 120 images NON-256x256 par extension exacte\n(100% des .jpg minuscules sont en 256x256 !)", fontweight="bold")
    axes[1].set_xlabel("Extension exacte (sensible à la casse)")
    axes[1].set_ylabel("Nombre d'images non redimensionnées")
    axes[1].set_ylim(0, non_256_exts.max() * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = EDA_DIR / "02_resolutions_and_extensions.png"
    fig.savefig(out, dpi=150)
    writer.add_image("EDA/02_resolutions_and_extensions", fig_to_chw_uint8(fig), 0)
    plt.close(fig)
    print(f"[OK] {out}")


def plot_color_and_brightness(df: pd.DataFrame, writer: SummaryWriter):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Histogramme moyennes RGB
    axes[0].hist(df["mean_r"], bins=40, alpha=0.5, color="red", label=f"R (moy={df['mean_r'].mean():.1f})")
    axes[0].hist(df["mean_g"], bins=40, alpha=0.5, color="green", label=f"G (moy={df['mean_g'].mean():.1f})")
    axes[0].hist(df["mean_b"], bins=40, alpha=0.5, color="blue", label=f"B (moy={df['mean_b'].mean():.1f})")
    axes[0].set_title("Distribution des intensités moyennes par canal RGB", fontweight="bold")
    axes[0].set_xlabel("Intensité moyenne (0 - 255)")
    axes[0].set_ylabel("Nombre d'images")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Synthèse des anomalies détectées
    with open(EDA_DIR / "eda_summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    anomalies = {
        "Non-256x256\n(.JPG/.webp/...)": 120,
        "Classes non-ASCII\n(accents)": summary["non_ascii_classes_count"],
        "Classes à 1 image\n(inexploitables)": summary["class_count_stats"]["classes_with_1_img"],
        "Niveaux de gris\ndéguisés RGB": summary["grayscale_disguised_as_rgb_count"],
        "Doublons\ninter-classes": summary["duplicates"]["exact_cross_class_total_files"],
        "Fausse extension\n(ex: .webp=JPEG)": summary["ext_format_mismatch_count"],
        "Doublons\nintra-classe": summary["duplicates"]["exact_same_class_extra_files"],
        "Modes non-RGB\n(P / RGBA)": 2,
    }
    labels = list(anomalies.keys())
    vals = list(anomalies.values())
    y_pos = np.arange(len(labels))
    bars = axes[1].barh(y_pos, vals, color="#8e44ad", edgecolor="black", alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=9)
    axes[1].invert_yaxis()
    for bar, val in zip(bars, vals):
        axes[1].text(val + 2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontweight="bold")
    axes[1].set_title("Récapitulatif quantitatif des défauts détectés", fontweight="bold")
    axes[1].set_xlabel("Nombre d'occurrences")
    axes[1].set_xlim(0, max(vals) * 1.18)
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = EDA_DIR / "03_color_and_anomalies.png"
    fig.savefig(out, dpi=150)
    writer.add_image("EDA/03_color_and_anomalies", fig_to_chw_uint8(fig), 0)
    plt.close(fig)
    print(f"[OK] {out}")


def plot_defects_mosaic(df: pd.DataFrame, writer: SummaryWriter):
    with open(EDA_DIR / "eda_summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    samples = []

    # 1. Image 256x256 écrasée (action shot)
    p = DATASET_DIR / "Aaron Gordon" / "Image_1.jpg"
    if p.exists():
        samples.append((p, "256x256 écrasée\n(ballon ovale !)\nAaron Gordon"))

    # 2. Image non-256x256 (.JPG full-body)
    p = DATASET_DIR / "Aaron Gray" / "Image_1.JPG"
    if p.exists():
        samples.append((p, "Non redimensionnée\n1280x1707 (.JPG)\nAaron Gray"))

    # 3. Mode palette P (PNG)
    non_rgb = df[df["mode"] != "RGB"]
    for _, row in non_rgb.head(2).iterrows():
        samples.append((DATASET_DIR / row["rel_path"], f"Mode {row['mode']} ({row['pil_format']})\n{row['width']}x{row['height']}\n{row['class']}"))

    # 4. Niveaux de gris déguisés en RGB
    gray = df[df["is_gray_rgb"]]
    if len(gray):
        row = gray.iloc[0]
        samples.append((DATASET_DIR / row["rel_path"], f"N&B déguisé RGB\n{row['class']}"))

    # 5. Fausse extension (.webp qui est un JPEG)
    if summary["ext_format_mismatch_sample"]:
        item = summary["ext_format_mismatch_sample"][0]
        samples.append((DATASET_DIR / item["rel_path"], f"Ext {item['ext']} = {item['pil_format']}\n{Path(item['rel_path']).parts[0]}"))

    # 6. Paire doublon inter-classes (erreur de scraping)
    if summary["duplicates"]["cross_class_sample"]:
        pair = summary["duplicates"]["cross_class_sample"][3]  # Glenn Robinson vs Glenn Robinson III
        samples.append((DATASET_DIR / pair[0], f"Doublon inter-classe A\n{pair[0]}"))
        samples.append((DATASET_DIR / pair[1], f"Doublon inter-classe B\n{pair[1]}"))

    n = len(samples)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.8 * rows))
    axes = np.atleast_2d(axes).flatten()

    for ax in axes:
        ax.axis("off")

    for ax, (path, title) in zip(axes, samples):
        try:
            img = Image.open(path).convert("RGB")
            ax.imshow(img)
            ax.set_title(title, fontsize=9, fontweight="bold")
        except Exception as e:
            ax.set_title(f"Erreur: {e}", fontsize=8)

    fig.suptitle("Exemples visuels des défauts identifiés dans le dataset", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = EDA_DIR / "04_defects_mosaic.png"
    fig.savefig(out, dpi=150)
    writer.add_image("EDA/04_defects_mosaic", fig_to_chw_uint8(fig), 0)
    plt.close(fig)
    print(f"[OK] {out}")


def main():
    csv_path = EDA_DIR / "dataset_inventory.csv"
    if not csv_path.exists():
        raise FileNotFoundError("Lancez d'abord: python src/explore_dataset.py")

    df = pd.read_csv(csv_path)
    TB_DIR.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(TB_DIR))

    plot_class_distribution(df, writer)
    plot_resolutions_and_extensions(df, writer)
    plot_color_and_brightness(df, writer)
    plot_defects_mosaic(df, writer)

    writer.close()
    print(f"\nGraphiques sauvegardés dans : {EDA_DIR.resolve()}")
    print(f"Images également logguées dans TensorBoard : {TB_DIR.resolve()}")


if __name__ == "__main__":
    main()
