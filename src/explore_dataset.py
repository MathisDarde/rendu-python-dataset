import os
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import unicodedata
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageStat

DATASET_DIR = Path("nba_player_images/dataset")
OUT_DIR = Path("reports/eda")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_name(name: str) -> str:
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_str = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", ascii_str.lower())


def explore():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset dir not found: {DATASET_DIR}")

    entries = sorted(DATASET_DIR.iterdir())
    dirs = [e for e in entries if e.is_dir()]
    root_files = [e for e in entries if e.is_file()]

    print(f"Total class directories: {len(dirs)}")
    print(f"Loose files in dataset root: {len(root_files)}")

    records = []
    empty_dirs = []
    nested_dirs = []
    non_image_files = []
    corrupted_files = []
    hash_to_files = defaultdict(list)

    # Check class name issues
    norm_to_classes = defaultdict(list)
    non_ascii_classes = []
    punctuation_classes = []

    for d in dirs:
        cname = d.name
        norm_to_classes[normalize_name(cname)].append(cname)
        if any(ord(c) > 127 for c in cname):
            non_ascii_classes.append(cname)
        if re.search(r"[^\w\s\-\.\']", cname):
            punctuation_classes.append(cname)

        sub_entries = list(d.iterdir())
        if not sub_entries:
            empty_dirs.append(cname)
            continue

        for f in sub_entries:
            if f.is_dir():
                nested_dirs.append(str(f))
                continue

            ext = f.suffix.lower()
            size_bytes = f.stat().st_size

            # Hash for exact duplicate detection
            try:
                raw_bytes = f.read_bytes()
                md5 = hashlib.md5(raw_bytes).hexdigest()
                hash_to_files[md5].append(str(f.relative_to(DATASET_DIR)))
            except Exception as e:
                corrupted_files.append((str(f), f"read_error: {e}"))
                continue

            # Filename checks
            fname = f.name
            has_spaces = " " in fname
            has_non_ascii_fname = any(ord(c) > 127 for c in fname)
            has_weird_chars = bool(re.search(r"[^A-Za-z0-9_\-\.]", fname))

            # Try opening image
            try:
                with Image.open(f) as img:
                    img.verify()
                with Image.open(f) as img:
                    fmt = img.format
                    mode = img.mode
                    w, h = img.size
                    n_frames = getattr(img, "n_frames", 1)
                    # Basic brightness/std on RGB
                    rgb = img.convert("RGB")
                    stat = ImageStat.Stat(rgb)
                    mean_r, mean_g, mean_b = stat.mean
                    std_r, std_g, std_b = stat.stddev
                    # Check if grayscale disguised as RGB
                    arr = np.asarray(rgb, dtype=np.int16)
                    is_gray_rgb = bool(
                        np.max(np.abs(arr[:, :, 0] - arr[:, :, 1])) <= 2
                        and np.max(np.abs(arr[:, :, 1] - arr[:, :, 2])) <= 2
                    )
                    # Check if almost constant / blank image
                    is_nearly_blank = (std_r + std_g + std_b) / 3.0 < 5.0

                    records.append(
                        {
                            "class": cname,
                            "filename": fname,
                            "rel_path": str(f.relative_to(DATASET_DIR)),
                            "ext": ext,
                            "pil_format": fmt,
                            "mode": mode,
                            "width": w,
                            "height": h,
                            "aspect_ratio": round(w / h, 4) if h > 0 else 0,
                            "pixels": w * h,
                            "size_bytes": size_bytes,
                            "n_frames": n_frames,
                            "md5": md5,
                            "mean_r": round(mean_r, 2),
                            "mean_g": round(mean_g, 2),
                            "mean_b": round(mean_b, 2),
                            "std_mean": round((std_r + std_g + std_b) / 3.0, 2),
                            "is_gray_rgb": is_gray_rgb,
                            "is_nearly_blank": is_nearly_blank,
                            "has_spaces": has_spaces,
                            "has_non_ascii_fname": has_non_ascii_fname,
                            "has_weird_chars": has_weird_chars,
                        }
                    )
            except Exception as e:
                if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".jfif"}:
                    non_image_files.append((str(f.relative_to(DATASET_DIR)), ext))
                else:
                    corrupted_files.append((str(f.relative_to(DATASET_DIR)), str(e)))

    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "dataset_inventory.csv", index=False)

    # Duplicate analysis
    exact_dups_same_class = []
    exact_dups_cross_class = []
    for h, paths in hash_to_files.items():
        if len(paths) > 1:
            classes_involved = {Path(p).parts[0] for p in paths}
            if len(classes_involved) == 1:
                exact_dups_same_class.append(paths)
            else:
                exact_dups_cross_class.append(paths)

    similar_class_names = {k: v for k, v in norm_to_classes.items() if len(v) > 1}

    # Class count distribution
    class_counts = df["class"].value_counts() if not df.empty else pd.Series(dtype=int)

    # Filename pattern analysis
    fname_patterns = Counter()
    for fn in df["filename"]:
        stem = Path(fn).stem
        if re.fullmatch(r"\d+", stem):
            fname_patterns["numeric_only (e.g. 1.jpg)"] += 1
        elif re.fullmatch(r"image[_\-\s]*\d+", stem, re.I):
            fname_patterns["image_N"] += 1
        elif re.search(r"[A-Za-z].*\d", stem):
            fname_patterns["alphanumeric_with_digits"] += 1
        else:
            fname_patterns["other"] += 1

    # Extension vs actual PIL format mismatches
    ext_map = {".jpg": "JPEG", ".jpeg": "JPEG", ".jfif": "JPEG", ".png": "PNG", ".webp": "WEBP", ".gif": "GIF", ".bmp": "BMP", ".tiff": "TIFF"}
    df["expected_fmt"] = df["ext"].map(ext_map)
    fmt_mismatches = df[df["expected_fmt"] != df["pil_format"]]

    summary = {
        "total_class_dirs": len(dirs),
        "empty_dirs_count": len(empty_dirs),
        "empty_dirs_sample": empty_dirs[:20],
        "nested_dirs_count": len(nested_dirs),
        "nested_dirs_sample": nested_dirs[:20],
        "root_files": [f.name for f in root_files],
        "total_valid_images": len(df),
        "non_image_files_count": len(non_image_files),
        "non_image_files_sample": non_image_files[:20],
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files_sample": corrupted_files[:20],
        "class_count_stats": {
            "min": int(class_counts.min()) if len(class_counts) else 0,
            "p25": float(class_counts.quantile(0.25)) if len(class_counts) else 0,
            "median": float(class_counts.median()) if len(class_counts) else 0,
            "mean": round(float(class_counts.mean()), 2) if len(class_counts) else 0,
            "p75": float(class_counts.quantile(0.75)) if len(class_counts) else 0,
            "p90": float(class_counts.quantile(0.90)) if len(class_counts) else 0,
            "max": int(class_counts.max()) if len(class_counts) else 0,
            "classes_with_1_img": int((class_counts == 1).sum()),
            "classes_with_lt_5_imgs": int((class_counts < 5).sum()),
            "classes_with_lt_10_imgs": int((class_counts < 10).sum()),
            "classes_with_ge_10_imgs": int((class_counts >= 10).sum()),
            "classes_with_ge_20_imgs": int((class_counts >= 20).sum()),
            "classes_with_ge_30_imgs": int((class_counts >= 30).sum()),
            "classes_with_ge_50_imgs": int((class_counts >= 50).sum()),
            "top_20_classes": class_counts.head(20).to_dict(),
            "bottom_20_classes": class_counts.tail(20).to_dict(),
        },
        "similar_class_names": similar_class_names,
        "non_ascii_classes_count": len(non_ascii_classes),
        "non_ascii_classes_sample": non_ascii_classes[:20],
        "extensions": df["ext"].value_counts().to_dict(),
        "pil_formats": df["pil_format"].value_counts().to_dict(),
        "ext_format_mismatch_count": len(fmt_mismatches),
        "ext_format_mismatch_sample": fmt_mismatches[["rel_path", "ext", "pil_format"]].head(15).to_dict(orient="records"),
        "color_modes": df["mode"].value_counts().to_dict(),
        "animated_images_count": int((df["n_frames"] > 1).sum()),
        "grayscale_disguised_as_rgb_count": int(df["is_gray_rgb"].sum()),
        "nearly_blank_count": int(df["is_nearly_blank"].sum()),
        "nearly_blank_sample": df[df["is_nearly_blank"]]["rel_path"].head(15).tolist(),
        "dimensions": {
            "width_min": int(df["width"].min()),
            "width_median": float(df["width"].median()),
            "width_max": int(df["width"].max()),
            "height_min": int(df["height"].min()),
            "height_median": float(df["height"].median()),
            "height_max": int(df["height"].max()),
            "unique_resolutions_count": int(df.groupby(["width", "height"]).ngroups),
            "top_15_resolutions": {
                f"{w}x{h}": int(c)
                for (w, h), c in df.groupby(["width", "height"]).size().sort_values(ascending=False).head(15).items()
            },
            "tiny_images_lt_64px": int(((df["width"] < 64) | (df["height"] < 64)).sum()),
            "small_images_lt_128px": int(((df["width"] < 128) | (df["height"] < 128)).sum()),
            "huge_images_gt_2000px": int(((df["width"] > 2000) | (df["height"] > 2000)).sum()),
            "extreme_aspect_ratio_count": int(((df["aspect_ratio"] < 0.4) | (df["aspect_ratio"] > 2.5)).sum()),
            "aspect_ratio_min": float(df["aspect_ratio"].min()),
            "aspect_ratio_median": float(df["aspect_ratio"].median()),
            "aspect_ratio_max": float(df["aspect_ratio"].max()),
        },
        "filenames": {
            "patterns": dict(fname_patterns),
            "with_spaces": int(df["has_spaces"].sum()),
            "with_non_ascii": int(df["has_non_ascii_fname"].sum()),
            "with_weird_chars": int(df["has_weird_chars"].sum()),
            "sample_filenames": df["filename"].head(25).tolist(),
            "sample_weird_filenames": df[df["has_weird_chars"]]["filename"].head(25).tolist(),
        },
        "duplicates": {
            "exact_same_class_groups": len(exact_dups_same_class),
            "exact_same_class_extra_files": sum(len(g) - 1 for g in exact_dups_same_class),
            "exact_cross_class_groups": len(exact_dups_cross_class),
            "exact_cross_class_total_files": sum(len(g) for g in exact_dups_cross_class),
            "cross_class_sample": exact_dups_cross_class[:15],
            "same_class_sample": exact_dups_same_class[:10],
        },
        "channel_stats_rgb_0_255": {
            "mean": [round(float(df["mean_r"].mean()), 2), round(float(df["mean_g"].mean()), 2), round(float(df["mean_b"].mean()), 2)],
        },
    }

    with open(OUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    explore()
