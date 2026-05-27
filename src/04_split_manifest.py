import argparse
import glob
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from utils import ensure_dir, load_config


def main(config_path: str):
    cfg = load_config(config_path)
    tiles_dir = cfg["paths"]["tiles_dir"]
    manifest_dir = cfg["paths"]["manifest_dir"]
    seed = cfg["project"]["seed"]

    img_paths = sorted(glob.glob(os.path.join(tiles_dir, "images", "*.npy")))
    rows = []
    for p in img_paths:
        name = os.path.basename(p).replace(".npy", "")
        year = int(name.split("_")[0])
        mask_path = os.path.join(tiles_dir, "masks", f"{name}.npy")
        if os.path.exists(mask_path):
            rows.append({"id": name, "year": year, "image": p, "mask": mask_path})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("Tidak ada pair image-mask di folder tiles")

    train_years = set(cfg["train"]["train_years"])
    val_years = set(cfg["train"]["val_years"])
    test_years = set(cfg["train"]["test_years"])

    train_df = df[df["year"].isin(train_years)].copy()
    val_df = df[df["year"].isin(val_years)].copy()
    test_df = df[df["year"].isin(test_years)].copy()

    # fallback jika year split kosong
    if train_df.empty or val_df.empty or test_df.empty:
        rest, test_df = train_test_split(df, test_size=0.2, random_state=seed)
        train_df, val_df = train_test_split(rest, test_size=0.2, random_state=seed)

    ensure_dir(manifest_dir)
    train_df.to_csv(os.path.join(manifest_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(manifest_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(manifest_dir, "test.csv"), index=False)

    print(f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
