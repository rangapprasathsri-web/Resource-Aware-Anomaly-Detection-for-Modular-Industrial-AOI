"""Reproduce the deterministic 15% normal-only validation split indices (seed=42)
and export exact image-path lists for VisA pcb1-pcb4.

Usage:
    python scripts/make_val_split.py --visa-root ./datasets/visa --out-dir ./splits
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from anomalib.data import Visa


def export_splits(visa_root: str, out_dir: str, seed: int = 42, val_fraction: float = 0.15):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    test_rows = []

    for cls in ["pcb1", "pcb2", "pcb3", "pcb4"]:
        dm = Visa(root=visa_root, category=cls, train_batch_size=32, eval_batch_size=32, num_workers=0, seed=seed)
        dm.prepare_data()
        dm.setup()

        tr_df = dm.train_data.samples.reset_index(drop=True)
        n_tr = len(tr_df)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_tr)
        n_val = max(20, int(round(n_tr * val_fraction)))
        val_idx = perm[:n_val].tolist()
        fit_idx = perm[n_val:].tolist()

        (out_path / f"{cls}_val_normal_15pct.txt").write_text(
            "\n".join(str(p) for p in tr_df.loc[val_idx, "image_path"]) + "\n", encoding="utf-8"
        )
        (out_path / f"{cls}_fit_normal_85pct_disjoint.txt").write_text(
            "\n".join(str(p) for p in tr_df.loc[fit_idx, "image_path"]) + "\n", encoding="utf-8"
        )

        te_df = dm.test_data.samples.reset_index(drop=True)
        for _, r in te_df.iterrows():
            test_rows.append({
                "category": cls,
                "image_path": str(r["image_path"]),
                "label_index": int(r["label_index"]),
                "mask_path": str(r.get("mask_path", "")),
            })

    pd.DataFrame(test_rows).to_csv(out_path / "visa_pcb1_to_pcb4_test_lists.csv", index=False)
    print(f"Exported validation/fit split lists and test manifest to {out_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visa-root", default="./datasets/visa")
    parser.add_argument("--out-dir", default="./splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()
    export_splits(args.visa_root, args.out_dir, args.seed, args.val_fraction)
