"""
KID of the valid-but-failing test pool (precondition_pass==True AND
postcondition_pass==False) against the real training images of the
requirement, for one technique across all 7 MNIST requirements.
"""
import os
import csv
import argparse
import pandas as pd
import torch

from torch_fidelity.utils import (
    resolve_feature_extractor, resolve_feature_layer_for_metric,
    create_feature_extractor, extract_featuresdict_from_input_id_cached,
)
from torch_fidelity.metric_kid import kid_features_to_metric

REAL_DIR = lambda req: os.path.join("data", f"mnist_{req}")

REQS = ["r1", "r2", "r3", "r4", "r5", "r6", "r7"]
MIN_IMAGES_FOR_KID = 10
KID_SUBSET_CAP = 100

CUDA = torch.cuda.is_available()

_feat_extractor = None


# Lazily builds the InceptionV3 feature extractor used by KID.
def get_feat_extractor():
    global _feat_extractor
    if _feat_extractor is None:
        kwargs = dict(kid=True, cuda=CUDA)
        fe_name = resolve_feature_extractor(**kwargs)
        feat_layer = resolve_feature_layer_for_metric("kid", **kwargs)
        _feat_extractor = (create_feature_extractor(fe_name, [feat_layer], **kwargs), feat_layer)
    return _feat_extractor


def extract_features(pool_dir):
    feat_extractor, feat_layer = get_feat_extractor()
    kwargs = dict(kid=True, cuda=CUDA, input1=pool_dir, batch_size=64, cache=False, verbose=False)
    fd = extract_featuresdict_from_input_id_cached(1, feat_extractor, **kwargs)
    return fd[feat_layer]


def n_real_images(req):
    return len([f for f in os.listdir(REAL_DIR(req)) if f.endswith(".png")])


def make_pool_dir(pool_root, name, paths):
    out_dir = os.path.join(pool_root, name)
    os.makedirs(out_dir, exist_ok=True)
    for i, p in enumerate(paths):
        dst = os.path.join(out_dir, f"{i}__{os.path.basename(p)}")
        if not os.path.islink(dst):
            os.symlink(p, dst)
    return out_dir


# Computes KID of the failing-test pool for every requirement and writes the summary CSV.
def main(tech, reqs, per_image_dir, pool_root, out_csv):
    rows = []
    for req in reqs:
        df = pd.read_csv(os.path.join(per_image_dir, tech, f"{req}_per_image.csv"))
        fail_df = df[(df["precondition_pass"] == True) & (df["postcondition_pass"] == False)]
        paths = fail_df["path"].tolist()
        n_pool = len(paths)
        n_real = n_real_images(req)
        if n_pool < MIN_IMAGES_FOR_KID:
            rows.append([tech, req, n_pool, n_real, "n/a"])
            continue
        pdir = make_pool_dir(pool_root, f"{tech}_{req}_fail", paths)
        gen_feats = extract_features(pdir)
        real_feats = extract_features(REAL_DIR(req))
        subset_size = min(KID_SUBSET_CAP, n_real, n_pool)
        pt = kid_features_to_metric(real_feats, gen_feats, kid_subsets=KID_SUBSET_CAP,
                                     kid_subset_size=subset_size, kid_kernel="poly",
                                     kid_kernel_poly_degree=3, kid_kernel_poly_gamma=None,
                                     kid_kernel_poly_coef0=1, verbose=False, rng_seed=2020)
        kid = pt["kernel_inception_distance_mean"]
        print(f"[INFO] {tech} {req}: n_fail={n_pool} KID={kid:.6f}")
        rows.append([tech, req, n_pool, n_real, kid])

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["technique", "req", "n_fail", "n_real", "KID"])
        w.writerows(rows)
    print(f"[INFO] wrote {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tech", required=True, choices=["deephyperion", "imagetransform"])
    parser.add_argument("--reqs", nargs="+", default=REQS)
    parser.add_argument("--per-image-dir", required=True)
    parser.add_argument("--pool-root", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    main(args.tech, args.reqs, args.per_image_dir, args.pool_root, args.out_csv)
