"""
RQ6: compares SaFeGen against the Image Transform and DeepHyperion-CS
baselines on the 7 MNIST requirements, reproducing the valid/failing/KID
numbers (paper Table 7). Runs both baselines for 10 runs of 1,000 tests per
requirement, checks precondition/postcondition on every generated image, and
computes the KID of each technique's failing-test pool.
"""
import os
import sys
import random
import shutil
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rq6", "deephyperion", "scripts"))

from rq6.imagetransform.driver import run_image_transform
import check_precond_postcond
import kid_new_failing_tests

REQS = ["r1", "r2", "r3", "r4", "r5", "r6", "r7"]
DIGIT = {"r1": 2, "r2": 3, "r3": 7, "r4": 9, "r5": 6, "r6": 0, "r7": 8}
N_RUNS = 10
DH_RUNTIME_SECONDS = 120
DH_POPSIZE = 1000
IT_SAMPLE = 250
MASTER_SEED = 20261114

HERE = os.path.dirname(os.path.abspath(__file__))
DEEPHYPERION_DIR = os.path.join(HERE, "rq6", "deephyperion")
OUT_ROOT = os.path.join("output", "rq6")


# Loads the MNIST test set and indexes it by digit label; torchvision's MNIST and DeepHyperion-CS's
# own keras-loaded MNIST both read the same canonical, unshuffled test set, so indices agree between them.
def load_mnist_test():
    from torchvision.datasets import MNIST
    ds = MNIST(root="data", train=False, download=True)
    by_digit = {}
    for i, y in enumerate(ds.targets.tolist()):
        by_digit.setdefault(y, []).append(i)
    return by_digit


# Writes a fresh, same-digit sample of MNIST test-set indices as a DeepHyperion-CS seed pool file;
# over-provides by 10 since the tool's own loader always drops the last listed index.
def write_deephyperion_seed_pool(by_digit, req, run_idx, path):
    pool = by_digit[DIGIT[req]]
    run_rng = random.Random((MASTER_SEED, req, run_idx))
    sample = run_rng.sample(pool, min(DH_POPSIZE + 10, len(pool)))
    with open(path, "w") as f:
        f.write(",".join(str(s) for s in sample))


# Symlinks a fresh, same-digit sample of the upstream tool's own pre-rendered MNIST seed images
# into this run's Image Transform seed directory.
def write_imagetransform_seed_pool(mnist_seed_dir, req, run_idx, out_dir):
    digit = DIGIT[req]
    by_digit = {}
    for fn in os.listdir(mnist_seed_dir):
        if not fn.endswith(".png"):
            continue
        parts = fn.replace(".png", "").split("_")
        if len(parts) < 2:
            continue
        try:
            label = int(parts[1])
        except ValueError:
            continue
        by_digit.setdefault(label, []).append(fn)
    pool = by_digit.get(digit, [])
    run_rng = random.Random((MASTER_SEED, "it", req, run_idx))
    chosen = run_rng.sample(pool, min(IT_SAMPLE, len(pool)))
    os.makedirs(out_dir, exist_ok=True)
    for fn in chosen:
        os.symlink(os.path.join(mnist_seed_dir, fn), os.path.join(out_dir, fn))


# Runs one DeepHyperion-CS run (120s budget) as a subprocess, matching the original tool's own invocation.
def run_deephyperion(req, run_idx, seed_pool_path, name_dir):
    env = dict(os.environ)
    env.update({
        "DH_POPSIZE": "1000",
        "DH_RUNTIME": str(DH_RUNTIME_SECONDS),
        "DH_SELECTIONOP": "ranked",
        "DH_SELECTIONPROB": "0.5",
        "DH_RANK_BASE": "contribution_score",
        "DH_RANK_BIAS": "1.5",
        "FEATURES": "Bitmaps,Moves,Orientation",
        "RUN_ID": str(run_idx + 1),
        "DH_EXPECTED_LABEL": str(DIGIT[req]),
        "DH_ORIGINAL_SEEDS": seed_pool_path,
        "NAME": name_dir,
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    subprocess.run([sys.executable, "mapelites_mnist.py"], cwd=DEEPHYPERION_DIR, env=env, check=True)


# Selects mbr1000..mbr1999 (the first 1,000 mutants, excluding the seeded initial population) as the run's tests.
def select_deephyperion_tests(name_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for mbr_id in range(1000, 2000):
        src = os.path.join(name_dir, "all", f"mbr{mbr_id}.png")
        dst = os.path.join(dst_dir, f"mbr{mbr_id}.png")
        shutil.copy2(src, dst)


# Generates the 10,000 DeepHyperion-CS tests for one requirement.
def generate_deephyperion(req, by_digit, out_dir):
    for run_idx in range(N_RUNS):
        seed_pool_path = os.path.join(out_dir, "seed_pools", f"{req}_run{run_idx}_seeds.txt")
        os.makedirs(os.path.dirname(seed_pool_path), exist_ok=True)
        write_deephyperion_seed_pool(by_digit, req, run_idx, seed_pool_path)
        name_dir = os.path.join(out_dir, "deephyperion_raw", req, f"run{run_idx}")
        run_deephyperion(req, run_idx, os.path.abspath(seed_pool_path), os.path.abspath(name_dir))
        select_deephyperion_tests(name_dir, os.path.join(out_dir, "deephyperion", req, f"run{run_idx}"))


# Generates the 10,000 Image Transform tests for one requirement.
def generate_imagetransform(req, mnist_seed_dir, out_dir):
    digit = DIGIT[req]
    for run_idx in range(N_RUNS):
        seed_dir = os.path.join(out_dir, "imagetransform_seeds", req, f"run{run_idx}")
        write_imagetransform_seed_pool(mnist_seed_dir, req, run_idx, seed_dir)
        run_dir = os.path.join(out_dir, "imagetransform", req, f"run{run_idx}")
        run_image_transform(os.path.abspath(seed_dir), run_dir, label=digit)


# Runs precondition/postcondition checking and KID for one technique over all requirements.
def evaluate(tech, flat, images_root_fn, out_dir):
    results_dir = os.path.join(out_dir, "results", tech)
    for req in REQS:
        check_precond_postcond.main(tech, req, images_root_fn(req), flat, results_dir)
    kid_new_failing_tests.main(
        tech, REQS,
        per_image_dir=os.path.join(out_dir, "results"),
        pool_root=os.path.join(out_dir, "kid_pools"),
        out_csv=os.path.join(out_dir, "results", f"{tech}_kid.csv"),
    )


def main(args):
    out_dir = args.out_dir
    by_digit = load_mnist_test() if args.tech in ("deephyperion", "both") else None

    for req in (args.req or REQS):
        if args.tech in ("deephyperion", "both"):
            generate_deephyperion(req, by_digit, out_dir)
        if args.tech in ("imagetransform", "both"):
            generate_imagetransform(req, args.mnist_seed_dir, out_dir)

    if args.tech in ("deephyperion", "both"):
        evaluate("deephyperion", False, lambda r: os.path.join(out_dir, "deephyperion", r), out_dir)
    if args.tech in ("imagetransform", "both"):
        evaluate("imagetransform", True, lambda r: os.path.join(out_dir, "imagetransform", r), out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arguments for rq6")
    parser.add_argument("--tech", default="both", choices=["deephyperion", "imagetransform", "both"])
    parser.add_argument("--req", nargs="+", default=None)
    parser.add_argument("--out-dir", default=OUT_ROOT)
    parser.add_argument("--mnist-seed-dir", default=os.path.join("data", "mnist_seed"),
                         help="directory of the upstream Image Transform tool's own pre-rendered MNIST seed images")
    args = parser.parse_args()
    main(args)
