"""
Checks the precondition (GTC pair) and postcondition (independent ViT oracle)
of generated MNIST images for one (technique, requirement), for the RQ6
baseline comparison. Technique-agnostic: used for both DeepHyperion-CS and
Image Transform.
"""
import os
import csv
import glob
import argparse
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

from train_classifier import ResnetModel

GTC_DIR = lambda req: os.path.join("output", f"mnist_binary_classifier_{req}")

MNIST_FEATURE = {
    "r1": "Very_Low_Height", "r2": "Very_Thick", "r3": "Very_Thick",
    "r4": "Very_Left_Leaning", "r5": "Very_Right_Leaning", "r6": "Very_Low_Height",
    "r7": ["Very_Thin", "Very_Thick"],
}
MNIST_DIGIT = {"r1": 2, "r2": 3, "r3": 7, "r4": 9, "r5": 6, "r6": 0, "r7": 8}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 64

GTC_TRANSFORM = transforms.Compose([
    transforms.Resize(64, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# Loads one trained GTC checkpoint.
def load_gtc(path):
    m = ResnetModel().to(device)
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    return m


# Lists generated images, 10 runs, one directory per run.
def gather_images(images_root, flat):
    out = []
    for i in range(10):
        d = os.path.join(images_root, f"run{i}") if flat else os.path.join(images_root, f"run{i}", "all")
        for p in sorted(glob.glob(os.path.join(d, "*.png"))):
            out.append((i, p))
    return out


# Runs the precondition/postcondition check over every generated image and writes the per-image and summary CSVs.
def main(tech, req, images_root, flat, out_dir):
    feat = MNIST_FEATURE[req]
    digit = MNIST_DIGIT[req]
    feat_list = feat if isinstance(feat, list) else [feat]
    feature_models = [load_gtc(os.path.join(GTC_DIR(req), f"{f.lower()}.pth")) for f in feat_list]
    digit_model = load_gtc(os.path.join(GTC_DIR(req), f"{digit}.pth"))

    processor = AutoImageProcessor.from_pretrained("farleyknight-org-username/vit-base-mnist")
    oracle = AutoModelForImageClassification.from_pretrained(
        "farleyknight-org-username/vit-base-mnist"
    ).to(device)
    oracle.eval()

    images = gather_images(images_root, flat)
    n_total = len(images)
    print(f"[INFO] {tech} {req}: {n_total} images found in {images_root}")

    rows = []
    n_precond = n_postcond = n_both = 0

    for start in range(0, n_total, BATCH):
        batch = images[start:start + BATCH]
        pil_imgs = [Image.open(p).convert("RGB") for _, p in batch]

        gtc_tensors = torch.stack([GTC_TRANSFORM(im) for im in pil_imgs]).to(device)
        with torch.no_grad():
            feat_preds_list = []
            for fm in feature_models:
                _, probas = fm(gtc_tensors)
                feat_preds_list.append(torch.argmax(probas, 1).cpu().tolist())
            _, digit_probas = digit_model(gtc_tensors)
            digit_preds = torch.argmax(digit_probas, 1).cpu().tolist()

        inputs = processor(pil_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = oracle(**inputs).logits
        oracle_preds = [l.argmax(-1).item() for l in logits]

        for i, (run_idx, path) in enumerate(batch):
            feat_or = any(feat_preds_list[j][i] == 1 for j in range(len(feature_models)))
            digit_ok = digit_preds[i] == 1
            precond_pass = bool(feat_or and digit_ok)
            postcond_pass = bool(oracle_preds[i] == digit)
            if precond_pass:
                n_precond += 1
            if postcond_pass:
                n_postcond += 1
            if precond_pass and postcond_pass:
                n_both += 1
            rows.append({
                "technique": tech, "req": req, "run": run_idx,
                "filename": os.path.basename(path), "path": path,
                "feature_preds": ";".join(str(x[i]) for x in feat_preds_list),
                "digit_pred_gtc": digit_preds[i],
                "precondition_pass": precond_pass,
                "oracle_predicted_digit": oracle_preds[i],
                "postcondition_pass": postcond_pass,
            })

    os.makedirs(out_dir, exist_ok=True)
    per_image_path = os.path.join(out_dir, f"{req}_per_image.csv")
    with open(per_image_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary_path = os.path.join(out_dir, f"{req}_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["technique", "req", "total_images", "precondition_count",
                    "postcondition_count", "both_count",
                    "precondition_pct", "postcondition_pct", "both_pct"])
        w.writerow([tech, req, n_total, n_precond, n_postcond, n_both,
                    round(n_precond / n_total * 100, 3),
                    round(n_postcond / n_total * 100, 3),
                    round(n_both / n_total * 100, 3)])
    print(f"[INFO] {tech} {req}: total={n_total} precond={n_precond} postcond={n_postcond} both={n_both}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tech", required=True, choices=["deephyperion", "imagetransform"])
    parser.add_argument("--req", required=True)
    parser.add_argument("--images-root", required=True, help="dir containing run0..run9")
    parser.add_argument("--flat", action="store_true", help="images directly in run{i}/ (not run{i}/all/)")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    main(args.tech, args.req, args.images_root, args.flat, args.out_dir)
