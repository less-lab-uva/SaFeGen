import os
import sys

IMAGEGEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagegeneration")
sys.path.insert(0, IMAGEGEN_DIR)

import BasicImageTransformations as BIT
from datamodels.LoadImages import load_adv_test_data as real_load_adv_test_data


def _patched_load_adv_test_data(seed_dir):
    def _inner(dataset, x_test, y_test, adv_img_path, transformation, adv_count,
               load_all_data=False, label=None):
        return real_load_adv_test_data(dataset, x_test, y_test, seed_dir, transformation, adv_count,
                                        load_all_data, label)
    return _inner

# Runs the four DeepTest-style transforms (translate, brightness, rotate, blur) over a same-digit seed pool, 250 images each, writing to out_dir.
def run_image_transform(seed_dir, out_dir, label):
    BIT.load_adv_test_data = _patched_load_adv_test_data(seed_dir)
    os.makedirs(out_dir, exist_ok=True)
    for t in ["Translate", "Brightness", "Rotate", "Blur"]:
        BIT.transform_images("mnist", t, 250, out_dir, label=label)
