import os
import torch
import torch_fidelity
import argparse
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset
from rq1 import find_r_data
from torchvision import transforms

from torchmetrics.image.kid import KernelInceptionDistance

REQS = {
    'imagenet': ['r1', 'r2', 'r3', 'r4'],
}
DEFAULT_REQS = ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7']

# returns the generated-image folder for one requirement: the pretrained Flux baseline,
# or the per-requirement LoRA (celeba has a human-label and a VQA/minicpm label arm)
def generated_path(dataset, r, generator, label_source):
    if generator == 'flux':
        return f'output/flux_{dataset}_{r}/sample_gen'
    if dataset == 'imagenet':
        return f'output/imagenet_{r}/sample_gen'
    if dataset == 'celeba' and label_source == 'vqa':
        return f'output/flux_lora_celeba_minicpm_{r}/sample_gen'
    return f'output/flux_lora_{dataset}_{r}/sample_gen'

# computes KID between real precondition-filtered images and generated images, per requirement
def main(args):
    req = REQS.get(args.dataset, DEFAULT_REQS)
    for r in req:
        print(f'calculating KID for {r}\n\n')

        input1 = f'data/{args.dataset}_{r}'

        input2 = generated_path(args.dataset, r, args.generator, args.label_source)
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=input1,
            input2=input2,
            cuda=torch.cuda.is_available(),
            kid=True,
            kid_subset_size = 100
        )
        print(metrics_dict)
        print('\n\n')



if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Arguments for rq2')
    parser.add_argument('--dataset', default='mnist', type=str)
    parser.add_argument('--generator', default='lora', choices=['flux', 'lora'],
                         help='pretrained Flux baseline, or the per-requirement LoRA')
    parser.add_argument('--label_source', default='vqa', choices=['human', 'vqa'],
                         help='celeba only: which LoRA label source to compare against')

    args = parser.parse_args()

    main(args)
