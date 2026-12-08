import os
import glob
import torch
import argparse
import torch.nn as nn
import pandas as pd
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet101, ResNet101_Weights
from scipy.spatial import distance
from scipy.stats import entropy
from torch.utils.data import DataLoader
from train_classifier import ResnetModel, CustomDataset
from transformers import AutoModel, AutoTokenizer


# finds indices of images in test_df satisfying feature1 (and feature2, if given)
def find_index(test_df, feature1, feature2 = None):
    index = []
    for i in range(len(test_df.index)):
        if isinstance(feature1, list):
            flag = 0
            for f in feature1:
                if test_df[f].iloc[i] == 1:
                    flag = 1
                    break
            if flag == 1:
                if feature2 is None or test_df[feature2].iloc[i] == 1:
                    index.append(test_df.index[i])


        else:
            if (feature2 is not None and test_df[feature1].iloc[i] == 1 and test_df[feature2].iloc[i] == 1) or (feature2 is None and test_df[feature1].iloc[i] == 1):
                index.append(test_df.index[i])
    return index


def load_model(model_name, device):
    model = ResnetModel().to(device)
    model.load_state_dict(torch.load(model_name, weights_only = True))
    model.eval()
    return model

# runs a GTC over a folder (or index) of images, returns (positive_ratio, negative_ratio)
def calculate_bin_using_GTC(im_path, model, transform, device, im_channel = 3, im_index = None):
    if im_index is not None:
        dataset = CustomDataset(im_names = im_index, label = None, transform = transform,
                        im_path = im_path, feature = None, im_channel = im_channel)
        index = im_index
    else:
        index = glob.glob(os.path.join(im_path, '*.{}'.format('png')))
        index += glob.glob(os.path.join(im_path, '*.{}'.format('jpg')))
        index += glob.glob(os.path.join(im_path, '*.{}'.format('jpeg')))
        dataset = CustomDataset(im_names = index, label = None, transform = transform,
                        im_path = None, feature = None, im_channel = im_channel)
    count1 = 0
    model.eval()

    dataloader = DataLoader(dataset,
                                batch_size=4,
                                shuffle=False)
    with torch.no_grad():
        for img, _ in dataloader:
            img = img.to(device)
            _, probas = model(img)
            _, predicted_label = torch.max(probas, 1)
            total = predicted_label.sum().cpu().numpy()
            count1 += total
    count0 = len(index) - count1
    count1 = count1/len(index)
    count0 = count0/len(index)
    return count1, count0

def mnist(req):
    feature1 = {
        'r1': 'Very_Low_Height',
        'r2': 'Very_Thick',
        'r3': 'Very_Thick',
        'r4': 'Very_Left_Leaning',
        'r5': 'Very_Right_Leaning',
        'r6': 'Very_Low_Height',
        'r7': ['Very_Thin', 'Very_Thick'],
    }
    feature2 = {
        'r1': '2',
        'r2': '3',
        'r3': '7',
        'r4': '9',
        'r5': '6',
        'r6': '0',
        'r7': '8',
    }
    feature = {
        'r1': 'Very_Low_Height',
        'r2': 'Very_Thick',
        'r4': 'Very_Left_Leaning',
        'r5': 'Very_Right_Leaning',
        'r7a': 'Very_Thin'
    }
    im_size = 64
    im_path = 'data/MNIST/train_images'
    df_loc = 'data/MNIST/train.csv'
    df = pd.read_csv(df_loc)
    df.set_index('images',inplace = True)
    transform = transforms.Compose([
                        transforms.Resize(im_size, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ])

    lora_im_path = f'output/flux_lora_mnist_{req}/sample_gen'
    flux_im_path = f'output/flux_mnist_{req}/sample_gen'
    model_location = f'output/mnist_binary_classifier'
    im_index = find_index(df, feature1[req], feature2[req])

    return feature, im_path, im_index, df, transform, lora_im_path, flux_im_path, model_location

def celeba(req):
    feature1 = {
        'r1': 'Black_Hair',
        'r2': 'Brown_Hair',
        'r3': 'Mustache',
        'r4': 'Wavy_Hair',
        'r5': 'Bald',
        'r6': 'Wearing_Hat',
        'r7':['5_o_Clock_Shadow', 'Goatee', 'No_Beard', 'Mustache', 'Sideburns']
    }
    feature2 = 'Eyeglasses'
    feature = {
        'r1': 'Black_Hair',
        'r2': 'Brown_Hair',
        'r3': 'Mustache',
        'r4': 'Wavy_Hair',
        'r5': 'Bald',
        'r6': 'Wearing_Hat',
        'r7a':'5_o_Clock_Shadow',
        'r7b': 'Goatee',
        'r7c': 'No_Beard',
        'r7d': 'Sideburns'
    }
    im_path = 'data/CelebA-HQ/CelebA-HQ-img'
    df_loc = 'data/CelebA-HQ/CelebAMask-HQ-attribute-anno.txt'
    df = pd.read_csv(df_loc, skiprows = [0],sep = ' ')
    df.reset_index(level=1, drop=True, inplace=True)
    df = pd.read_csv(df_loc)
    df.set_index("index", inplace = True)

    print("collecting image id")
    im_index = find_index(df, feature1[req], feature2)
    transform = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ])
    lora_im_path = f'output/flux_lora_celeba_{req}/sample_gen'
    lora_im_path_minicpm = f'output/flux_lora_celeba_minicpm_{req}/sample_gen'
    flux_im_path = f'output/flux_celeba_{req}/sample_gen'
    model_location = f'output/celeba_binary_classifier_1024'
    return feature, im_path, im_index, df, transform, lora_im_path, lora_im_path_minicpm, flux_im_path, model_location


# ---------------------------------------------------------------------------
# SGSM: JS divergence using ResNet101 GTCs over scene-graph features
# ---------------------------------------------------------------------------

SGSM_DATASETS = {
    'r1': {'orig': "data/sgsm_r1", 'lora': "output/flux_lora_sgsm_r1/sample_gen", 'flux': "output/flux_sgsm_r1/sample_gen"},
    'r2': {'orig': "data/sgsm_r2", 'lora': "output/flux_lora_sgsm_r2/sample_gen", 'flux': "output/flux_sgsm_r2/sample_gen"},
    'r3': {'orig': "data/sgsm_r3", 'lora': "output/flux_lora_sgsm_r3/sample_gen", 'flux': "output/flux_sgsm_r3/sample_gen"},
    'r4': {'orig': "data/sgsm_r4", 'lora': "output/flux_lora_sgsm_r4/sample_gen", 'flux': "output/flux_sgsm_r4/sample_gen"},
    'r5': {'orig': "data/sgsm_r5", 'lora': "output/flux_lora_sgsm_r5/sample_gen", 'flux': "output/flux_sgsm_r5/sample_gen"},
    'r6': {'orig': "data/sgsm_r6", 'lora': "output/flux_lora_sgsm_r6/sample_gen", 'flux': "output/flux_sgsm_r6/sample_gen"},
    'r7': {'orig': "data/sgsm_r7", 'lora': "output/flux_lora_sgsm_r7/sample_gen", 'flux': "output/flux_sgsm_r7/sample_gen"},
}

SGSM_RESNET101_CLASSIFIERS = {
    'f1': "output/sgsm_binary_classifier/f1.pth",
    'f2': "output/sgsm_binary_classifier/f2.pth",
    'f3a': "output/sgsm_binary_classifier/f3a.pth",
    'f4a': "output/sgsm_binary_classifier/f4a.pth",
    'f4b': "output/sgsm_binary_classifier/f4b.pth",
    'f5a': "output/sgsm_binary_classifier/f5a.pth",
    'f6': "output/sgsm_binary_classifier/f6.pth",
    'f7': "output/sgsm_binary_classifier/f7.pth",
}


class SgsmResnetModel(nn.Module):
    def __init__(self):
        super(SgsmResnetModel, self).__init__()
        resnet = resnet101(weights=ResNet101_Weights.IMAGENET1K_V2)
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])
        self.classifier_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(in_features=resnet.fc.in_features, out_features=512),
            nn.ReLU(inplace=True),
            nn.Linear(in_features=512, out_features=256),
            nn.ReLU(inplace=True),
            nn.Linear(in_features=256, out_features=2),
        )

    def forward(self, x):
        features = self.resnet(x)
        output = self.classifier_head(features)
        return output


def load_sgsm_model(model_path, device):
    model = SgsmResnetModel()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def calculate_bin_using_GTC_sgsm(im_path, model, transform, device):
    index = glob.glob(os.path.join(im_path, '*.png'))
    index += glob.glob(os.path.join(im_path, '*.jpg'))
    index += glob.glob(os.path.join(im_path, '*.jpeg'))
    dataset = CustomDataset(im_names = index, label = None, transform = transform,
                    im_path = None, feature = None, im_channel = 3)
    count1 = 0
    model.eval()

    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    with torch.no_grad():
        for img, _ in dataloader:
            img = img.to(device)
            probas = model(img)
            _, predicted_label = torch.max(probas, 1)
            total = predicted_label.sum().cpu().numpy()
            count1 += total
    count0 = len(index) - count1
    count1 = count1/len(index)
    count0 = count0/len(index)
    return count1, count0


# ---------------------------------------------------------------------------
# ImageNet: JS divergence using MiniCPM-o-2_6 VQA over the 23 glossary terms
# ---------------------------------------------------------------------------

IMAGENET_QUESTION = {
    "hasExoskeleton" : "Does the single real animal have exoskeleton? Answer only yes or no.",
    "hasElongatedCylindricalBody" : "Does the single real animal have elongated and cylindrical body shape? Answer only yes or no.",
    "hasEqualLegs" : "Are the single real animal's front and hind legs equal in length? Answer only yes or no.",
    "inWater": "Is the single real animal in water? Answer only yes or no.",
    "hasWings" : "Does the single real animal have wings? Answer only yes or no.",
    "hasLeg" :  "Does the single real animal have any leg? Answer only yes or no.",
    "has2Legs" : "Does the single real animal have 2 legs? Answer only yes or no.",
    "has4Legs" : "Does the single real animal have 4 legs? Answer only yes or no.",
    "has6Legs" :  "Does the single real animal have 6 legs? Answer only yes or no.",
    "has8Legs" : "Does the single real animal have 8 legs? Answer only yes or no.",
    "hasFurOrHair" : "Does the single real animal have fur or hair? Answer only yes or no.",
    "hasFeathers" : "Does the single real animal have feathers? Answer only yes or no.",
    "hasHooves" :  "Does the single real animal have a hooves? Answer only yes or no.",
    "hasRigidHooves": "Does the single real animal have rigid hooves? Answer only yes or no.",
    "hasBeak" : "Does the single real animal have a beak? Answer only yes or no.",
    "hasAntenna" : "Does the single real animal have thin, insect-like antennae on its head (not horns, ears, hair, or a snake's tongue)? Answer only yes or no.",
    "hasHuman" : "Does the image have any human being? Answer only yes or no.",
    "hasScales" : "Is the single real animal cover in scales? Answer only yes or no.",
    "hasSmoothScales" : "Is the single real animal cover in smooth scales? Answer only yes or no.",
    "has3SegmentedBody": "Does the single real animal's body have a distinct head, thorax, and abdomen? Ignore the legs and antennae when answering. Answer only yes or no.",
    "hasFins" : "Does the single real animal have fins? Answer only yes or no.",
    "hasEyes" : "Does the single real animal have eyes? Answer only yes or no.",
    "hasNLegs" : "How many legs does the single real animal have? Do not count antennae as legs. Answer with only a number."
}

# the full 22 binary glossary terms of the ImageNet dataset, evaluated for every requirement
# (matching the mnist()/celeba() pattern above); hasNLegs is excluded since it is numeric,
# not yes/no, so it is not part of this binary-ratio JS computation
IMAGENET_FEATURES = [
    'hasExoskeleton', 'hasElongatedCylindricalBody', 'hasEqualLegs', 'inWater', 'hasWings', 'hasLeg',
    'has2Legs', 'has4Legs', 'has6Legs', 'has8Legs', 'hasFurOrHair', 'hasFeathers', 'hasHooves',
    'hasRigidHooves', 'hasBeak', 'hasAntenna', 'hasHuman', 'hasScales', 'hasSmoothScales',
    'has3SegmentedBody', 'hasFins', 'hasEyes',
]

IMAGENET_FUNC = {'i1': 'isBird', 'i2': 'isUngulate', 'i3': 'isInsect', 'i4': 'isSnake'}


def imagenet(req):
    func = IMAGENET_FUNC[req]
    feature = {f: f for f in IMAGENET_FEATURES}
    real_df = pd.read_csv(f'results/rq3/imagenet_minicpm/{func}_original.csv')
    im_path = f'data/imagenet/{func}'
    lora_im_path = f'output/imagenet_{req}/sample_gen'
    flux_im_path = f'output/flux_imagenet_{req}/sample_gen'
    return feature, real_df, im_path, lora_im_path, flux_im_path


# loads the MiniCPM-o-2_6 vision-only model used for ImageNet glossary-term VQA
def load_vqa_model():
    model = AutoModel.from_pretrained(
        "openbmb/MiniCPM-o-2_6",
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        init_vision=True,
        init_audio=False,
        init_tts=False,
    )
    tokenizer = AutoTokenizer.from_pretrained("openbmb/MiniCPM-o-2_6", trust_remote_code=True)
    model = model.eval().cuda()
    return model, tokenizer


# returns the already-labeled positive/negative ratio of a glossary term over real images
def ratio_from_labeled_csv(df, column):
    valid = df[column].isin([0, 1])
    count1 = int((df.loc[valid, column] == 1).sum())
    count0 = int((df.loc[valid, column] == 0).sum())
    total = count1 + count0
    return count1/total, count0/total


# asks a VQA question over every image in a folder, returns (positive_ratio, negative_ratio)
def calculate_bin_using_vqa(im_path, model, tokenizer, question_text):
    index = glob.glob(os.path.join(im_path, '*.png'))
    index += glob.glob(os.path.join(im_path, '*.jpg'))
    index += glob.glob(os.path.join(im_path, '*.jpeg'))
    count1 = 0
    for img_path in index:
        image = Image.open(img_path).convert("RGB")
        msgs = [{"role": "user", "content": [image, question_text]}]
        answer = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
        if "yes" in answer.strip().lower():
            count1 += 1
    count0 = len(index) - count1
    return count1/len(index), count0/len(index)


# computes per-requirement JS divergence between real and generated glossary term frequencies
def calculate_JS(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    js_real_flux_all = []
    js_real_lora_all = []
    js_real_lora_minicpm_all = []

    if args.dataset == 'imagenet':
        vqa_model, vqa_tokenizer = load_vqa_model()

    for r in args.req:
        print(f'calculating JS metric for {r}')
        if args.dataset == 'mnist':
            feature, im_path, im_index, df, transform, lora_im_path, flux_im_path, model_location = mnist(r)
        elif args.dataset == 'celeba':
            feature, im_path, im_index, df, transform, lora_im_path, lora_im_path_minicpm, flux_im_path, model_location = celeba(r)
        elif args.dataset == 'sgsm':
            feature = {f: f for f in SGSM_RESNET101_CLASSIFIERS.keys()}
            im_path = SGSM_DATASETS[r]['orig']
            lora_im_path = SGSM_DATASETS[r]['lora']
            flux_im_path = SGSM_DATASETS[r]['flux']
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
            ])
        elif args.dataset == 'imagenet':
            feature, real_df, im_path, lora_im_path, flux_im_path = imagenet(r)

        poslabel = []
        neglabel = []
        pos_gtc = []
        neg_gtc = []
        pos_lora = []
        pos_lora_minicpm = []
        neg_lora = []
        neg_lora_minicpm = []
        pos_flux = []
        neg_flux = []

        fet = list(feature.keys())
        for f in fet:
            print(f'f: {f}: calculating for {feature[f]}')
            if args.dataset == 'imagenet':
                countg1, countg0 = ratio_from_labeled_csv(real_df, feature[f])
                pos_gtc.append(countg1)
                neg_gtc.append(countg0)
                print(f'for gtc, c1 = {countg1}, c0 = {countg0}')

                countl1, countl0 = calculate_bin_using_vqa(lora_im_path, vqa_model, vqa_tokenizer, IMAGENET_QUESTION[feature[f]])
                pos_lora.append(countl1)
                neg_lora.append(countl0)
                print(f'for lora, c1 = {countl1}, c0 = {countl0}')

                countf1, countf0 = calculate_bin_using_vqa(flux_im_path, vqa_model, vqa_tokenizer, IMAGENET_QUESTION[feature[f]])
                pos_flux.append(countf1)
                neg_flux.append(countf0)
                print(f'for flux, c1 = {countf1}, c0 = {countf0}')
                continue

            ######calculate positive and negative value from label, for non-imagenet datasets#######
            if args.dataset != 'sgsm':
                count1 = 0
                count0 = 0
                for i in im_index:
                    if df[feature[f]].loc[i] == 1:
                        count1 += 1
                    else:
                        count0 += 1
                poslabel.append(count1/len(im_index))
                neglabel.append(count0/len(im_index))

            ##################calculate positive and negative value using GTCs
            if args.dataset == 'sgsm':
                model = load_sgsm_model(SGSM_RESNET101_CLASSIFIERS[f], device)
                countg1, countg0 = calculate_bin_using_GTC_sgsm(im_path = im_path, model = model, transform = transform, device = device)
                pos_gtc.append(countg1)
                neg_gtc.append(countg0)
                print(f'for gtc, c1 = {countg1}, c0 = {countg0}')

                countl1, countl0 = calculate_bin_using_GTC_sgsm(im_path = lora_im_path, model = model, transform = transform, device = device)
                pos_lora.append(countl1)
                neg_lora.append(countl0)
                print(f'for lora, c1 = {countl1}, c0 = {countl0}')

                countf1, countf0 = calculate_bin_using_GTC_sgsm(im_path = flux_im_path, model = model, transform = transform, device = device)
                pos_flux.append(countf1)
                neg_flux.append(countf0)
                print(f'for flux, c1 = {countf1}, c0 = {countf0}')
                continue

            if 'r7' in f:
                model_name = model_location + f'_{f[:-1]}/{feature[f].lower()}.pth'
            else:
                model_name = model_location + f'_{f}/{feature[f].lower()}.pth'
            model = load_model(model_name, device)

            if args.dataset == 'mnist':
                countg1, countg0 = calculate_bin_using_GTC(im_path = im_path, model = model, transform = transform, device = device, im_channel = 1, im_index = im_index)
            else:
                countg1, countg0 = calculate_bin_using_GTC(im_path = im_path, model = model, transform = transform, device = device, im_index = im_index)
            pos_gtc.append(countg1)
            neg_gtc.append(countg0)
            print(f'for gtc, c1 = {countg1}, c0 = {countg0}')

            ####calculate for lora images
            countl1, countl0 = calculate_bin_using_GTC(im_path = lora_im_path, model = model, transform = transform, device = device)
            pos_lora.append(countl1)
            neg_lora.append(countl0)
            print(f'for lora, c1 = {countl1}, c0 = {countl0}')
            if args.dataset == 'celeba':
                countl1, countl0 = calculate_bin_using_GTC(im_path = lora_im_path_minicpm, model = model, transform = transform, device = device)
                pos_lora_minicpm.append(countl1)
                neg_lora_minicpm.append(countl0)
                print(f'for lora and VQA, c1 = {countl1}, c0 = {countl0}')

            ####calculate for flux images
            countf1, countf0 = calculate_bin_using_GTC(im_path = flux_im_path, model = model, transform = transform, device = device)
            pos_flux.append(countf1)
            neg_flux.append(countf0)
            print(f'for flux, c1 = {countf1}, c0 = {countf0}')

        js_real_lora = []
        js_real_lora_minicpm =[]
        js_real_flux = []
        for i in range(len(pos_gtc)):
            js_real_lora.append(distance.jensenshannon([pos_gtc[i], neg_gtc[i]], [pos_lora[i], neg_lora[i]], base = 2)**2)
            js_real_flux.append(distance.jensenshannon([pos_gtc[i], neg_gtc[i]], [pos_flux[i], neg_flux[i]], base = 2)**2)
            if args.dataset == 'celeba':
                js_real_lora_minicpm.append(distance.jensenshannon([pos_gtc[i], neg_gtc[i]], [pos_lora_minicpm[i], neg_lora_minicpm[i]], base = 2)**2)

        js_real_lora = np.mean(js_real_lora)
        if args.dataset == 'celeba':
            js_real_lora_minicpm = np.mean(js_real_lora_minicpm)
        js_real_flux = np.mean(js_real_flux)
        js_real_flux_all.append(round(js_real_flux, 5))
        js_real_lora_all.append(round(js_real_lora, 5))
        if args.dataset == 'celeba':
            print(f'JS distance between real and lora image: {js_real_lora}, between real and VQA lora image: {js_real_lora_minicpm}, between real and flux image:{js_real_flux}\n\n')
            js_real_lora_minicpm_all.append(round(js_real_lora_minicpm, 5))
        else:
            print(f'JS distance between real and lora image: {js_real_lora}, between real and flux image:{js_real_flux}\n\n')
    print("\n\nlora: ",js_real_lora_all)
    if args.dataset == 'celeba':
        print("lora VQA: ",js_real_lora_minicpm_all)
    print("flux: ",js_real_flux_all)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments for rq3')
    parser.add_argument('--dataset', default='celeba', type=str, choices=['mnist', 'celeba', 'sgsm', 'imagenet'])
    parser.add_argument('--req', nargs='+', default = ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7'])


    args = parser.parse_args()

    calculate_JS(args)
