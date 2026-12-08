import os
import re
import csv
import time
import torch
import torch.nn as nn
import torchvision
import argparse
import random
from tqdm import tqdm
import pandas as pd
import json
from pathlib import Path
from torch.utils.data import DataLoader
from diffusers import FluxPipeline

from train_classifier import ResnetModel, CustomDataset
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet101, ResNet101_Weights
from transformers import AutoModel, AutoTokenizer


# computes the indices of images in test_df satisfying feature1 (and feature2, if given)
def find_r_data(test_df, feature1, feature2 = None):
    pos = []
    for i in range(len(test_df.index)):
        if isinstance(feature1, list):
            flag = 0
            for f in feature1:
                if test_df[f].iloc[i] == 1:
                    flag = 1
                    break
            if flag == 1:
                if feature2 is None or test_df[feature2].iloc[i] == 1:
                    pos.append(test_df.index[i])

        else:
            if feature2 is not None and test_df[feature1].iloc[i] == 1 and test_df[feature2].iloc[i] == 1:
                pos.append(test_df.index[i])
            elif feature2 is None and test_df[feature1].iloc[i] == 1:
                pos.append(test_df.index[i])

    print("\ntotal number of data: ", len(test_df.index))
    print('total number of pos data for ', feature1," and ", feature2, ": ", len(pos))

    return pos

# runs GTC model(s) over a dataloader and reports precondition match statistics
def compute_match(dataloader, model1, model2, device, feature1=None, feature2=None):
    sample_size = 0
    correct = 0
    at_least_one_positive_match = 0
    at_least_one_prediction_positive = 0
    mismatch = []

    img_list = []
    pred1 = []
    pred2 = []
    labels1 = []
    labels2 = []

    is_multi_model1 = isinstance(model1, list)

    with torch.no_grad():
        for images, data in dataloader:
            images = images.to(device)
            labels, img_index = data
            img_list.extend(img_index)

            if is_multi_model1:
                label1_list = []
                for f in range(len(model1)):
                    if feature1 is not None:
                        label = labels[feature1[f]]
                    else:
                        label = torch.ones(images.shape[0])
                    label1_list.append(label.to(device))
                for i in range(images.shape[0]):
                    labels1.append([label1_list[j][i].item() for j in range(len(model1))])
            else:
                if feature1 is not None:
                    label1 = labels[feature1]
                else:
                    label1 = torch.ones(images.shape[0])
                label1 = label1.to(device)
                labels1.extend(label1.tolist())

            if feature2 is not None:
                label2 = labels[feature2]
            else:
                label2 = torch.ones(images.shape[0])
            label2 = label2.to(device)
            labels2.extend(label2.tolist())

            if is_multi_model1:
                preds1 = []
                for m in model1:
                    _, probas = m(images)
                    _, pred = torch.max(probas, 1)
                    preds1.append(pred)
                    pred1.append(pred.tolist())
            else:
                _, probas1 = model1(images)
                _, predicted_labels1 = torch.max(probas1, 1)
                pred1.extend(predicted_labels1.tolist())

            if model2 is not None:
                _, probas2 = model2(images)
                _, predicted_labels2 = torch.max(probas2, 1)
                pred2.extend(predicted_labels2.tolist())

            for i in range(images.shape[0]):
                sample_size += 1
                is_exact_match = True
                has_positive_match = False
                has_positive_prediction = False

                if is_multi_model1:
                    for j in range(len(model1)):
                        pred_val = preds1[j][i].item()
                        label_val = label1_list[j][i].item()

                        if pred_val != label_val:
                            is_exact_match = False
                        if pred_val == 1:
                            has_positive_prediction = True
                        if pred_val == 1 and label_val == 1:
                            has_positive_match = True
                else:
                    pred_val = predicted_labels1[i].item()
                    label_val = label1[i].item()
                    is_exact_match = (pred_val == label_val)
                    has_positive_prediction = (pred_val == 1)
                    has_positive_match = (pred_val == 1 and label_val == 1)

                if model2 is not None:
                    if predicted_labels2[i] != label2[i]:
                        is_exact_match = False
                        has_positive_match = False
                        has_positive_prediction = False

                if is_exact_match:
                    correct += 1
                else:
                    if is_multi_model1 and feature1 is None and has_positive_prediction:
                        correct += 1
                    else:
                        mismatch.append(img_index[i])
                if has_positive_match:
                    at_least_one_positive_match += 1
                if has_positive_prediction:
                    at_least_one_prediction_positive += 1

    print(f'Total samples: {sample_size}')
    print(f'All-feature exact matches: {correct}')
    print(f'At least one feature with positive match: {at_least_one_positive_match}')
    print(f'At least one feature with prediction = 1: {at_least_one_prediction_positive}')

    return (
        correct / sample_size,
        mismatch,
        img_list,
        pred1,
        pred2,
        labels1,
        labels2,
        at_least_one_positive_match / sample_size,
        at_least_one_prediction_positive / sample_size,
    )


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# loads test/generated dataloaders and GTC models for an MNIST requirement
def mnist(req, flag = True, turn = None, isSingleLora = False, isReqDataOnly = False):
    im_size = 64
    batch_size = 64
    transform = transforms.Compose([
                        transforms.Resize(im_size, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ])
    if flag:
        test_label_path = 'data/MNIST/original_test_data_for_requirements.csv'
        test_df = pd.read_csv(test_label_path)
        test_df = test_df.set_index('images')
        im_path = 'data/MNIST/test_images'
        feature_name = {
            'r1': 'Very_Low_Height',
            'r2': 'Very_Thick',
            'r3': 'Very_Thick',
            'r4': 'Very_Left_Leaning',
            'r5': 'Very_Right_Leaning',
            'r6': 'Very_Low_Height',
            'r7': ['Very_Thin', 'Very_Thick'],
        }
        digit = {
        'r1': '2',
        'r2': '3',
        'r3': '7',
        'r4': '9',
        'r5': '6',
        'r6': '0',
        'r7': '8',
        }
        feature1 = feature_name[req]
        feature2 = digit[req]
        im_names = find_r_data(test_df, feature1, feature2)
        print("length of test dataset: ", len(im_names))
        ori_dataset = CustomDataset(im_names = im_names, label = test_df, transform = transform,
                    im_path = im_path, feature = None, im_channel = 1)

        ori_dataloader = DataLoader(ori_dataset,
                                    batch_size=batch_size,
                                    shuffle=True)
        gen_dataloader = None

        if isinstance(feature_name[req], list):
            model1 = []
            for i in feature_name[req]:
                model1_location = f'output/mnist_binary_classifier_{req}/{i.lower()}.pth'
                md = ResnetModel().to(device)
                md.load_state_dict(torch.load(model1_location, weights_only = True))
                md.eval()
                model1.append(md)
        else:
            model1_location = f'output/mnist_binary_classifier_{req}/{feature_name[req].lower()}.pth'
            model1 = ResnetModel().to(device)
            model1.load_state_dict(torch.load(model1_location, weights_only = True))
            model1.eval()

        model2_location = f'output/mnist_binary_classifier_{req}/{digit[req]}.pth'

        model2 = ResnetModel().to(device)
        model2.load_state_dict(torch.load(model2_location, weights_only = True))

        model2.eval()

    else:
        start = turn * 100
        end = turn * 100 + 100
        im_names = [f'{i}.png' for i in range(start, end)]

        if isSingleLora:
            im_path = f"output/flux_lora_mnist_all_data/{req}"
        else:
            im_path = f'output/flux_lora_mnist_{req}/sample_gen'

        gen_dataset = CustomDataset(im_names = im_names, label = None, transform = transform,
                    im_path = im_path, feature = None, im_channel = 1)

        gen_dataloader = DataLoader(gen_dataset,
                                        batch_size=batch_size,
                                        shuffle=True)
        ori_dataloader = None

        model1 = None
        model2 = None
        feature1 = None
        feature2 = None

    return ori_dataloader, gen_dataloader, model1, model2, feature1, feature2


# loads test/generated dataloaders and GTC models for a CelebA-HQ requirement
def celeba(req, flag = True, turn = None):
    im_size = 1024
    batch_size = 32
    transform = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ])
    feature_name = {
        'r1':'Black_Hair',
        'r2':'Brown_Hair',
        'r3':'Mustache',
        'r4':'Wavy_Hair',
        'r5':'Bald',
        'r6':'Wearing_Hat',
        'r7':['5_o_Clock_Shadow', 'Goatee', 'No_Beard', 'Mustache', 'Sideburns'],
    }

    model2_location = f'output/celeba_binary_classifier_1024_{req}/eyeglasses.pth'

    if flag:
        im_path = 'data/CelebA-HQ/CelebA-HQ-img'
        test_label_path = 'data/CelebA-HQ/CelebAMask-HQ-attribute-anno-test.csv'

        test_df = pd.read_csv(test_label_path)
        test_df = test_df.set_index('images')

        feature1 = feature_name[req]
        feature2 = 'Eyeglasses'
        im_names = find_r_data(test_df, feature1, feature2)

        ori_dataset = CustomDataset(im_names = im_names, label = test_df, transform = transform,
                im_path = im_path, feature = None, im_channel = 3)

        ori_dataloader = DataLoader(ori_dataset,
                                    batch_size=batch_size,
                                    shuffle=True)

        if isinstance(feature_name[req], list):
            model1 = []
            for i in feature_name[req]:
                model1_location = f'output/celeba_binary_classifier_1024_{req}/{i.lower()}.pth'
                md = ResnetModel().to(device)
                md.load_state_dict(torch.load(model1_location, weights_only = True))
                md.eval()
                model1.append(md)
        else:
            model1_location = f'output/celeba_binary_classifier_1024_{req}/{feature_name[req].lower()}.pth'
            model1 = ResnetModel().to(device)
            model1.load_state_dict(torch.load(model1_location, weights_only = True))
            model1.eval()

        model2 = ResnetModel().to(device)
        model2.load_state_dict(torch.load(model2_location, weights_only = True))

        model2.eval()

        gen_dataloader = None
        gen_dataloader_vqa = None

    else:
        start = turn * 100
        end = turn * 100 + 100
        im_names = [f'{i}.png' for i in range(start, end)]

        im_path_vqa = f'output/flux_lora_celeba_minicpm_{req}/sample_gen'
        im_path = f'output/flux_lora_celeba_{req}/sample_gen'
        gen_dataset = CustomDataset(im_names = im_names, label = None, transform = transform,
                    im_path = im_path, feature = None, im_channel = 1)

        gen_dataloader = DataLoader(gen_dataset,
                                        batch_size=batch_size,
                                        shuffle=True)
        gen_dataset_vqa = CustomDataset(im_names = im_names, label = None, transform = transform,
                    im_path = im_path_vqa, feature = None, im_channel = 1)

        gen_dataloader_vqa = DataLoader(gen_dataset_vqa,
                                        batch_size=batch_size,
                                        shuffle=True)
        ori_dataloader = None
        model1 = None
        model2 = None
        feature1 = None
        feature2 = None

    return ori_dataloader, gen_dataloader, gen_dataloader_vqa, model1, model2, feature1, feature2


# computes precondition match for MNIST/CelebA-HQ requirements over test and generated data
def main(args):
    print("is singleLora: ",args.isSingleLora)
    print('calculating for ', args.dataset)
    req = args.req
    dataset = args.dataset
    sampling_epoch = args.num_sampling_epoch

    test_score = []
    gen_score = []
    test_mismatch = []
    if dataset == 'celeba':
        gen_score_vqa = []
    results = {}
    for r in req:
        print(f'Starting calculation for requirement {r}')
        results[r] = {}
        if dataset =='mnist':
            ori_dataloader, _, model1, model2, feature1, feature2 = mnist(r)
        elif dataset == 'celeba':
            ori_dataloader, _, _, model1, model2, feature1, feature2 = celeba(r)

        print(f"Calculating success rate over testing dataset for {r}.")
        ori_score, mismatch_index, ori_img_index, ori_pred1, ori_pred2, ori_labels1, ori_labels2, ori_at_least_one_positive_match, ori_at_least_one_prediction_positive = compute_match(dataloader = ori_dataloader, model1 = model1,
                                model2 = model2, device = device, feature1 = feature1, feature2 = feature2)

        test_score.append(ori_score*100)
        test_mismatch.append(mismatch_index)

        score = []
        print(f"Calculating success rate over generated images for {r}.")
        img_in = []
        pred1 = []
        pred2 = []
        if dataset == 'celeba':
            score_vqa = []
            img_in_vqa = []
            pred1_vqa = []
            pred2_vqa = []
        for i in range(sampling_epoch):
            print(f'generating image for turn {i+1} for {r}')

            print("score calculation")
            if dataset =='mnist':
                 _, gen_dataloader, _, _, _, _ = mnist(r, flag = False, turn = i, isSingleLora = args.isSingleLora)
            elif dataset == 'celeba':
                _, gen_dataloader, gen_dataloader_vqa, _, _, _, _ = celeba(r, flag = False, turn = i)
            generated_score, mismatch_index, gen_img_index, gen_pred1, gen_pred2, _, _, _, _ = compute_match(dataloader = gen_dataloader, model1 = model1,
                            model2 = model2, device = device)
            score.append(generated_score*100)
            img_in.extend(gen_img_index)
            pred1.extend(gen_pred1)
            pred2.extend(gen_pred2)
            if dataset == 'celeba':
                generated_score_vqa, mismatch_index_vqa, gen_img_index_vqa, gen_pred1_vqa, gen_pred2_vqa, _, _, _, _ = compute_match(dataloader = gen_dataloader_vqa, model1 = model1,
                            model2 = model2, device = device)
                score_vqa.append(generated_score_vqa*100)
                img_in_vqa.extend(gen_img_index_vqa)
                pred1_vqa.extend(gen_pred1_vqa)
                pred2_vqa.extend(gen_pred2_vqa)

        gen_score.append(score)
        if dataset == 'celeba':
            gen_score_vqa.append(score_vqa)
            if isinstance(feature1, list):
                for i, feat in enumerate(feature1):
                    results[r][feat] = {
                        'test_pred': ori_pred1[i],
                        'test_image_paths': ori_img_index,
                        'test_labels': ori_labels1[i],
                        'test_at_least_one_positive_match': ori_at_least_one_positive_match,
                        'test_at_least_one_prediction_positive': ori_at_least_one_prediction_positive,
                        'gen_pred': pred1[i],
                        'gen_pred_vqa': pred1_vqa[i]
                    }
                results[r]['gen_image_paths'] = img_in
                results[r]['gen_image_paths_vqa'] = img_in_vqa
            else:
                results[r][feature1] = {
                    'test_pred': ori_pred1,
                    'test_image_paths': ori_img_index,
                    'test_labels': ori_labels1,
                    'gen_pred': pred1,
                    'gen_image_paths': img_in,
                    'gen_pred_vqa': pred1_vqa,
                    'gen_image_paths_vqa': img_in_vqa
                }
            results[r][feature2] = {
                    'test_pred': ori_pred2,
                    'test_labels': ori_labels2,
                    'gen_pred': pred2,
                    'gen_pred_vqa': pred2_vqa,
                }
        else:
            if isinstance(feature1, list):
                for i, feat in enumerate(feature1):
                    results[r][feat] = {
                        'test_pred': ori_pred1[i],
                        'test_image_paths': ori_img_index,
                        'test_labels': ori_labels1[i],
                        'test_at_least_one_positive_match': ori_at_least_one_positive_match,
                        'test_at_least_one_prediction_positive': ori_at_least_one_prediction_positive,
                        'gen_pred': pred1[i],
                        'gen_image_paths': img_in
                    }
            else:
                results[r][feature1] = {
                    'test_pred': ori_pred1,
                    'test_image_paths': ori_img_index,
                    'test_labels': ori_labels1,
                    'gen_pred': pred1,
                    'gen_image_paths': img_in
                }
            results[r][feature2] = {
                    'test_pred': ori_pred2,
                    'test_labels': ori_labels2,
                    'gen_pred': pred2,
                }

    print(f'Success rate over test dataset: {test_score}')

    print(f'Success rate over generated images:')
    print(gen_score)
    if dataset == 'celeba':
        print(f'Success rate over generated images for vqa data:')
        print(gen_score_vqa)
    print(f'\n\nmismatch from test set: {test_mismatch}')
    with open(f"output/rq1_{args.dataset}.json", "w") as f:
        json.dump(results, f, indent=4)


# ---------------------------------------------------------------------------
# SGSM: precondition match using ResNet101 GTCs over scene-graph features
# ---------------------------------------------------------------------------

class GeneratedDataset:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.images = [self.data_dir / img for img in os.listdir(data_dir) if img.endswith('.png')]
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path)
        img = self.transform(img)
        return img

    def get_image_path(self, idx):
        return self.images[idx]


SGSM_REQUIREMENTS_FEATURES = {
    "r1": ["f1"],
    "r2": ["f2"],
    "r3": ["f3a", "f3b"],
    "r4": ["f4a", "f4b"],
    "r5": ["f5a", "f5b"],
    "r6": ["f6"],
    "r7": ["f7"]
}


class TestDataset:
    def __init__(self, csv_path: Path, requirement: str):
        self.data = pd.read_csv(csv_path)
        self.features = SGSM_REQUIREMENTS_FEATURES[requirement]
        self.pos = self.data[self.data[self.features].eq(1).all(axis=1)]
        self.neg = self.data[self.data[self.features].eq(0).any(axis=1)]
        max_len = min(len(self.pos), len(self.neg))
        print(f"Requirement {requirement} has {len(self.pos)} positive samples and {len(self.neg)} negative samples. Using {max_len} samples.")
        self.images = self.pos['images'].tolist()[:max_len] + self.neg['images'].tolist()[:max_len]
        self.labels = [1]*max_len + [0]*max_len
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path)
        img = self.transform(img)
        return img, self.labels[idx]

    def get_image_path(self, idx):
        return self.images[idx]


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

SGSM_REQUIREMENTS = {
    "r1": ["f1"],
    "r2": ["f2"],
    "r3": ["f3a", ("not","f1")],
    "r4": ["f4a", "f4b"],
    "r5": ["f5a", "f4b"],
    "r6": ["f6"],
    "r7": ["f7"]
}


# ResNet101-based GTC used for SGSM features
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


def load_sgsm_classifier(model_path, device):
    classifier = SgsmResnetModel()
    classifier.load_state_dict(torch.load(model_path, map_location=device))
    classifier = classifier.to(device)
    classifier.eval()
    return classifier


def get_predictions(model, loader, device, neg):
    preds = []
    with torch.no_grad():
        for img in tqdm(loader):
            img = img.to(device)
            output = model(img)
            pred = torch.argmax(output, dim=1).tolist()
            preds.extend(pred)
    if neg:
        preds = [1-p for p in preds]
    return preds


def get_predictions_and_labels(model, loader, device, neg):
    preds = []
    all_labels = []
    with torch.no_grad():
        for img, labels in tqdm(loader):
            img = img.to(device)
            output = model(img)
            pred = torch.argmax(output, dim=1).tolist()
            preds.extend(pred)
            all_labels.extend(labels.tolist())
    if neg:
        preds = [1-p for p in preds]
    return preds, all_labels


# splits a 0/1 prediction list into num_bins consecutive chunks and returns each chunk's match percentage
def binned_match_percentages(preds, num_bins):
    bin_size = len(preds) // num_bins
    return [100 * sum(preds[i * bin_size:(i + 1) * bin_size]) / bin_size for i in range(num_bins)]


# computes precondition match for SGSM requirements over test and generated data
def main_sgsm(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    plot_data = {"test": [], "gen": []}

    for r, features in SGSM_REQUIREMENTS.items():
        print(f"Requirement {r}")
        results[r] = {}
        test_set = TestDataset(args.test_set_path, r)
        test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, num_workers=4, shuffle=False)
        gen_set = GeneratedDataset(args.gen_set_path / f"{r}")
        gen_loader = torch.utils.data.DataLoader(gen_set, batch_size=256, num_workers=4, shuffle=False)
        features_names = []
        for f in features:
            neg = False
            if isinstance(f, tuple):
                neg = f[0] == "not"
                f = f[1]
            features_names.append(f)
            print(f"\tFeature {f}")
            b_classifier = load_sgsm_classifier(SGSM_RESNET101_CLASSIFIERS[f], device)
            test_preds, test_labels = get_predictions_and_labels(b_classifier, test_loader, device, neg)
            gen_preds = get_predictions(b_classifier, gen_loader, device, neg)
            results[r][f] = {
                'test_pred': test_preds,
                'test_labels': test_labels,
                'gen_pred': gen_preds
            }

        results[r]["req_test_labels"] = test_set.labels

        req_acc = []
        for i in range(len(results[r][features_names[-1]]['test_pred'])):
            if len(features_names) == 1:
                req_acc.append(results[r][features_names[0]]['test_pred'][i])
            else:
                all_ones = True
                for f_name in features_names[:-1]:
                    if not (results[r][f_name]['test_pred'][i] and results[r][features_names[-1]]['test_pred'][i]):
                        req_acc.append(0)
                        all_ones = False
                        break
                if all_ones:
                    req_acc.append(1)
        results[r]['req_test_pred'] = req_acc

        req_acc_gen = []
        for i in range(len(results[r][features_names[-1]]['gen_pred'])):
            if len(features_names) == 1:
                req_acc_gen.append(results[r][features_names[0]]['gen_pred'][i])
            else:
                all_ones = True
                for f_name in features_names[:-1]:
                    if not (results[r][f_name]['gen_pred'][i] and results[r][features_names[-1]]['gen_pred'][i]):
                        req_acc_gen.append(0)
                        all_ones = False
                        break
                if all_ones:
                    req_acc_gen.append(1)
        results[r]['req_acc_gen'] = req_acc_gen

        plot_data["test"].append(100 * sum(req_acc) / len(req_acc))
        plot_data["gen"].append(binned_match_percentages(req_acc_gen, args.num_sampling_epoch))

    os.makedirs("output", exist_ok=True)
    with open("output/rq1_sgsm_fulldata.json", "w") as f:
        json.dump(results, f, indent=4)
    os.makedirs("results", exist_ok=True)
    with open("results/rq1_sgsm.json", "w") as f:
        json.dump(plot_data, f, indent=4)


# ---------------------------------------------------------------------------
# ImageNet: precondition match using MiniCPM-o-2_6 VQA over 23 glossary terms
# ---------------------------------------------------------------------------

QUESTION = {
    "i1" : "Does the single real animal have feathers, wings, a beak, and two legs? Answer only yes or no.",
    "i2" : "Does the single real animal have fur or hair, hooves, and four legs? Answer only yes or no.",
    "i3" : "Does the single real animal have an exoskeleton, antennae, and six legs? Answer only yes or no.",
    "i4" : "Does the single real animal have no limbs and no ears? Answer only yes or no.",
}

# the 23 glossary term questions backing the isBird/isUngulate/isInsect/isSnake preconditions
question = {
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

NUMERIC_COLUMNS = {"hasNLegs"}


def isMammal(df):
    result = df.loc[(df["hasFurOrHair"]==1) & (df["hasFeathers"]==0) & (df["hasWings"]==0) & (df["has6Legs"]==0) & (df["has8Legs"]==0)]
    return result

def isUngulate(df):
    df1 = isMammal(df)
    result = df1.loc[(df1["hasHooves"]==1) & (df1["has4Legs"] == 1)
                    & (df["has6Legs"]==0) & (df["has8Legs"]==0) & (df1["inWater"] == 0) & (df1["hasHuman"]==0)
                    & (df1["hasScales"]==0)  & (df1["hasBeak"]==0) & (df1["hasAntenna"]==0)]
    return result

def isBird(df):
    result = df.loc[(df["hasFeathers"]==1) & (df["hasFurOrHair"]==0) & (df["hasBeak"]==1)
                    & (df["hasWings"]==1) & (df["hasNLegs"]==2) & (df["hasHuman"]==0)]
    return result

def isInsect(df):
    mam = isMammal(df)
    result = df.loc[(df["hasExoskeleton"]==1) & (df["hasAntenna"]==1) & (df["has3SegmentedBody"]==1)
            & (df["hasNLegs"]==6) & (df["hasFeathers"]==0) & (df["hasHuman"]==0)]
    return result.drop(mam.index, errors = 'ignore')

def isSnake(df):
    result = df.loc[(df["hasScales"] == 1) & (df["hasSmoothScales"] == 1) & (df["hasEyes"] == 1) & (df["hasLeg"] == 0) & (df["has6Legs"]==0) & (df["has8Legs"]==0)
                    & (df["has2Legs"]==0) & (df["has4Legs"]==0) & (df["hasElongatedCylindricalBody"]==1)
                    & (df["hasHuman"]==0) & (df["hasFins"]==0) & (df["hasExoskeleton"]==0) & (df["hasWings"] == 0)
                    & (df["hasAntenna"] == 0) & (df["hasFeathers"] == 0) & (df["hasFurOrHair"] == 0)
                    & (df["hasEqualLegs"] == 0) & (df["hasHooves"] == 0) & (df["hasRigidHooves"] == 0)]
    return result


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT = os.path.join(REPO_ROOT, "output")
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "rq1", "imagenet_minicpm")
PARTIAL_DIR = os.path.join(RESULTS_DIR, "_partial")


def image_dir(req):
    return os.path.join(OUTPUT_ROOT, f"imagenet_{req}", "sample_gen")


IMAGENET_REQ = ["i1", "i2", "i3", "i4"]

FUNC_ORDER = ["isBird", "isUngulate", "isInsect", "isSnake"]
FUNC_TO_QID = {"isBird": "i1", "isUngulate": "i2", "isInsect": "i3", "isSnake": "i4"}

ATTR_UNION = list(question.keys())

JOBS = []
for _func in FUNC_ORDER:
    for _attr in ATTR_UNION:
        JOBS.append({
            "func": _func,
            "column": _attr,
            "prompt": question[_attr],
            "numeric": _attr in NUMERIC_COLUMNS,
        })
    _qid = FUNC_TO_QID[_func]
    JOBS.append({
        "func": _func,
        "column": _qid,
        "prompt": QUESTION[_qid],
        "numeric": False,
    })

GROUP_SIZE = 4
NUM_GROUPS = len(JOBS) // GROUP_SIZE


def jobs_for_group(group_id):
    start = group_id * GROUP_SIZE
    return JOBS[start:start + GROUP_SIZE]


# loads the MiniCPM-o-2_6 vision-only model used for ImageNet glossary-term VQA
def load_model():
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


def ask_vqa(model, tokenizer, image_path, prompt):
    image = Image.open(image_path).convert("RGB")
    msgs = [{"role": "user", "content": [image, prompt]}]
    answer = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
    output_text = answer.strip().lower()
    return 1 if "yes" in output_text else 0


def ask_vqa_numeric(model, tokenizer, image_path, prompt):
    image = Image.open(image_path).convert("RGB")
    msgs = [{"role": "user", "content": [image, prompt]}]
    answer = model.chat(image=None, msgs=msgs, tokenizer=tokenizer)
    output_text = answer.strip().lower()

    match = re.search(r"\d+", output_text)
    if match:
        return int(match.group())

    print(f"[WARNING] Could not parse a number from VLM output: {output_text!r}")
    return -1


# counts, per 100-image bin, how many generated images of a requirement match its precondition
def precondition_match_by_bin(req, bin_size=100, num_bins=10):
    req_func = globals()[req]

    csv_path = os.path.join(RESULTS_DIR, f"{req}.csv")
    df = pd.read_csv(csv_path)

    img_dir = image_dir(req)
    df = df[df["image"].apply(lambda name: os.path.exists(os.path.join(img_dir, name)))]

    df["_idx"] = df["image"].apply(lambda s: int(str(s).split(".")[0]))
    matched_idx = set(req_func(df)["_idx"])

    counts = []
    for b in range(num_bins):
        lo, hi = b * bin_size, (b + 1) * bin_size
        bin_idx = set(df.loc[(df["_idx"] >= lo) & (df["_idx"] < hi), "_idx"])
        counts.append(len(bin_idx & matched_idx))

    return counts


FLUXBASE_RESULTS_DIR = os.path.join(REPO_ROOT, "results", "rq1", "imagenet_fluxbase_minicpm")


def fluxbase_image_dir(req):
    return os.path.join(OUTPUT_ROOT, f"flux_imagenet_{req}", "sample_gen")


# same as precondition_match_by_bin, but for the pretrained-Flux (no-LoRA) baseline images
def precondition_match_by_bin_fluxbase(req, bin_size=100, num_bins=10):
    req_func = globals()[req]

    csv_path = os.path.join(FLUXBASE_RESULTS_DIR, f"{req}.csv")
    df = pd.read_csv(csv_path)

    img_dir = fluxbase_image_dir(req)
    df = df[df["image"].apply(lambda name: os.path.exists(os.path.join(img_dir, name)))]

    df["_idx"] = df["image"].apply(lambda s: int(str(s).split(".")[0]))
    matched_idx = set(req_func(df)["_idx"])

    counts = []
    for b in range(num_bins):
        lo, hi = b * bin_size, (b + 1) * bin_size
        bin_idx = set(df.loc[(df["_idx"] >= lo) & (df["_idx"] < hi), "_idx"])
        counts.append(len(bin_idx & matched_idx))

    return counts


# labels one SLURM-array group's worth of (function, column) VQA jobs over generated images
def run_group(group_id, start=0, end=1000):
    if not (0 <= group_id < NUM_GROUPS):
        raise ValueError(f"group_id must be in [0, {NUM_GROUPS}), got {group_id}")

    jobs = jobs_for_group(group_id)
    func = jobs[0]["func"]
    assert all(j["func"] == func for j in jobs), "a group must not span functions"

    columns = [j["column"] for j in jobs]
    print(f"[INFO] Group {group_id}: func={func} columns={columns} range=[{start},{end})")

    os.makedirs(PARTIAL_DIR, exist_ok=True)
    partial_csv = os.path.join(PARTIAL_DIR, f"{func}_group{group_id:02d}.csv")
    timing_path = os.path.join(PARTIAL_DIR, f"timing_group{group_id:02d}.txt")

    img_dir = image_dir(func)

    print("[INFO] Loading MiniCPM model...")
    model, tokenizer = load_model()
    print("[INFO] Model loaded.")

    t_start = time.time()
    rows = []

    for idx in tqdm(range(start, end), desc=f"group{group_id:02d} ({func})"):
        image_name = f"{idx}.png"
        image_path = os.path.join(img_dir, image_name)
        row = {"image": image_name}

        if not os.path.exists(image_path):
            print(f"[WARNING] Missing {image_path}")
            for job in jobs:
                row[job["column"]] = None
            rows.append(row)
            continue

        for job in jobs:
            if job["numeric"]:
                val = ask_vqa_numeric(model, tokenizer, image_path, job["prompt"])
            else:
                val = ask_vqa(model, tokenizer, image_path, job["prompt"])
            row[job["column"]] = val

        rows.append(row)

    elapsed = time.time() - t_start
    num_images = end - start
    num_calls = num_images * len(jobs)

    tmp_path = partial_csv + ".tmp"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image"] + columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, partial_csv)
    print(f"[INFO] Wrote partial CSV: {partial_csv}")

    with open(timing_path, "w") as f:
        f.write(f"group_id={group_id}\n")
        f.write(f"func={func}\n")
        f.write(f"columns={','.join(columns)}\n")
        f.write(f"num_images={num_images}\n")
        f.write(f"num_vqa_calls={num_calls}\n")
        f.write(f"elapsed_seconds={elapsed:.2f}\n")
        f.write(f"seconds_per_call={elapsed / num_calls:.4f}\n")
    print(f"[INFO] Group {group_id} done in {elapsed:.2f}s ({num_calls} VQA calls). Timing: {timing_path}")


# merges all per-group partial CSVs of every function into one CSV per function
def merge_group_csvs():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for func in FUNC_ORDER:
        group_ids = [gid for gid in range(NUM_GROUPS) if jobs_for_group(gid)[0]["func"] == func]
        partial_paths = [os.path.join(PARTIAL_DIR, f"{func}_group{gid:02d}.csv") for gid in group_ids]

        missing = [p for p in partial_paths if not os.path.exists(p)]
        if missing:
            print(f"[WARNING] {func}: missing partial CSV(s), skipping merge: {missing}")
            continue

        merged = None
        for p in partial_paths:
            part = pd.read_csv(p)
            merged = part if merged is None else merged.merge(part, on="image", how="outer")

        merged["_idx"] = merged["image"].apply(lambda s: int(str(s).split(".")[0]))
        merged = merged.sort_values("_idx").drop(columns="_idx").reset_index(drop=True)

        out_path = os.path.join(RESULTS_DIR, f"{func}.csv")
        merged.to_csv(out_path, index=False)
        print(f"[INFO] Merged {len(partial_paths)} partial CSVs -> {out_path} ({len(merged.columns) - 1} columns)")


# labels or merges ImageNet precondition-match VQA jobs, per --mode
def main_imagenet(args):
    if args.mode == "group":
        if args.group_id is None:
            raise SystemExit("--group-id is required for --mode group")
        run_group(args.group_id, args.start, args.end)
    else:
        merge_group_csvs()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Arguments for rq1')
    sub = parser.add_subparsers(dest='dataset', required=True)

    for name in ('mnist', 'celeba'):
        p = sub.add_parser(name)
        p.add_argument('--req', nargs='+', default = ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7'])
        p.add_argument('--isSingleLora', action='store_true', help='Enable SingleLora mode')
        p.add_argument('--no-isSingleLora', dest='isSingleLora', action='store_false', help='Disable SingleLora mode')
        p.add_argument('--isReqDataOnly', action='store_true', help='Enable ReqData mode')
        p.add_argument('--no-isReqDataOnly', dest='isReqDataOnly', action='store_false', help='Disable ReqData mode')
        p.add_argument('--num_sampling_epoch', default = 10, type = int)
        p.set_defaults(isSingleLora=False, isReqDataOnly=False)

    p_sgsm = sub.add_parser('sgsm')
    p_sgsm.add_argument('--test_set_path', type=Path, default="data/sgsm_test_dataset.csv")
    p_sgsm.add_argument('--gen_set_path', type=Path, default="data/generated_data/")
    p_sgsm.add_argument('--num_sampling_epoch', default=10, type=int)

    p_imagenet = sub.add_parser('imagenet')
    p_imagenet.add_argument('--mode', choices=['group', 'merge'], default='group')
    p_imagenet.add_argument('--group-id', type=int, default=None, help="0..%d, maps to SLURM_ARRAY_TASK_ID" % (NUM_GROUPS - 1))
    p_imagenet.add_argument('--start', type=int, default=0)
    p_imagenet.add_argument('--end', type=int, default=1000)

    args = parser.parse_args()

    if args.dataset in ('mnist', 'celeba'):
        main(args)
    elif args.dataset == 'sgsm':
        main_sgsm(args)
    elif args.dataset == 'imagenet':
        main_imagenet(args)
