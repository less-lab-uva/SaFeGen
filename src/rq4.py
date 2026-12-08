import os
import argparse
import csv
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification
import timm
import nltk
from nltk.corpus import wordnet as wn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# CelebA-HQ: runs the eyeglasses classifier over 10,000 generated images of one requirement
def rq4_celeba(img_dir, file_accuracy, file_fault, model, transform):
    img_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    assert len(img_files) == 10000, "incorrect sample size"
    if os.path.exists(file_accuracy):
        os.remove(file_accuracy)
    if os.path.exists(file_fault):
        os.remove(file_fault)
    for it in range(10):
        fail_cases = []
        with torch.no_grad():
            images = [Image.open(os.path.join(img_dir, f"{fname}.png")) for fname in range(it * 1000, (it + 1) * 1000)]
            for index, img in enumerate(images):
                img_tensor = transform(img).to(device)
                batch = img_tensor.unsqueeze(0)
                logits, probas = model(batch)
                _, predicted_labels = torch.max(probas, 1)
                p = (predicted_labels == 1)
                if p.int().item() != 1:
                    fail_cases.append(it * 1000 + index)
        with open(file_accuracy, "a") as f:
            f.write(f"Iteration {it} Pass Rate : " + str((1000 - len(fail_cases)) / 1000) + "\n")
        with open(file_fault, "a") as f:
            f.write(f"Iteration {it} fail cases : " + str(fail_cases) + "\n")
        print(f"Iteration {it} Pass Rate : " + str((1000 - len(fail_cases)) / 1000))


# CelebA-HQ: loads the eyeglasses GTC once and runs rq4_celeba for every requirement, both label sources
def run_celeba():
    from train_classifier import MyVitModel
    model_location = "output/celeba_binary_classifier_LC/eyeglasses.pth"
    model = MyVitModel().to(device)
    model.load_state_dict(torch.load(model_location))
    model.eval()
    im_size = 384
    transform = transforms.Compose([
        transforms.Resize(im_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    for req in range(1, 8):
        print(f"Requirement {req} ...")
        rq4_celeba(f"output/flux_lora_celeba_r{req}/sample_gen",
                   f"results/celeba_r{req}_passrate.txt", f"results/celeba_r{req}_failcases.txt",
                   model, transform)
        rq4_celeba(f"output/flux_lora_celeba_minicpm_r{req}/sample_gen",
                   f"results/celeba_r{req}_minicpm_passrate.txt", f"results/celeba_r{req}_minicpm_failcases.txt",
                   model, transform)


# MNIST: runs the digit classifier over 10,000 images and reports accuracy against the requirement's target digit
def rq4_mnist(img_files, req, files_accuracy, files_faults, processor, model):
    assert len(img_files) == 10000, "incorrect sample size"
    if os.path.exists(files_accuracy):
        os.remove(files_accuracy)
    if os.path.exists(files_faults):
        os.remove(files_faults)
    target_label = [2, 3, 7, 9, 6, 0, 8]
    exp_label = target_label[req - 1]
    for it in range(10):
        images = [Image.open(img_files[fname]).convert("RGB") for fname in range(it * 1000, (it + 1) * 1000)]
        inputs = processor(images, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        predicted_label = [l.argmax(-1).item() for l in logits]
        fail_cases = [(img_files[it * 1000 + i], exp_label, p) for i, p in enumerate(predicted_label) if p != exp_label]
        if len(fail_cases) > 0:
            with open(files_faults, "a") as f:
                result = f"Iteration {it} Faults : "
                for fc in fail_cases:
                    result = result + str(fc) + ","
                f.write(result + "\n")
        with open(files_accuracy, "a") as f:
            f.write(f"Iteration {it} Accuracy : " + str((1000 - len(fail_cases)) / 1000) + "\n")
        print(f"Iteration {it} Accuracy : " + str((1000 - len(fail_cases)) / 1000))


# MNIST: loads the digit GTC once and runs rq4_mnist for every requirement, plus the DeepHyperion-CS and Image Transform baselines
def run_mnist():
    processor = AutoImageProcessor.from_pretrained("farleyknight-org-username/vit-base-mnist")
    model = AutoModelForImageClassification.from_pretrained("farleyknight-org-username/vit-base-mnist").to(device)
    for req in range(1, 8):
        print(f"requirement r{req}....")
        img_dir = f"output/flux_lora_mnist_r{req}/sample_gen"
        img_files = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith('.png')]
        rq4_mnist(img_files, req, f"results/mnist_r{req}_passrate.txt", f"results/mnist_r{req}_faults.txt", processor, model)

        img_files_deephyperion = []
        img_files_imgtransform = []
        for i in range(10):
            img_dir = f"DeepHyperion/DeepHyperion-MNIST/r{req}/run{i}/all"
            img_files_deephyperion.extend(os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith('.png'))
            img_dir = f"PixelXform/MetaModelTesting/datamodels/mnist/data/images/r{req}/run{i}"
            img_files_imgtransform.extend(os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith('.png'))
        img_files_deephyperion = img_files_deephyperion[:10000]
        img_files_imgtransform = img_files_imgtransform[:10000]
        rq4_mnist(img_files_deephyperion, req,
                  f"results/mnist_r{req}_passrate_deephyperion.txt", f"results/mnist_r{req}_faults_deephyperion.txt",
                  processor, model)
        rq4_mnist(img_files_imgtransform, req,
                  f"results/mnist_r{req}_passrate_imagetransform.txt", f"results/mnist_r{req}_faults_imagetransform.txt",
                  processor, model)


# SGSM: runs the driving model over 10,000 generated images and checks the requirement's postcondition
def rq4_sgsm(img_dir, req, file_accuracy, model, transform):
    img_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    assert len(img_files) == 10000, "incorrect sample size"
    if os.path.exists(file_accuracy):
        os.remove(file_accuracy)
    for it in range(10):
        pred = []
        with torch.no_grad():
            for fname in range(it * 1000, (it + 1) * 1000):
                img = Image.open(os.path.join(img_dir, f"{fname}.png"))
                img_tensor = transform(img).to(device)
                batch = img_tensor.unsqueeze(0)
                out = model(batch)
                if req in ["r1", "r2"]:
                    p = (out['acceleration_continuous'] <= -0.25)
                elif req == "r3":
                    p = (out['acceleration_continuous'] > -0.25)
                elif req in ["r4", "r7"]:
                    p = (out['steering_angle'] > -0.07)
                else:
                    p = (out['steering_angle'] < 0.07)
                pred.append(p.int().item())
        with open(file_accuracy, "a") as f:
            f.write(f"Iteration {it} Pass Rate for {req} is {sum(pred) / len(pred)}\n")
        print(f"Iteration {it} Pass Rate for {req} is {sum(pred) / len(pred)}")


# SGSM: loads the driving model once and runs rq4_sgsm for every requirement
def run_sgsm():
    from driving_resnet import ResnetModel
    model = ResnetModel()
    model.load_state_dict(torch.load("./output/driving_model.ckpt", map_location=device))
    model.eval()
    model.to(device)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    for req in ["r1", "r2", "r3", "r4", "r5", "r6", "r7"]:
        rq4_sgsm(f"output/flux_lora_sgsm_{req}/sample_gen", req, f"results/sgsm_{req}_passrate.txt", model, transform)


# ImageNet: walks WordNet to collect the leaf classes that satisfy a requirement's postcondition
def find_imagenet_leaf_nodes(synset, imagenet_synsets):
    leaf_nodes = []

    def dfs(node):
        hyponyms = node.hyponyms()
        if not hyponyms and node.name() in imagenet_synsets:
            leaf_nodes.append(node)
        else:
            for child in hyponyms:
                if child.name() in imagenet_synsets:
                    leaf_nodes.append(child)
                else:
                    dfs(child)

    dfs(synset)
    return leaf_nodes


# ImageNet: resolves a requirement's postcondition word to the set of ImageNet class names below it
def find_postcondition(file_loc, postcondition, sensenumber):
    imagenet_synsets = set()
    with open(file_loc, "r") as f:
        csv_reader = csv.reader(f)
        next(csv_reader, None)
        for row in csv_reader:
            wordid = (row[0]).strip()
            pos = wordid[0]
            offset = int(wordid[1:])
            imagenet_synsets.add(wn.synset_from_pos_and_offset(pos, offset).name())
    internal_node = wn.synset(postcondition + ".n." + sensenumber)
    leaf_synsets = find_imagenet_leaf_nodes(internal_node, imagenet_synsets)
    return [synset.name().split(".")[0].replace('_', ' ') for synset in leaf_synsets]


# ImageNet: runs the V-D5 model over 10,000 generated images and checks the postcondition class
def rq4_imagenet(req, postclass, labels, files_accuracy, files_faults, files_faultcases, model, transforms_fn):
    if os.path.exists(files_accuracy):
        os.remove(files_accuracy)
    if os.path.exists(files_faults):
        os.remove(files_faults)
    if os.path.exists(files_faultcases):
        os.remove(files_faultcases)
    column = ["Id", "Decision_by_Model"]
    df = pd.DataFrame(columns=column)
    img_dir = f"output/imagenet_{req}/sample_gen"
    img_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    assert len(img_files) == 10000, "incorrect sample size"
    img_per_cycle = 1000
    for it in range(10):
        fail_cases = []
        images = [Image.open(os.path.join(img_dir, f"{fname}.png")) for fname in range(it * img_per_cycle, (it + 1) * img_per_cycle)]
        for index, img in enumerate(images):
            output = model(transforms_fn(img).to(device).unsqueeze(0))
            top5_probabilities, top5_class_indices = torch.topk(output.softmax(dim=1) * 100, k=5)
            pred_class = labels[top5_class_indices[0].tolist()[0]]
            if pred_class.lower() not in postclass:
                fail_cases.append(it * img_per_cycle + index)
                df.loc[len(df)] = {column[0]: it * img_per_cycle + index, column[1]: pred_class}
        with open(files_accuracy, "a") as f:
            f.write(f"Iteration {it} Pass Rate : " + str((img_per_cycle - len(fail_cases)) / img_per_cycle) + "\n")
        with open(files_faults, "a") as f:
            f.write(f"Iteration {it} fail cases : " + str(fail_cases) + "\n")
        print(f"Iteration {it} Pass Rate : " + str((img_per_cycle - len(fail_cases)) / img_per_cycle))
    df.to_csv(files_faultcases)


# ImageNet: loads the V-D5 model once and runs rq4_imagenet for every requirement
def run_imagenet():
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    file_loc = "data/imagenet/Imagenet_Metadata.csv"
    classes_df = pd.read_csv(file_loc)
    labels = [c.split(",")[0] for c in list(classes_df["Class Name"])]
    postcondition = {"r1": "bird", "r2": "ungulate", "r3": "insect", "r4": "snake"}
    model = timm.create_model('volo_d5_224.sail_in1k', pretrained=True)
    model = model.eval().to(device)
    data_config = timm.data.resolve_model_data_config(model)
    transforms_fn = timm.data.create_transform(**data_config, is_training=False)
    for req, postword in postcondition.items():
        postclass = find_postcondition(file_loc, postword, "01")
        rq4_imagenet(req, postclass, labels,
                     f"results/imagenet_{req}_passrate.txt",
                     f"results/imagenet_{req}_faultcases.txt",
                     f"results/imagenet_{req}_faultcases.csv",
                     model, transforms_fn)


def main(args):
    if args.dataset == 'celeba':
        run_celeba()
    elif args.dataset == 'mnist':
        run_mnist()
    elif args.dataset == 'sgsm':
        run_sgsm()
    elif args.dataset == 'imagenet':
        run_imagenet()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments for rq4')
    parser.add_argument('--dataset', default='celeba', type=str)
    args = parser.parse_args()
    main(args)
