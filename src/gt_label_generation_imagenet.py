import glob
import re
from tqdm import tqdm
import pandas as pd
import os
import torch
import argparse
from PIL import Image
from transformers import AutoModel, AutoTokenizer

# loads the MiniCPM-o-2_6 vision-only model used for glossary-term VQA labeling
def load_model():
    model = AutoModel.from_pretrained(
        'openbmb/MiniCPM-o-2_6',
        trust_remote_code=True,
        attn_implementation='sdpa', # sdpa or flash_attention_2
        torch_dtype=torch.bfloat16,
        init_vision=True,
        init_audio=False,
        init_tts=False
    )



    tokenizer = AutoTokenizer.from_pretrained('openbmb/MiniCPM-o-2_6', trust_remote_code=True)

    return model, tokenizer

# builds the base per-image metadata table for a folder of ImageNet class subfolders
def make_base_csv(datapath, columns):
    folders = os.listdir(datapath)
    fnames = []
    print("collecting images")
    for f in folders:
        fnames += glob.glob(os.path.join(datapath, f, f'*.JPEG'))
    print("total files: ",len(fnames))
    files = []
    for f in fnames:
        files.append(f.split("/")[-1])
    print("total data: ",len(files))
    df = pd.DataFrame(columns = columns, index = files)
    val = [0 for i in range(len(columns))]
    print("initiating the dataframe with zeros")
    for i in df.index:
        df.loc[i] = val
    df.to_csv(os.path.join(datapath, "metadata.csv"), index_label = 'index')

# labels one glossary term column over a range of images via VQA, numeric or yes/no
def load_column_values(datapath, base_df_name, question, col_name, start, end, numeric = False):
    df = pd.read_csv(os.path.join(datapath, base_df_name))
    df.set_index('index', inplace = True)
    col = []
    col.append(col_name)
    col_df = pd.DataFrame(index = df.index, columns = col)
    index_list = list(col_df.index)

    ######load model##########
    model, tokenizer = load_model()
    model = model.eval().cuda()

    ######figure out data######
    for i in tqdm(range(start, end)):
        folder = index_list[i].split("_")[0]
        img_loc = os.path.join(datapath, folder,index_list[i])
        image = Image.open(img_loc).convert("RGB")
        msgs = [{'role': 'user', 'content': [image, question]}]
        answer = model.chat(
                image=None,
                msgs=msgs,
                tokenizer=tokenizer
        )
        if numeric:
            match = re.search(r"\d+", answer.strip().lower())
            col_df.loc[index_list[i]] = int(match.group()) if match else -1
        elif answer.lower().startswith("yes"):
            col_df.loc[index_list[i]] = 1
        else:
            col_df.loc[index_list[i]] = 0
    col_df.to_csv(os.path.join(datapath, f"{col_name}_{start}_{end}.csv"), index_label = 'index')

# the 23 glossary term questions, trimmed to the terms backing isBird/isUngulate/isInsect/isSnake
NUMERIC_COLUMNS = {"hasNLegs"}

def main(args):
    datapath = "rbt4dnn/imagenet/train/"
    question = {
        "hasExoskeleton" : "Does the object have exoskeleton? Answer only yes or no.",
        "hasElongatedCylindricalBody" : "Does the object have elongated and cylindrical body shape? Answer only yes or no.",
        "hasEqualLegs" : "Are the object's front and hind legs equal in length? Answer only yes or no.",
        "inWater": "Is the object in water? Answer only yes or no.",
        "hasWings" : "Does the object have wings? Answer only yes or no.",
        "hasLeg" :  "Does the object have any leg? Answer only yes or no.",
        "has2Legs" : "Does the object have 2 legs? Answer only yes or no.",
        "has4Legs" : "Does the object have 4 legs? Answer only yes or no.",
        "has6Legs" :  "Does the object have 6 legs? Answer only yes or no.",
        "has8Legs" : "Does the object have 8 legs? Answer only yes or no.",
        "hasFurOrHair" : "Does the object have fur or hair? Answer only yes or no.",
        "hasFeathers" : "Does the object have feathers? Answer only yes or no.",
        "hasHooves" :  "Does the object have a hooves? Answer only yes or no.",
        "hasRigidHooves": "Does the object have rigid hooves? Answer only yes or no.",
        "hasBeak" : "Does the object have a beak? Answer only yes or no.",
        "hasAntenna" : "Does the object have antennae? Answer only yes or no.",
        "hasHuman" : "Does the image have any human being? Answer only yes or no.",
        "hasScales" : "Is the object cover in scales? Answer only yes or no.",
        "hasSmoothScales" : "Is the object cover in smooth scales? Answer only yes or no.",
        "has3SegmentedBody": "Does the animal's body have distinct segments only for head, thorax and abdomen and no other segments? Answer only yes or no.",
        "hasFins" : "Does the object have fins? Answer only yes or no.",
        "hasEyes" : "Does the object have eyes? Answer only yes or no.",
        "hasNLegs" : "How many legs does the object have? Do not count antennae as legs. Answer with only a number."
    }
    ranges = [0, 119510, 239020, 358530, 478043 ]
    base_df_name = "SingleRealAnimal.csv"
    col_name = args.column

    load_column_values(datapath, base_df_name, question[col_name], col_name, ranges[args.start], ranges[args.end], numeric = col_name in NUMERIC_COLUMNS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Argument for Imagenet metadata creation")
    parser.add_argument('--column', default = "hasBeak", type = str)
    parser.add_argument('--start', default = 0, type = int)
    parser.add_argument('--end', default = 4, type = int)
    args = parser.parse_args()
    main(args)
