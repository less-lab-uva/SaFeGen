import pandas as pd
from tqdm import tqdm
from PIL import Image
from glob import glob
import os
import argparse

# mammal precondition, used by isUngulate
def isMammal(df):
    result = df.loc[(df["hasFurOrHair"]==1) & (df["hasFeathers"]==0) & (df["hasWings"]==0) & (df["has6Legs"]==0) & (df["has8Legs"]==0)]
    return result

# precondition for ImageNet requirement I2
def isUngulate(df):
    df1 = isMammal(df)
    result = df1.loc[(df1["hasHooves"]==1) & (df1["has4Legs"] == 1)
                    & (df["has6Legs"]==0) & (df["has8Legs"]==0) & (df1["inWater"] == 0) & (df1["hasHuman"]==0)
                    & (df1["hasScales"]==0)  & (df1["hasBeak"]==0) & (df1["hasAntenna"]==0)]
    return result

# precondition for ImageNet requirement I1
def isBird(df):
    result = df.loc[(df["hasFeathers"]==1) & (df["hasFurOrHair"]==0) & (df["hasBeak"]==1)
                    & (df["hasWings"]==1) & (df["hasNLegs"]==2) & (df["hasHuman"]==0)]
    return result

# precondition for ImageNet requirement I3
def isInsect(df):
    mam = isMammal(df)
    result = df.loc[(df["hasExoskeleton"]==1) & (df["hasAntenna"]==1) & (df["has3SegmentedBody"]==1)
            & (df["hasNLegs"]==6) & (df["hasFeathers"]==0) & (df["hasHuman"]==0)]
    return result.drop(mam.index, errors = 'ignore')

# precondition for ImageNet requirement I4
def isSnake(df):
    result = df.loc[(df["hasScales"] == 1) & (df["hasSmoothScales"] == 1) & (df["hasEyes"] == 1) & (df["hasLeg"] == 0) & (df["has6Legs"]==0) & (df["has8Legs"]==0)
                    & (df["has2Legs"]==0) & (df["has4Legs"]==0) & (df["hasElongatedCylindricalBody"]==1)
                    & (df["hasHuman"]==0) & (df["hasFins"]==0) & (df["hasExoskeleton"]==0) & (df["hasWings"] == 0)
                    & (df["hasAntenna"] == 0) & (df["hasFeathers"] == 0) & (df["hasFurOrHair"] == 0)
                    & (df["hasEqualLegs"] == 0) & (df["hasHooves"] == 0) & (df["hasRigidHooves"] == 0)]
    return result


# applies one precondition to the labeled metadata and writes the matching images, captioned, to a training folder
def main(args):
    file_path = os.path.join(args.data_root, "train", "SingleRealAnimal.csv")
    folder_path = args.data_root
    col = args.column
    text_list = {
        "isBird" : "a bird",
        "isUngulate" : "an ungulate",
        "isInsect" : "an insect",
        "isSnake" : "a snake",
    }

    df = pd.read_csv(file_path)
    df.set_index('index', inplace = True)

    result = globals()[col](df)
    print('saving results!!!!')
    result.to_csv(os.path.join(folder_path, f"{col}.csv"), index_label = 'index')

    df = pd.read_csv(os.path.join(folder_path,f"{col}.csv"))
    df.set_index('index', inplace = True)
    des = os.path.join(folder_path,f"{col}")
    if os.path.exists(des):
        fnames = glob(os.path.join(des, "*.JPEG"))
        print("Total images in the folder: ", len(fnames))
        print("deleting the folder!!!")
        for filename in os.listdir(des):
            file_path = os.path.join(des, filename)

            if os.path.isfile(file_path):
                os.remove(file_path)
        os.rmdir(des)
    os.mkdir(des)
    text = f"Imagenet. The image has {text_list[col]}."

    resize_size = 224  # ImageNet standard
    for i in tqdm(range(len(df.index))):
        fol = df.index[i].split('_')[0]
        img_name = df.index[i].split('.')[0]
        image = Image.open(os.path.join(folder_path,"train",fol,df.index[i]))

        image = image.resize((resize_size, resize_size), Image.Resampling.BICUBIC)

        image.save(os.path.join(des,df.index[i]))
        image.close()
        with open(os.path.join(des, f"{img_name}.txt"),"w") as f:
            f.write(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Filter ImageNet images matching a glossary-term precondition")
    parser.add_argument('--data-root', default = "data/imagenet", type = str)
    parser.add_argument('--column', default = "isSnake", type = str, choices = ["isBird", "isUngulate", "isInsect", "isSnake"])
    args = parser.parse_args()
    main(args)
