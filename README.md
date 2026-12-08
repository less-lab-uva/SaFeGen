# SaFeGen

SaFeGen is a requirements-based testing method that generates test inputs for deep neural networks conditioned on semantic features, as described in the paper "SaFeGen: Testing Neural Networks via Semantic Feature–Conditioned Input Generation" (submitted to the ACM Transactions on Software Engineering and Methodology; an earlier version is available as the preprint ["RBT4DNN: Requirements-based Testing of Neural Networks"](https://arxiv.org/abs/2504.02737)). This repository showcases the usability of the proposed approach and enables the replication of the results presented in the paper.

## Overview

<p align="center">
  <img src="https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/rbt4dnn_overview.png" />
</p>

## Illustration of Training and Generated Data across Different Requirements

|Precondition|Real Images|Generated Images|
|:----------:|:-----------:|:------------:|
|MNIST. The digit is a 7 and is very thick. |[<img src="https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/m3_ori.png" width="200"/>](m3_ori.png)| [<img src="https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/m3_gen.png" width="200"/>](m3_gen.png)|
|CelebA-HQ. The person is wearing eyeglasses and has black hair. | ![cori](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/c1_ori.png) | ![cgen](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/c1_gen.png)|
|SGSM. The ego is in the rightmost lane and is not in an intersection. | ![sori](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/s4_ori.png) | ![sgen](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/s4_gen.png)|
|ImageNet. The single animal has smooth scales, elongated cylindrical body and eyes and no leg, no ears, no antennae and no fins. | ![iori](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/isSnake_train.png) | ![igen](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/isSnake_gen.png)|

## Requirements (M = MNIST, C = CelebA-HQ, S = SGSM, I = ImageNet; generated images: [data/images_from_loras](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras))
|Id<img width=200/>|Precondition<img width=200/>|Postcondition<img width=200/>|
|:----------------:|:-------:|:-------------------------:|
|[M1](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/M1)|The digit is a 2 and has very low height|label as 2|
|[M2](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/M2)|The digit is a 3 and is very thick|label as 3|
|[M3](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/M3)|The digit is a 7 and is very thick|label as 7|
|[M4](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/M4)|The digit is a 9 and is very left leaning|label as 9|
|[M5](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/M5)|The digit is a 6 and is very right leaning|label as 6|
|[M6](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/M6)|The digit is a 0 and has very low height|label as 0|
|[M7](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/M7)|The digit is an 8 and is very thin or very thick|label as 8|
|[C1](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/C1)|The person is wearing eyeglasses and has black hair|label as eyeglasses|
|[C2](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/C2)|The person is wearing eyeglasses and has brown hair|label as eyeglasses|
|[C3](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/C3)|The person is wearing eyeglasses and has a mustache|label as eyeglasses|
|[C4](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/C4)|The person is wearing eyeglasses and has wavy hair|label as eyeglasses|
|[C5](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/C5)|The person is wearing eyeglasses and is bald|label as eyeglasses|
|[C6](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/C6)|The person is wearing eyeglasses and a hat|label as eyeglasses|
|[C7](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/C7)|The person is wearing eyeglasses and has a 5 o’clock shadow or goatee or mustache or beard or sideburns|label as eyeglasses|
|[S1](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/S1)|A vehicle is within 10 meters, in front, and in the same lane|not accelerate|
|[S2](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/S2)|The ego lane is controlled by a red or yellow light|decelerate|
|[S3](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/S3)|The ego lane is controlled by a green light, and no vehicle is in front, in the same lane, and within 10 meters|accelerate|
|[S4](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/S4)|The ego is in the rightmost lane and is not in an intersection|do not steer to the right|
|[S5](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/S5)|The ego is in the leftmost lane and is not in an intersection|do not steer to the left|
|[S6](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/S6)|A vehicle is in the lane to the left and within 7 meters|do not steer to the left|
|[S7](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/S7)|A vehicle is in the lane to the right and within 7 meters|do not steer to the right|
|[I1](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/I1)|The single real animal has feathers, wings, a beak, and two legs|label as a hyponym of bird|
|[I2](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/I2)|The single real animal has fur or hair, hooves, and four legs|label as a hyponym of ungulate|
|[I3](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/I3)|The single real animal has an exoskeleton, antennae, and six legs|label as a hyponym of insect|
|[I4](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras/I4)|The single animal has smooth scales, elongated cylindrical body and eyes and no leg, no ears, no antennae and no fins|label as a hyponym of snake|

## Result Data

The underlying data for every table and figure below is in [results/](https://github.com/less-lab-uva/SaFeGen/tree/main/results); see its own README for a file-by-file description.

### Training Data

|Id|$\lvert D_p \rvert$|GTC Accuracy (%)|
|:--:|--:|--:|
|S1|222|90.91|
|S2|5,068|97.23|
|S3|734|90.40|
|S4|3,130|97.12|
|S5|5,347|97.20|
|S6|147|92.86|
|S7|543|98.15|
|I1|34,744|—|
|I2|895|—|
|I3|2,281|—|
|I4|11,924|—|
|C1|290 (human) / 501 (VQA)|96.55|
|C2|113 (human) / 402 (VQA)|72.73|
|C3|237 (human) / 472 (VQA)|87.50|
|C4|225 (human) / 738 (VQA)|54.55|
|C5|176 (human) / 212 (VQA)|100.00|
|C6|129 (human) / 136 (VQA)|100.00|
|C7|681 (human) / 822 (VQA)|90.60|
|M1|264|96.15|
|M2|292|96.55|
|M3|200|100.00|
|M4|286|100.00|
|M5|166|100.00|
|M6|120|100.00|
|M7|1,999|98.10|

### RQ1

![rq1](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/rq1_fig3.png)

### RQ2

**KID between the training data and the generated data by Flux and $L_R$**

![rq2](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/rq2_table2.png)

### RQ3

**JS divergence over all glossary terms**

![rq3-table3](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/rq3_table3.png)

**JS divergence over terms the precondition does not name**

![rq3-table4](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/rq3_table4.png)

**95% bootstrap interval of the JS-divergence difference between Flux and $L_R$ (a difference above zero means $L_R$ is closer to $D_p$)**

|SGSM|S1|S2|S3|S4|S5|S6|S7|
|:--|--:|--:|--:|--:|--:|--:|--:|
|Difference|0.0281|0.2080|0.1690|0.1998|0.0990|0.1483|0.2717|
|95% interval|[0.0223, 0.0334]|[0.2004, 0.2156]|[0.1613, 0.1770]|[0.1917, 0.2082]|[0.0929, 0.1054]|[0.1409, 0.1554]|[0.2645, 0.2784]|
|Closer to $D_p$|$L_R$|$L_R$|$L_R$|$L_R$|$L_R$|$L_R$|$L_R$|

|ImageNet|I1|I2|I3|I4|
|:--|--:|--:|--:|--:|
|Difference|0.0071|$-$0.0022|0.0033|0.0720|
|95% interval|[0.0051, 0.0088]|[$-$0.0036, $-$0.0008]|[0.0014, 0.0053]|[0.0688, 0.0750]|
|Closer to $D_p$|$L_R$|$\mathcal{D}(\theta_0)$|$L_R$|$L_R$|

|CelebA-HQ|C1|C2|C3|C4|C5|C6|C7|
|:--|--:|--:|--:|--:|--:|--:|--:|
|Difference|0.0315|0.0126|$-$0.0013|0.0085|0.0245|0.0694|0.0780|
|95% interval|[0.0214, 0.0357]|[0.0074, 0.0191]|[$-$0.0062, 0.0022]|[$-$0.0030, 0.0121]|[0.0146, 0.0273]|[0.0605, 0.0779]|[0.0734, 0.0879]|
|Closer to $D_p$|$L_R$|$L_R$|not separated|not separated|$L_R$|$L_R$|$L_R$|

|MNIST|M1|M2|M3|M4|M5|M6|M7|
|:--|--:|--:|--:|--:|--:|--:|--:|
|Difference|0.0977|0.2394|0.2167|0.1330|0.1708|0.1607|0.0466|
|95% interval|[0.0875, 0.1083]|[0.2339, 0.2443]|[0.2111, 0.2220]|[0.1254, 0.1401]|[0.1637, 0.1783]|[0.1520, 0.1698]|[0.0386, 0.0504]|
|Closer to $D_p$|$L_R$|$L_R$|$L_R$|$L_R$|$L_R$|$L_R$|$L_R$|

### RQ4

![rq4](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/rq4_fig8.png)

### RQ5

![rq5](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/rq5_fig11.png)

### RQ6

![rq6](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/rq6_table7.png)

### Ablation Study

![ablation](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/paper/ablation_fig14.png)

## Usage

To reproduce the results, first create a python virtual environment (our used version is python 3.11.6). Then, activate the environment and inside the environment, run the following command:

<code>pip install -r requirements.txt</code>

All scripts below live under [src/](https://github.com/less-lab-uva/SaFeGen/tree/main/src) and are run from the repository root, e.g. <code>python src/make_train_test_dataset.py</code>.

### Dataset Preparation

For MNIST, download the train images and train-morpho.csv from here [MorphoMNIST](https://github.com/dccastro/Morpho-MNIST). Put the images in 'data/MNIST/train_images'

For CelebA-HQ, download the images and the 40 attribute annotations list from here [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ)

For SGSM, download data from here [SGSM](https://github.com/less-lab-uva/SGSM)

For ImageNet, download data from here [ImageNet](https://www.image-net.org/download.php)

To have train and test sets, run the following command:

<code>python src/make_train_test_dataset.py</code>

Note that, the sets are randomly generated, hence it is possible to observe little deviation in the results from our reported results. We reported the train and test sets used in our experiments in [data](https://github.com/less-lab-uva/SaFeGen/tree/main/data) so that one can reproduce the exact results.

### Glossary Term Preparation

#### MNIST Glossary Terms

The following table shows glossary terms for MNIST digits for different ranges of values for different Morphometric attributes with associated SNL text phrasing.

![mnist_glossary_terms](https://github.com/less-lab-uva/SaFeGen/blob/main/Figures/mnist_glossary_term.png)

We converted the Morpho-MNIST values from this [source](https://github.com/dccastro/Morpho-MNIST) into binary labels. Each SNL text entry from the table above is mapped to its corresponding binary label using the Python script [src/gt_label_mnist.py](https://github.com/less-lab-uva/SaFeGen/blob/main/src/gt_label_mnist.py)

#### CelebA-HQ Glossary Terms

The [CelebA official website](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) provides 40 attributes. From these, we selected a subset to define the glossary terms. To demonstrate that SaFeGen can also work with unlabeled data, we re-labeled the dataset using the [MiniCPM-o-2_6](https://huggingface.co/openbmb/MiniCPM-o-2_6) model. Label generation can be reproduced with the script [src/gt_label_generation_celebahq.py](https://github.com/less-lab-uva/SaFeGen/blob/main/src/gt_label_generation_celebahq.py)

#### SGSM Glossary Terms

For the SGSM dataset, we adopted the glossary terms from the paper: [S3C: Spatial Semantic Scene Coverage for Autonomous Vehicles](https://dl.acm.org/doi/abs/10.1145/3597503.3639178). Labeling walks the scene graphs that the [SGSM repository](https://github.com/less-lab-uva/SGSM) generates from the CARLA simulator state; the analytic labeler itself lives in that repository, not here.

#### ImageNet Glossary Terms

For ImageNet, we selected intermediate nodes from the [WordNet](https://wordnet.princeton.edu/) taxonomic tree—a lexical database that organizes words based on semantic relationships—that correspond to animals (e.g., bird). We then defined preconditions as combinations of morphological features, following a Zoology textbook. Specifically, we used standard morphological features of animals (e.g., feathers, wings, hooves, antennae) that distinguish levels in zoological taxa (e.g., birds, insects), and adopted these features as our glossary terms. To obtain labels for these glossary terms, we used the MiniCPM-o-2_6 model. The labeling process can be reproduced with the script [src/gt_label_generation_imagenet.py](https://github.com/less-lab-uva/SaFeGen/blob/main/src/gt_label_generation_imagenet.py); [src/imagenet_glossary_terms.py](https://github.com/less-lab-uva/SaFeGen/blob/main/src/imagenet_glossary_terms.py) then composes those labels into the precondition of each of the four requirements and builds its LoRA training folder.

### GTC Training

To train a Glossary Term Classifier (GTC), we first held out test data from the training data. 
To do that, we first computed the set, $D = [D_1, D_2,..., D_l]$, 
where $D_i$ is a set satisfying the requirement $i$. 
We also computed $\overline{D} = [\overline{D_1}, \overline{D_2},..., \overline{D_l}]$, where $\overline{D_i}$ is a set that does not satisfy requirement $i$. 
To construct the test set, we sorted $D$ and inserted $r$\% from the smallest set of $D$ into the test set.
Then, we moved to the next smaller set and inserted the data absent in the test set and previously considered sets. While inserting data from $D_i$, we also ensured that the amount of the data in the test set satisfying requirement $i$ is not more than $r$\% of $D_i$. 
We repeated the same procedure for $\overline{D}$ with an additional checking that $D$ did not have the inserted data. 

For each glossary term, we split the training data to include an equal number of randomly chosen inputs with and without the glossary term. 
We randomly held out 10\% of the data with and without the glossary term for the validation set. 
Then, we trained the GTC model over the filtered train set and validated it using the validation set.

Use the following code to train the glossary term classifier for a glossary term.

<code>python src/train_classifier.py --fet [glossary_term] --dataset [dataset]</code>

### Train LoRA

To train a LoRA, we first need to create a folder with images and their associated text for each requirement. Use the following codes to create the folder for MNIST and CelebA-HQ.

<code>python src/create_mnist_image_datafolder.py</code>

<code>python src/create_celeba_image_datafolder.py</code>

For SGSM, run the ipynb file: <code>src/create_sgsm_image_datafolder.ipynb</code>

For ImageNet, run <code>python src/imagenet_precondition_filter.py</code>

To train a LoRA, follow the steps from here [LoRA](https://github.com/ostris/ai-toolkit/)

### Generate Images from LoRA

We provided 100 generated images from the per-requirement LoRA for each requirement of each dataset in [images_from_loras](https://github.com/less-lab-uva/SaFeGen/tree/main/data/images_from_loras). To produce more images, use the following code.

<code>python src/sample_from_lora.py --dataset [dataset] --num_samples [num_of_samples_to_generate] --num_samples_per_epoch [num_of_samples_to_generate_at_once] --req [list_of_requirements]</code>

<em>dataset</em> can be mnist, celeba, sgsm, or imagenet.

### Pretrained Models

The pretrained models (the classifier and the diffusion model checkpoints) used in the paper can be found here [trained models](https://zenodo.org/records/14051679)

### Run RQ Studies

To produce the RQ results, run the following commands. <em>dataset</em> can be mnist, celeba, sgsm, or imagenet unless noted otherwise.

For RQ1:

<code>python src/rq1.py mnist</code>

<code>python src/rq1.py celeba</code>

<code>python src/rq1.py sgsm --test_set_path [path_to_sgsm_test_set] --gen_set_path [path_to_generated_images]</code>

<code>python src/rq1.py imagenet --mode group --group-id [id]</code> for each group, then <code>python src/rq1.py imagenet --mode merge</code>

For RQ2:

<code>python src/rq2.py --dataset [dataset] --generator flux</code>

<code>python src/rq2.py --dataset [dataset] --generator lora</code> (add <code>--label_source human</code> or <code>--label_source vqa</code> for celeba)

For RQ3:

<code>python src/rq3.py --dataset [dataset] --req [list_of_requirements]</code>

For RQ4:

Copy driving_model.ckpt from [trained models](https://zenodo.org/records/14051679) to the <em>output</em> directory before running the sgsm dataset.

<code>python src/rq4.py --dataset [dataset]</code>

(SGSM images were originally generated with [ComfyUI](https://github.com/comfyanonymous/ComfyUI) v0.2.6 — pretrained SGSM LoRAs from [trained models](https://zenodo.org/records/14051679) copied into its <em>models/loras</em> directory, and the Flux models copied in following [these instructions](https://comfyanonymous.github.io/ComfyUI_examples/flux/). `src/sample_from_lora.py` now generates SGSM images the same way as the other three datasets, so ComfyUI is no longer required.)

For RQ5:

<code>python src/rq5.py --req [r1,r2,r3,r4]</code>

For RQ6:

<code>python src/rq6.py --tech both --req [list_of_requirements]</code>

DeepHyperion-CS runs as a subprocess in its own environment; see [src/rq6/deephyperion/requirements.txt](https://github.com/less-lab-uva/SaFeGen/blob/main/src/rq6/deephyperion/requirements.txt).

For the ablation study:

<code>python src/ablation.py</code>
