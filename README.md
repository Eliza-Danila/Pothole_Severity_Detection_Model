# Pothole_Severity_Detection_Model

## Description and Dataset
This project consists of a Reinforcement Clustering Convolution Network model to determine the severity of potholes (none, low, medium, high). It is built from a pretrained ResNet-50 architecture with ImageNet weights and uses a global pothole dataset from [Hugging Face](https://huggingface.co/datasets/EDK-Earth/global-potholes-dataset). The first 400 images are used for the baseline CNN model's training and the first 100 are used for the reward function in the reinforcement CNN model. It is important to setup the dataset this specific way, so the datasets folder can be downloaded through this [One Drive](https://mtmailmtsu-my.sharepoint.com/:u:/r/personal/ed5r_mtmail_mtsu_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fed5r%5Fmtmail%5Fmtsu%5Fedu%2FDocuments%2Fdatasets%2Ezip&parent=%2Fpersonal%2Fed5r%5Fmtmail%5Fmtsu%5Fedu%2FDocuments&share=cQqx7Ws4kKRfR5KC9J2234ahEgUDDDv2DqilhmFaYpKx%2DiV%2Dmg) link. Unzip this file, ensure that the name is "datasets" and follow the steps below.    

The model was run in the ACCESS TAMU LAUNCH GPU Portal and all libraries used are included within this cluster.


## Running Code
To run it, use these commands in the respective terminal:

### Base:

```batch -t 100 --gres=gpu:a30:1 -p gpu --mem 32G --ntasks 1 base_cnn.sh```

#### Boilerplate base_cnn.sh file:

```#!/bin/bash

module load WebProxy

srun singularity exec --nv -H ${SCRATCH} [PATHNAME].sif python base_cnn.py
```

### Reinforced:

```batch -t 100 --gres=gpu:a30:1 -p gpu --mem 32G --ntasks 1 reinforced_cnn.sh```

#### Boilerplate reinforced_cnn.sh file:

```#!/bin/bash

module load WebProxy

srun singularity exec --nv -H ${SCRATCH} [PATHNAME].sif python reinforced_cnn.py
```

## Results
The results .txt files can be viewed in the results folder. It is organized by the Baseline CNN model and the Reinforced CNN model. There is also a Python notebook, ```results.ipynb```, that reveals the performance metrics through graphs and printed values.