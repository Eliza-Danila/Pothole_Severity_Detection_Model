# THIS PROGRAM IS THE REINFORCED CNN
# This boilerplate was taken from Dr. Joshua L. Phillips course material.

# imports
import numpy as np
import torch
import torchvision
import torchmetrics
import lightning.pytorch as pl
from torchinfo import summary
from torchview import draw_graph
import matplotlib.pyplot as plt
import pandas as pd
import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler # RICK
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
# ALECIA
from sklearn.cluster import MiniBatchKMeans
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler

my_job_id = os.environ["SLURM_JOBID"]

# check if GPU is present
print("GPU is present:",torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:",torch.cuda.get_device_name())
    print("GPU Count:",torch.cuda.device_count())
    print("GPU Properties:",torch.cuda.get_device_properties())

# RICK
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Function that provides labeling when labels are needed in reward function
def labeling(labels_csv):
    label_map = {"none": 0, "low": 1, "medium": 2, "high": 3}
    
    df = pd.read_csv(labels_csv)
    
    labels = {}
    for i, row in df.iterrows():
        if row["label"] == "skip":
            continue

        labels[row["filename"]] = label_map[row["label"]]

    return labels

# ALECIA
NUM_SEVERITIES = 4

# REWARD[predicted, true]: +1 exact, +0.5 pothole but wrong severity, 0 otherwise
REWARD = np.zeros((NUM_SEVERITIES, NUM_SEVERITIES))
for p in range(NUM_SEVERITIES):
    for t in range(NUM_SEVERITIES):
        if p == t:
            REWARD[p, t] = 1.0
        elif p > 0 and t > 0:
            REWARD[p, t] = 0.5

def compute_rewards(pred_severity, true_severity):
    return REWARD[pred_severity, true_severity]

@torch.no_grad()
def extract_features(model, dataset, batch_size=256):
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    feats = [model.features(x.to(device)).cpu() for x, i in loader]
    return torch.cat(feats).numpy()


def reward_mapping(cluster_id, labeled_idx, labeled_true):
    # Name the clusters by maximizing total reward (no labels used as targets)
    in_cluster = cluster_id[labeled_idx]
    gain = np.zeros((NUM_SEVERITIES, NUM_SEVERITIES))
    for c in range(NUM_SEVERITIES):
        for s in range(NUM_SEVERITIES):
            gain[c, s] = REWARD[s, labeled_true[in_cluster == c]].sum()
    rows, cols = linear_sum_assignment(-gain)
    return dict(zip(rows, cols))


def cluster_images(features, labeled_idx, labeled_true, Q=None,
                   labeled_weight=50.0, seed=42):
    f = StandardScaler().fit_transform(features)

    if Q is None:
        # Round 0 only: ordinary K-means, then name clusters by reward
        km = MiniBatchKMeans(n_clusters=NUM_SEVERITIES, n_init=10,
                             batch_size=2048, random_state=seed)
        cid = km.fit_predict(f)
        mapping = reward_mapping(cid, labeled_idx, labeled_true)
        sev = np.array([mapping[c] for c in cid])
        Q = np.eye(NUM_SEVERITIES, dtype=np.float32)[sev]

    # Means come from the persistent targets; moved labeled images count more
    w = np.ones(len(f), dtype=np.float32)
    w[labeled_idx] = labeled_weight
    W = Q * w[:, None]
    means = (W.T @ f) / (W.sum(axis=0)[:, None] + 1e-8)

    dist = np.linalg.norm(f[:, None, :] - means[None, :, :], axis=2)
    return dist.argmin(axis=1), means


# Transition matrix for the spec's move: 50/50 to the adjacent clusters
MOVE = np.zeros((NUM_SEVERITIES, NUM_SEVERITIES))
for c in range(NUM_SEVERITIES):
    nb = [n for n in (c - 1, c + 1) if 0 <= n < NUM_SEVERITIES]
    for n in nb:
        MOVE[c, n] = 1.0 / len(nb)


# RICK
def run_reinforcement(model, data_module, max_rounds=20, epochs_per_round=5,
                      stop_fraction=0.95, loggers=None):
    train_labels = data_module.get_train_labels().numpy()
    labeled_idx = np.where(train_labels >= 0)[0]
    labeled_true = train_labels[labeled_idx]

    model.eval_labels = {"val": data_module.get_val_labels(),
                         "test": data_module.get_test_labels()}

    model.labeled_mask = torch.from_numpy(train_labels >= 0)
    model.train_true = torch.from_numpy(train_labels).long()
    
    history = []
    Q = None

    for rnd in range(max_rounds):
        feats = extract_features(model, data_module.data_train_eval)
        severity, means = cluster_images(feats, labeled_idx, labeled_true, Q)

        placement = severity[labeled_idx]
        rewards = compute_rewards(placement, labeled_true)

        # Targets: everyone keeps their cluster, except labeled images that
        # earned less than +1, which move to the neighbors of that cluster
        Q = np.eye(NUM_SEVERITIES, dtype=np.float32)[severity]
        wrong = rewards < 1.0
        Q[labeled_idx[wrong]] = MOVE[placement[wrong]]

        frac_correct = float((rewards == 1.0).mean())
        history.append({"round": rnd, "mean_reward": float(rewards.mean()),
                        "frac_correct": frac_correct,
                        "cluster_sizes": np.bincount(severity, minlength=NUM_SEVERITIES).tolist()})
        print(f"Round {rnd}: mean reward {rewards.mean():.3f}, "
              f"fraction at +1 {frac_correct:.2f}, sizes {history[-1]['cluster_sizes']}")

        # cluster accuracy is not CNN accuracy, so keep training

        model.soft_targets = torch.from_numpy(Q)
        trainer = pl.Trainer(logger=loggers, max_epochs=epochs_per_round,
                             limit_train_batches=50, enable_progress_bar=True,
                             enable_checkpointing=False, log_every_n_steps=1)
        trainer.fit(model, data_module)

    return history, means

@torch.no_grad()
def predict_severity(model, dataset, batch_size=256):
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = [model(x.to(device)).argmax(dim=1).cpu() for x, i in loader]
    return torch.cat(preds).numpy()

#Loading Dataset Class
class PotholeImageDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.folder = folder
        self.transform = transform

    def __len__(self):
        return len(self.folder)

    def __getitem__(self, index):
        with Image.open(self.folder[index]) as image:
            image = image.convert("RGB")

            if self.transform:
                image = self.transform(image)
        return image, index

# Define image transformations
IMG_SIZE = 224  # ResNet's native size

imagenet_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(),
    imagenet_norm,
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    imagenet_norm,
])

#Prepares the Datasets and DataLoaders for the model
class PotholeDataModule(pl.LightningDataModule):

    def __init__(self, batch_size=32, num_workers=4, 
                                    location="./datasets",
                                    reward_csv="./datasets/labels.csv",
                                    split_dir="./datasets/splits"):
        super().__init__()

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.location = Path(location)
        self.reward_csv = Path(reward_csv)
        self.split_dir = Path(split_dir)

        self.input_shape = (3, IMG_SIZE, IMG_SIZE)
        self.output_shape = (4,)

        self.data_train = None
        self.data_val = None
        self.data_test = None
        
        self.data_train_eval = None
        self.labels = {}

        self.splits_created = False

    def setup(self, stage=None):
        if self.splits_created:
            return

        # Map severity labels to numbers
        label_map = {"none": 0, "low": 1, "medium": 2, "high": 3}

        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        # Find all image files
        image_paths = [
            p for p in self.location.rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        ]

        image_lookup = {p.name: p for p in image_paths}

        datasets = {}

        # Names of every image that is not in the unlabeled pool
        held_out = set()

        # Take from the split csvs
        for split_name in ["val", "test"]:

            df = pd.read_csv(self.split_dir / f"{split_name}.csv")
            
            # Match CSV filenames to images
            paths = []
            labels = []

            for i, row in df.iterrows():
                filename = row["filename"]
                label = str(row["label"]).strip().lower()

                if label not in label_map:
                    raise ValueError(f"Unknown label: {label}")

                if filename not in image_lookup:
                    raise FileNotFoundError(
                        f"Could not find image: {filename}"
                    )

                paths.append(image_lookup[filename])
                labels.append(label_map[label])
                held_out.add(filename)

            datasets[split_name] = PotholeImageDataset(paths, eval_transform)
            self.labels[split_name] = torch.tensor(labels)

        # The first 100 images are the ones used in the reward function
        reward_labels = labeling(self.reward_csv)

        for filename in reward_labels:
            if filename not in image_lookup:
                raise FileNotFoundError(
                    f"Could not find image: {filename}"
                )

        overlap = set(reward_labels) & held_out
        if overlap:
            print(f"Removing {len(overlap)} reward images that are also in val/test")
            reward_labels = {k: v for k, v in reward_labels.items() if k not in overlap}
        
        held_out.update(reward_labels)

        # Everything else is the unlabeled pool
        pool = sorted(p for name, p in image_lookup.items() if name not in held_out)
        reward_images = [image_lookup[name] for name in reward_labels]

        train_paths = pool + reward_images
        # Labeling for training (-1 means unlabeled)
        self.labels["train"] = torch.tensor([-1] * len(pool) + list(reward_labels.values()))

        self.data_train = PotholeImageDataset(train_paths, train_transform)
        self.data_train_eval = PotholeImageDataset(train_paths, eval_transform)
        self.data_val = datasets["val"]
        self.data_test = datasets["test"]

        self.splits_created = True

    # These are the labels that will only be used in the reward function
    def get_train_labels(self):
        return self.labels["train"]

    def get_val_labels(self):
        return self.labels["val"]

    def get_test_labels(self):
        return self.labels["test"]

    # RICK
    # Sets up the dataloader for train, val, test, and predict
    def train_dataloader(self):
        labels = self.labels["train"]
        weights = torch.where(labels >= 0, torch.tensor(50.0), torch.tensor(1.0))
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        return DataLoader(self.data_train, batch_size=self.batch_size, num_workers=self.num_workers, sampler=sampler)

    def val_dataloader(self):
        return DataLoader(
            self.data_val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False)

    def test_dataloader(self):
        return DataLoader(
            self.data_test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False)

    def predict_dataloader(self):
        return DataLoader(
            self.data_test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False)


data_module = PotholeDataModule()
data_module.setup('validate')
data_module.input_shape

input_shape = (1,)+data_module.input_shape
output_shape = (1,)+data_module.output_shape
input_ones = torch.ones(size=input_shape)

# Define model
class NeuralNetwork(pl.LightningModule):
    def __init__(self, input_shape, output_shape, freeze_backbone=True,
                 **kwargs):
        super().__init__(**kwargs)
        
        self.input_shape = input_shape
        self.output_shape = output_shape
        
        self.freeze_backbone = freeze_backbone

        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

        feat_dim = self.backbone.fc.in_features
        self.backbone.fc = torch.nn.Identity()

        self.embed = torch.nn.Sequential(
            torch.nn.Linear(feat_dim, 128),
            torch.nn.ReLU())

        self.head = torch.nn.Sequential(
            torch.nn.Dropout(0.5),
            torch.nn.Linear(128, output_shape[-1]))

        self.output_activation = torch.nn.Softmax(dim=1)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()   # keep frozen BatchNorm stats fixed
        return self

    def features(self, x):
        return self.embed(self.backbone(x))

    def forward(self, x):
        return self.head(self.features(x))

    def predict(self, x):
        return self.output_activation(self(x))

model = NeuralNetwork(input_shape=data_module.input_shape,
                      output_shape=data_module.output_shape)

# show model summary
summary(model, input_size=input_shape)

# Logits
model(input_ones.to(model.device)).cpu().detach()

# Define Trainable Module
class LightningNetwork(NeuralNetwork):
    def __init__(self, **kwargs):
        # This is the contructor, where we typically make
        # layer objects using provided arguments.
        super().__init__(**kwargs) # Call the super class constructor
        
    def predict_step(self, predict_batch, batch_idx):
        x, y_true = predict_batch
        y_pred = self.predict(x)
        return y_pred, y_true

    def training_step(self, train_batch, batch_idx):
        x, y_true = train_batch
        y_pred = self(x)
        for metric_name, metric_function in self.network_metrics.items():
            metric_value = metric_function(y_pred,y_true)
            self.log('train_'+metric_name, metric_value, on_step=False, on_epoch=True)
        loss = self.network_loss(y_pred,y_true)
        self.log('train_loss', loss, on_step=False, on_epoch=True)
        return loss
        
    def validation_step(self, val_batch, batch_idx):
        x, y_true = val_batch
        y_pred = self(x)
        for metric_name, metric_function in self.network_metrics.items():
            metric_value = metric_function(y_pred,y_true)
            self.log('val_'+metric_name, metric_value, on_step=False, on_epoch=True)
        loss = self.network_loss(y_pred,y_true)
        self.log('val_loss', loss, on_step=False, on_epoch=True)
        return loss
        
    def test_step(self, test_batch, batch_idx):
        x, y_true = test_batch
        y_pred = self(x)
        for metric_name, metric_function in self.network_metrics.items():
            metric_value = metric_function(y_pred,y_true)
            self.log('test_'+metric_name, metric_value, on_step=False, on_epoch=True)
        loss = self.network_loss(y_pred,y_true)
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        return loss

# Define Trainable Module
class ReinforcedNetwork(LightningNetwork):
    def __init__(self, **kwargs):
        # This is the contructor, where we typically make
        # layer objects using provided arguments.
        super().__init__(**kwargs) # Call the super class constructor

        # This creates an accuracy function
        self.network_metrics = torch.nn.ModuleDict({
            'acc': torchmetrics.classification.Accuracy(task='multiclass',
                                                        num_classes=self.output_shape[-1])
        })
        
        self.network_loss = torch.nn.CrossEntropyLoss()

    # RICK
        # Set from outside by the reinforcement loop
        self.soft_targets = None
        self.eval_labels = {}

        # Policy-gradient settings
        self.pg_coef = 1.0          # weight of the reward-based loss
        self.entropy_coef = 0.01    # small bonus so the policy doesn't collapse
        self.register_buffer("reward_table", torch.tensor(REWARD, dtype=torch.float32))
        self.register_buffer("reward_baseline", torch.tensor(0.5))

        # Set from outside by the reinforcement loop
        self.labeled_mask = None    # True for the reward images
        self.train_true = None      # true severities, only read to compute the reward

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)

    # RICK
    def training_step(self, batch, batch_idx):
        x, idx = batch
        idx_cpu = idx.cpu()
        logits = self(x)
        is_lab = self.labeled_mask[idx_cpu].to(self.device)

        loss = logits.sum() * 0.0   # keeps the graph valid if a group is empty

        # Unlabeled images: learn the cluster targets, as before
        if (~is_lab).any():
            targets = self.soft_targets[idx_cpu].to(self.device)
            ce = self.network_loss(logits[~is_lab], targets[~is_lab])
            loss = loss + ce
            self.log('train_ce_loss', ce, on_step=False, on_epoch=True, batch_size=x.size(0))

        # Reward images: sample a severity, score it, reinforce it
        if is_lab.any():
            dist = torch.distributions.Categorical(logits=logits[is_lab])
            action = dist.sample()
            true = self.train_true[idx_cpu].to(self.device)[is_lab]
            reward = self.reward_table[action, true]

            advantage = (reward - self.reward_baseline).detach()
            pg = -(advantage * dist.log_prob(action)).mean() \
                - self.entropy_coef * dist.entropy().mean()
            loss = loss + self.pg_coef * pg

            self.reward_baseline = 0.9 * self.reward_baseline + 0.1 * reward.mean().detach()
            self.log('train_sampled_reward', reward.mean(), on_step=False, on_epoch=True,
                    batch_size=x.size(0))

        all_targets = self.soft_targets[idx_cpu].to(self.device)
        score = all_targets.gather(1, logits.argmax(dim=1).unsqueeze(1)).mean()
        self.log('train_target_score', score, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log('train_loss', loss, on_step=False, on_epoch=True, batch_size=x.size(0))
        return loss

    def _eval_step(self, batch, split):
        x, idx = batch
        y_true = self.eval_labels[split][idx.cpu()].to(self.device)
        y_pred = self(x)
        acc = (y_pred.argmax(dim=1) == y_true).float().mean()
        self.log(f'{split}_acc', acc, on_step=False, on_epoch=True, batch_size=x.size(0))
        loss = self.network_loss(y_pred, y_true)
        self.log(f'{split}_loss', loss, on_step=False, on_epoch=True,
                 batch_size=x.size(0))

        return loss

    def validation_step(self, batch, batch_idx):
        return self._eval_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._eval_step(batch, "test")

model = ReinforcedNetwork(input_shape=data_module.input_shape,
                          output_shape=data_module.output_shape,
                          freeze_backbone=True)

# summary of model
summary(model, input_size=input_shape)

# log the data
logger = pl.loggers.CSVLogger("logs",
                              name="Reinforced-CNN",
                              version=my_job_id)

wandb_logger = pl.loggers.WandbLogger(project="Reinforced-CNN",name= my_job_id)

# RICK
history, cluster_means = run_reinforcement(model, data_module,
                                           max_rounds=20, epochs_per_round=5,
                                           loggers=[logger, wandb_logger])
pd.DataFrame(history).to_csv(f"logs/reward_history_{my_job_id}.csv", index=False)

trainer = pl.Trainer(logger=[logger, wandb_logger],
                        enable_checkpointing=False,
                        callbacks=[pl.callbacks.RichProgressBar(refresh_rate=20)])

trainer.validate(model, data_module)

trainer.test(model, data_module)

results = pd.read_csv(logger.log_dir+"/metrics.csv")
results

print("Validation accuracy:",*["%.8f"%(x) for x in
                               results['val_acc'][np.logical_not(np.isnan(results["val_acc"]))]])
print("Validation loss:",*["%.8f"%(x) for x in
                               results['val_loss'][np.logical_not(np.isnan(results["val_loss"]))]])

# print("Training accuracy:", *["%.8f"%(x) for x in
#     results['train_acc'][np.logical_not(np.isnan(results["train_acc"]))]])

# print("Training loss:", *["%.8f"%(x) for x in
#     results['train_loss'][np.logical_not(np.isnan(results["train_loss"]))]])

# Save actual vs predicted for the notebook
for split, ds, labels in [("val", data_module.data_val, data_module.get_val_labels()),
                          ("test", data_module.data_test, data_module.get_test_labels())]:
    pd.DataFrame({"actual": labels.numpy(),
                  "predicted": predict_severity(model, ds)}
                 ).to_csv(f"logs/preds_{split}_{my_job_id}.csv", index=False)