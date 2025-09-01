import torch as t
from trainer import Trainer
from model import ResNet
from data import ChallengeDataset
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import sys
import numpy as np

NUMBER_OF_DATA_SPLITS = 100

epoch = int(sys.argv[1])

# # load and split data
# data_file = pd.read_csv("data.csv", sep=';')
# _, val_data_file = train_test_split(data_file, test_size=0.2, random_state=10)
# val_dataset = ChallengeDataset(val_data_file, "val")
# val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# # load model & checkpoint
# model = ResNet()
# criterion = t.nn.BCELoss()
# trainer = Trainer(model=model, crit=criterion, val_test_dl=val_loader, cuda=True)
# trainer.restore_checkpoint(epoch_n=epoch)
# trainer.val_test()

# ---------------------------------------

# load and split data
data_file = pd.read_csv("data.csv", sep=';')
f1_scores = []
for i in range(NUMBER_OF_DATA_SPLITS):
    _, val_data_file = train_test_split(data_file, test_size=0.2, random_state=i)
    val_dataset = ChallengeDataset(val_data_file, "val")
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # load model & checkpoint
    model = ResNet()
    criterion = t.nn.BCELoss()
    trainer = Trainer(model=model, crit=criterion, val_test_dl=val_loader, cuda=True)
    trainer.restore_checkpoint(epoch_n=epoch)
    _, f1 = trainer.val_test()
    f1_scores.append(f1)

average_f1 = np.mean(f1_scores)
std_f1 = np.std(f1_scores)

print(f"--> F1: {average_f1:.4f} ± {std_f1:.4f}")