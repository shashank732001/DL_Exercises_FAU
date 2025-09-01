import torch as t
from data import ChallengeDataset
from trainer import Trainer
from matplotlib import pyplot as plt
import numpy as np
import model
import pandas as pd
from sklearn.model_selection import train_test_split


# load the data from the csv file and perform a train-test-split
# this can be accomplished using the already imported pandas and sklearn.model_selection modules
data_file = pd.read_csv("data.csv", sep=';')
train_data_file, validation_data_file = train_test_split(data_file, test_size=0.2, random_state=42) # TODO

# set up data loading for the training and validation set each using t.utils.data.DataLoader and ChallengeDataset objects
train_dataset = ChallengeDataset(train_data_file, "train")
validation_dataset = ChallengeDataset(validation_data_file, "val")
train_loader = t.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
validation_loader = t.utils.data.DataLoader(validation_dataset, batch_size=64, shuffle=False)

# create an instance of our ResNet model
net = model.ResNet()

# set up a suitable loss criterion (you can find a pre-implemented loss functions in t.nn)
# set up the optimizer (see t.optim)
# create an object of type Trainer and set its early stopping criterion
criterion = t.nn.BCELoss() # binary-cross-entropy loss for binary classification
optimizer = t.optim.Adam(
    net.parameters(),
    lr=1e-4,                    # η
    betas=(0.9, 0.999),         # (μ, ρ)
    eps=1e-8,                   # ϵ to avoid division by 0
    weight_decay=1e-5           # optional L2 regularization
)

trainer = Trainer(model=net, crit=criterion, optim=optimizer,
                  train_dl=train_loader, val_test_dl=validation_loader, early_stopping_patience=10)

# go, go, go... call fit on trainer
res = trainer.fit(40)

# plot the results
plt.plot(np.arange(len(res[0])), res[0], label='train loss')
plt.plot(np.arange(len(res[1])), res[1], label='val loss')
plt.yscale('log')
plt.legend()
plt.savefig('losses.png')