from torch.utils.data import Dataset
import torch
from pathlib import Path
from skimage.io import imread
from skimage.color import gray2rgb
import numpy as np
import torchvision as tv
import pandas as pd

train_mean = [0.59685254, 0.59685254, 0.59685254]
train_std = [0.16043035, 0.16043035, 0.16043035]

# Docu: https://docs.pytorch.org/tutorials/beginner/data_loading_tutorial.html
class ChallengeDataset(Dataset):
    def __init__(self, data, mode):
        """
        data-types:
            data: pandas.datafram   (stores the information found in the file ”data.csv”)
            mode: string            ("val" or "train")
            _transform: tv.transforms.Compose
        """

        self.data = data
        self.mode = mode

        """
        Compose is a tool for setting up data augmentation functions.
        Goal: Augment the data in Training and Validation to train the model an a brider data-range

        transforms overview:

        ToPILImage(): transform a NumPy array or Tensor (with values [0–255]) to a PIL image (mode e.g. 'RGB')
        ToTensor(): transform a PIL image or NumPy array (with values [0–255]) to a FloatTensor (values [0.0 – 1.0], shape [C,H,W])
        Normalize(mean, std): transform a FloatTensor (values [0.0 – 1.0]) to a normalized FloatTensor 
                      by channel-wise standardization: (x - mean) / std
        

        Which transformers can we add?

        1. Geometric transforms – spatial robustness:
        RandomRotation(degrees=360) --> cracks can appear at any angle, so full 360° makes sense.
        RandomHorizontalFlip() / RandomVerticalFlip() --> Flip symmetries simulate varied mounting or inspection perspectives.

        2. Photometric transforms – robustness to lighting/capture conditions:
        ColorJitter(brightness=0.2, contrast=0.2) --> Simulates different lighting or camera exposure. Be conservative so inactive regions (black spots) stay distinguishable.
        RandomGrayscale(p=0.1) --> Could help generalization if colors are not important.

        3. Noise & blur – sensor noise, imperfect capture
        GaussianBlur(kernel_size=3) --> Helps robustness to slight blur from camera optics.
        GaussianNoise (custom) --> Simulate electronic noise or dirt on lens – especially if seen in real-world data.
        """
        
        if self.mode == "train": # training
            # TODO play with adding transformers
            self._transform = tv.transforms.Compose([
                tv.transforms.ToPILImage(),                                 # dafault from exercise description
                # tv.transforms.RandomRotation(degrees=360),                  # Cracks at any angle
                tv.transforms.RandomHorizontalFlip(p=0.5),          # Flip left/right
                tv.transforms.RandomVerticalFlip(p=0.5),            # Flip up/down
                tv.transforms.ToTensor(),                                   # dafault from exercise description
                tv.transforms.Normalize(mean=train_mean, std=train_std),     # dafault from exercise description

                # tv.transforms.RandomRotation(degrees=360),         # Cracks at any angle
                # tv.transforms.RandomHorizontalFlip(p=0.5),          # Flip left/right
                # tv.transforms.RandomVerticalFlip(p=0.5),            # Flip up/down
            ])
        else: # validation
            # TODO play with adding transformers
            self._transform = tv.transforms.Compose([
                tv.transforms.ToPILImage(),                                 # dafault from exercise description
                tv.transforms.ToTensor(),                                   # dafault from exercise description
                tv.transforms.Normalize(mean=train_mean, std=train_std)     # dafault from exercise description
            ])
        
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        # extract image path
        image_path = self.data.iloc[index, 0]
        # load image
        image_gray_scale = imread(image_path, as_gray=True)
        # convert gray-scale image to rgb
        image_rgb = gray2rgb(image_gray_scale)
        # apply transforms
        image_tensor = self._transform(image_rgb)

        # extract labels
        label = self.data.iloc[index, 1:3].values.astype(int)
        # transform label tensor
        label_tensor = torch.tensor(label, dtype=torch.float)

        return image_tensor, label_tensor
