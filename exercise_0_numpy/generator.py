import os.path
import json
import scipy.misc
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
from skimage.transform import rotate
import random
import matplotlib.pyplot as plt
import math

# In this exercise task you will implement an image generator. Generator objects in python are defined as having a next function.
# This next function returns the next generated object. In our case it returns the input of a neural network each time it gets called.
# This input consists of a batch of images and its corresponding labels.
class ImageGenerator:
    def __init__(self, file_path, label_path, batch_size, image_size, rotation=False, mirroring=False, shuffle=False):
        # Define all members of your generator class object as global members here.
        # These need to include:
        # the batch size
        # the image size
        # flags for different augmentations and whether the data should be shuffled for each epoch
        # Also depending on the size of your data-set you can consider loading all images into memory here already.
        # The labels are stored in json format and can be directly loaded as dictionary.
        # Note that the file names correspond to the dicts of the label dictionary.

        self.class_dict = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog',
                           7: 'horse', 8: 'ship', 9: 'truck'}
        
        self.file_path = file_path
        self.label_path = label_path
        self.batch_size = batch_size
        self.image_size = image_size
        self.rotation = rotation
        self.mirroring = mirroring
        self.shuffle = shuffle
        self.current_epoch_id = 0
        self.increment_epoch_count = 0
        self.current_img_id = 0

        self.base_path = os.path.dirname(os.path.abspath(__file__)) # robust-solution: get full-path of main.py
        self.full_label_path = os.path.join(self.base_path, self.label_path) # add relative label-path
        self.full_file_path = os.path.join(self.base_path, file_path) # add relative file_path

        # check if label_path exists
        if not os.path.exists(self.full_label_path):
            raise FileNotFoundError(f"can't find file: {self.full_label_path}")

        # load labels
        with open(self.full_label_path, 'r') as file: # 'r' for read
            self.labels = json.load(file)

        # set list of index for random picking of data-sets
        self.available_ids = list(range(len(self.labels))) # from 0 to len(self.labels)
        self.already_shuffled = False

    def next(self):
        # This function creates a batch of images and corresponding labels and returns them.
        # In this context a "batch" of images just means a bunch, say 10 images that are forwarded at once.
        # Note that your amount of total data might not be divisible without remainder with the batch_size.
        # Think about how to handle such cases

        # increment epoch if necessary
        if self.increment_epoch_count > 0:
            self.current_epoch_id += self.increment_epoch_count
            self.increment_epoch_count = 0
        
        images = []
        labels = []

        # check if we have to shuffle
        if self.shuffle and not self.already_shuffled: # not shuffled yet
            # --> we have to shuffle
            random.shuffle(self.available_ids)
            self.already_shuffled = True

        for _ in range(self.batch_size):
            self.current_img_id = self.available_ids.pop(0) # get first element of the available ids
            
            # load an image
            img = self.loadImage(self.current_img_id)
            # resize img
            if self.image_size:
                img = self.resize_img(img)
            img = self.augment(img)
            images.append(img)

            # load a label
            label_id = self.labels[str(self.current_img_id)]
            label = int(label_id)
            labels.append(label)

            # check epoch-counter
            if len(self.available_ids) == 0:
                # --> all items have been chosen --> reset
                self.available_ids = list(range(len(self.labels))) # from 0 to len(self.labels)
                self.already_shuffled = False
                self.increment_epoch_count += 1

                # check if we have to shuffle
                if self.shuffle and not self.already_shuffled: # not shuffled yet
                    # --> we have to shuffle
                    random.shuffle(self.available_ids)
                    self.already_shuffled = True
        
        return np.array(images), np.array(labels)

    def augment(self,img):
        # this function takes a single image as an input and performs a random transformation
        # (mirroring and/or rotation) on it and outputs the transformed image
        
        # rotate img
        if self.rotation:
            degree = random.choice([90, 180, 270])
            img = self.rotate_img(img, degree)
        # mirroring img
        if self.mirroring:
            if random.choice([True, False]): # randomly choosing wether to flip or not
                img = self.mirror_img(img)

        return img
    def current_epoch(self):
        return self.current_epoch_id
    def class_name(self, x):
        return self.class_dict[x]
    def show(self):
        # In order to verify that the generator creates batches as required, this functions calls next to get a
        # batch of images and labels and visualizes it.
        images, labels = self.next()
        rows, columns = self.get_best_grid_size(self.batch_size)

        img_size = 3
        font_size = 5 * img_size

        # create figure
        figure = plt.figure(figsize=(columns * img_size, rows * img_size))

        for i in range(len(images)):
            subplot = figure.add_subplot(rows, columns, i + 1)
            subplot.imshow(images[i])
            classname = self.class_name(labels[i])
            subplot.set_title(f"{classname}", fontsize=font_size)
            subplot.axis('off')

        plt.tight_layout() # so that images and labels fit in smoothly within the overall figure
        plt.show()
    #
    #
    #
    # helper-functions
    def loadImage(self, img_id):
        img_filename = str(img_id) + ".npy"
        img_path = os.path.join(self.full_file_path, img_filename)

        # check if img_path exists
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"can't find file: {img_path}")

        # load image
        return np.load(img_path)
    def resize_img(self, img):
        return resize(img, self.image_size, anti_aliasing=True)
    def mirror_img(self, img):
        return np.fliplr(img) # flip{lr}: "lr" means from left to right
    def rotate_img(self, img, degree):
        return rotate(img, angle=degree, resize=False)
    def get_best_grid_size(self, batch_size):
        # we want to satisfy the following criteria
        # rows × cols ≥ batch_size
        # abs(rows - cols) is minimized

        min_difference = float('inf')
        for i in range(batch_size):
            rows = i + 1
            columns = math.ceil(batch_size / rows)

            if rows * columns >= batch_size: # enough space?
                difference = abs(rows-columns)
                if difference < min_difference:
                    min_difference = difference
                    final_rows = rows
                    final_columns = columns

        return final_rows, final_columns