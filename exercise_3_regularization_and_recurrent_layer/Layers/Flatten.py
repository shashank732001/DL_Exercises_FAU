import numpy as np
from Layers.Base import BaseLayer

class Flatten(BaseLayer):
    def __init__(self):
        super().__init__() 
        self.input_shape = None

    def forward(self, input_tensor):
        self.input_shape = input_tensor.shape
        """
        Takes an input tensor of shape (batch_size, d1, d2, ..., dn)
        Converts each sample into a 1D vector, resulting in shape (batch_size, d1*d2*...*dn)
        """
        # reshape to (batch_size, -1), keeping batch dimension unchanged
        #ref:https://numpy.org/doc/2.0/reference/generated/numpy.reshape.html#numpy.reshape
        #-1 tells numpy:“Figure out the correct size for this dimension so the total number of elements is unchanged.”
        return input_tensor.reshape(self.input_shape[0], -1)

    def backward(self, error_tensor):
        # reshape the error back to the original input shape
        return error_tensor.reshape(self.input_shape)
