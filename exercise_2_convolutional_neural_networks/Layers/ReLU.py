import numpy as np

# ReLU --> activation function
class ReLU:
    def __init__(self):
        self.trainable = False  # ReLU is not trainable, it does not have weights
    def forward(self, input_tensor): # returns inputs for the next layer (= output of the current layer)
        self.input_tensor = input_tensor # store input_tensor for backward pass
        output = np.zeros_like(input_tensor) # zeros_like() --> see cheat_sheet | create an array with the same shape as input_tensor, filled with zeros
        output[input_tensor > 0] = input_tensor[input_tensor > 0] # set output to input_tensor where input_tensor is positive
        
        # ALTERNATIVE # implementation:
        # output = np.maximum(0, input_tensor) # ReLU, source: https://www.kaggle.com/code/aisuko/rectified-linear-unit-relu# (s. 1_BasicFramework.pdf, p. 12)
        return output
        
    def backward(self, error_tensor): # returns the error for the previous layer
        return error_tensor * (self.input_tensor > 0) # gradient of ReLU: returns error-value if input was positive, else returns 0 (s. 1_BasicFramework.pdf, p. 13, formula (12))