import numpy as np
from Layers.Base import BaseLayer


class Dropout(BaseLayer):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability
        self.testing_phase = False

    def forward(self, input_tensor):
        if not self.testing_phase:
            b, f = input_tensor.shape
            """
            we create a matrix with random values between 0 and 1 same size as input 
            then check if the random value is less than self probability, we check less than coz we need to set activations less then 1-p
            and then multiply with 1/p to apply inversion, this si required to scale up the vales so our activation sum is near to the testing activation sum
            
            ref: 3_1_Regularization.pdf, p. 7
            """
            self.mask = (np.random.rand(b,f) < self.probability) / self.probability

            return input_tensor * self.mask
        else:
            return input_tensor

    def backward(self, error_tensor):

        """
        ref: 3_1_Regularization.pdf, p. 7
        """
        if not self.testing_phase:
            return error_tensor * self.mask
        else:
            return error_tensor