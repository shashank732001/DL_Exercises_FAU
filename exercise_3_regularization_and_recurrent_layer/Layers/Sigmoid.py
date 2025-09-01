import numpy as np
from Layers.Base import BaseLayer

class Sigmoid(BaseLayer):
    def __init__(self):
        super().__init__()
        self.activations = None

    def forward(self, input_tensor):
        """
        ref: 3_2_Recurrent.pdf, p. 1
        """

        self.activations = 1 / (1 + np.exp(-input_tensor))
        return self.activations

    def backward(self, error_tensor):
        """
        ref: 3_2_Recurrent.pdf, p. 1
        also refer to the point "Observe that the derivative can be solely expressed in terms of the activation!"
        """
        return error_tensor * self.activations * (1 - self.activations)
