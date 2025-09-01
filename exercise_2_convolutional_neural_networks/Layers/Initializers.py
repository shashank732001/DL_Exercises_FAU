import numpy as np

class Constant:
    def __init__(self, value=0.1):
        self.value = value

    def initialize(self, weights_shape, fan_in, fan_out):
        return np.ones(weights_shape) * self.value # (s. 2_CNN.pdf, p. 3)

class UniformRandom:
    def __init__(self):
        """we can initialize a param here if we need"""
    def initialize(self, weights_shape, fan_in, fan_out):
        return np.random.uniform(0, 1, weights_shape) # (s. 2_CNN.pdf, p. 3)

class Xavier:
    def __init__(self):
        """we can initialize a param here if we need"""
    def initialize(self, weights_shape, fan_in, fan_out):
        sigma = np.sqrt(2 / (fan_in + fan_out)) # (s. 2_CNN.pdf, p. 5)
        return np.random.normal(0, sigma, size=weights_shape) # https://numpy.org/doc/2.1/reference/random/generated/numpy.random.normal.html


class He:
    def __init__(self):
        """we can initialize a param here if we need"""

    def initialize(self, weights_shape, fan_in, fan_out):
        sigma = np.sqrt(2 / fan_in) # (s. 2_CNN.pdf, p. 6)
        return np.random.normal(0, sigma, size=weights_shape) # https://numpy.org/doc/2.1/reference/random/generated/numpy.random.normal.html
