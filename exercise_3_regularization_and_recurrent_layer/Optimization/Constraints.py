import numpy as np

class L2_Regularizer:
    def __init__(self, alpha):
        self.alpha = alpha

    def norm(self, weights):
        """
        Compute the L2 regularization loss: (alpha) * ||w||^2
        ref: 3_1_Regularization.pdf, p. 4
        """
        return (self.alpha ) * np.sum(weights ** 2)

    def calculate_gradient(self, weights):
        """
        Compute the gradient of L2 regularization: alpha * w

        shoudn't it be 2*alpha*w ????
        ref: 3_1_Regularization.pdf, p. 4
        """
        return self.alpha * weights

class L1_Regularizer:
    def __init__(self, alpha):
        self.alpha = alpha

    def norm(self, weights):
        """
        Compute the L1 regularization loss: alpha * ||w||_1
        ref: 3_1_Regularization.pdf, p.5
        """
        return self.alpha * np.sum(np.abs(weights))

    def calculate_gradient(self, weights):
        """
        Compute the gradient of L1 regularization: alpha * sign(w)
        ref: 3_1_Regularization.pdf, p.5
        """
        return self.alpha * np.sign(weights)