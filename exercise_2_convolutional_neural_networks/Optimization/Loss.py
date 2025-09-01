import numpy as np

# small number for numerical stability --> to not get log(0) or division by zero
epsilon = np.finfo(float).eps # (s. 1_BasicFramework.pdf, p.17, bullet-point 1)

class CrossEntropyLoss:
    def __init__(self):
        pass
    def forward(self, prediction_tensor, label_tensor): # s. 1_BasicFramework.pdf (p.17)
        self.prediction_tensor = prediction_tensor # store for backward calculation
        # prediction_tensor holds the predicted probabilities for each class (e.g. [0.1, 0.8, 0.1] for class 1)
        # label_tensor holds the information about the correct class (e.g. [0, 1, 0] for class 1)
        logs = -np.log(prediction_tensor + epsilon) # -ln(ŷ_k + ε) | ε = small number for numerical stability to avoid log(0)
        # only consider predictions where the real class y = 1 --> represented by the label_tensor
        loss = np.sum(logs * label_tensor) # ∑^B -ln(ŷ_k + ε) | where y = 1 (--> multiplication with label_tensor), B = number of batches (s. 1_BasicFramework.pdf, p.17, formula (15))
        return loss
    def backward(self, label_tensor): # s. 1_BasicFramework.pdf (p.18)
        error_tensor = - label_tensor / (self.prediction_tensor + epsilon) # E_n = -y / (ŷ + ε) (s. 1_BasicFramework.pdf, p.18, formula (16))
        return error_tensor