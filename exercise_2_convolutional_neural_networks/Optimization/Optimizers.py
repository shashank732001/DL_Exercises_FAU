import numpy as np
# Sgd (= Stochastic Gradient Descent)
class Sgd:
    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate
    def calculate_update(self, weight_tensor, gradient_tensor):
        return weight_tensor - self.learning_rate * gradient_tensor # (s. 1_BasicFramework.pdf, p. 5, formula (3))
        
class SgdWithMomentum:
    def __init__(self, learning_rate, momentum_rate):
        self.learning_rate = learning_rate
        self.momentum_rate = momentum_rate
        self.velocity = None  # let's initiate velocity with nome value, can create array later based on weight shape

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.velocity is None:
            self.velocity = np.zeros_like(weight_tensor)
        self.velocity = self.momentum_rate * self.velocity - self.learning_rate * gradient_tensor # (s. 2_CNN.pdf, p. 7)
        return weight_tensor + self.velocity


class Adam:
    def __init__(self, learning_rate, mu, rho):
        """
        reference: # (s. 2_CNN.pdf, p. 9)
        here we initialize v and r with none and then based on weight shape we can create array for that
        """
        self.learning_rate = learning_rate  # η
        self.mu = mu                        # μ (beta1)
        self.rho = rho                      # ρ (beta2)
        self.v = None                       # v: first moment (momentum/mean)
        self.r = None                       # r: second moment (variance)
        self.k = 0                          # k: time step (exponent)
        self.eps = np.finfo(float).eps      # ε: for numerical stability

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.v is None:
            self.v = np.zeros_like(weight_tensor)
        if self.r is None:
            self.r = np.zeros_like(weight_tensor)
        self.k += 1

        g = gradient_tensor                        # g^(k)
        self.v = self.mu * self.v + (1 - self.mu) * g   # v^(k)
        self.r = self.rho * self.r + (1 - self.rho) * (g ** 2)  # r^(k) ref:https://ml-explained.com/blog/adam-explained

        v_hat = self.v / (1 - self.mu ** self.k)         # bias-corrected mean
        r_hat = self.r / (1 - self.rho ** self.k)        # bias-corrected variance

        return weight_tensor - self.learning_rate * (v_hat / (np.sqrt(r_hat) + self.eps))