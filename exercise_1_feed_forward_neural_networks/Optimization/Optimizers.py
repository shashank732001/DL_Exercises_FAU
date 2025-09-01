# Sgd (= Stochastic Gradient Descent)
class Sgd:
    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate
    def calculate_update(self, weight_tensor, gradient_tensor):
        return weight_tensor - self.learning_rate * gradient_tensor # (s. 1_BasicFramework.pdf, p. 5, formula (3))
        
