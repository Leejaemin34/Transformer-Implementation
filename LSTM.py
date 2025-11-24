import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms

device = torch.device('cpu')
print(f"device: {device}")

#MODEL
class LSTMcell(nn.Module):
    def __init__(self, x_dim = 784, h_dim = 256, y_dim = 10, layers = 1):
        super(LSTMcell, self).__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.h_dim = h_dim
        self.layers = layers
        self.x2h = nn.linear(x_dim, 4*h_dim)
        self.h2h = nn.linear(h_dim, 4*h_dim)
        self.init_param()

    def init_param(self):
        nn.init.kaiming_normal_(self.x2h.weight)
        nn.init.zeros_(self.x2h.bias)
        nn.init.kaiming_normal_(self.h2h.weight)
        nn.init.zeros_(self.h2h.bias)



