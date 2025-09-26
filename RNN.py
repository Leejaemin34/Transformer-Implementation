#ref = https://emeraldgoose.github.io/pytorch/rnn-impl/

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms

device = torch.device('cpu')
print(f"device: {device}")

#UTILS
BATCH_SIZE = 256

def evaluate(model, data_iter, device):
    with torch.no_grad():
        model.eval()
        n_total, n_correct = 0, 0
        for batch_in, batch_out in data_iter:
            y_target = batch_out.to(device)
            model_pred = model(batch_in.view(-1,28*28).to(device))
            _, y_pred = torch.max(model_pred.data, 1)
            n_correct += (y_target == y_pred).sum().item()
            n_total += batch_in.size(0)
        val_accr = (n_correct/n_total)
        model.train()
    return val_accr



#MODEL
class RNN(nn.Module):
    def __init__(self, x_dim = 784, h_dim = 256, y_dim = 10, layers = 1):
        super(RNN, self).__init__()
        self.h_dim = h_dim
        self.layers = layers
        self.lin_1 = nn.Linear(x_dim, h_dim)
        self.h_lin = nn.Linear(h_dim, h_dim)
        self.full = nn.Linear(h_dim, y_dim)
        self.b_h = 0


    
    def forward(self, x):
        B,T, _ = x.shape
        hidden = torch.zeros(B, self.h_dim)
        h_t = []
        for t in range(T):
            net = x[:, t, :]
            net = self.lin_1(net)
            hidden = net + self.h_lin(hidden, bias = False)
            hidden = torch.tanh(hidden + self.b_h)
            h_t.append(self.full(hidden))

        return torch.stack(h_t, dim = 1), hidden

    def backward(self, x):
        _, T, _ = x.shape


