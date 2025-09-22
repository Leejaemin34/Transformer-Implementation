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
class MLP(nn.Module):
    def __init__(self, x_dim = 784, h_dim = 256, y_dim = 10):
        super(MLP, self).__init__()
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.y_dim = y_dim
        self.lin_1 = nn.Linear(self.x_dim, self.h_dim)
        self.lin_2 = nn.Linear(self.h_dim, self.y_dim)
        self.init_param()

    def init_param(self):
        nn.init.kaiming_normal_(self.lin_1.weight)
        nn.init.zeros_(self.lin_1.bias)
        nn.init.kaiming_normal_(self.lin_2.weight)
        nn.init.zeros_(self.lin_2.bias)

    def forward(self, x):
        net = self.lin_1(x)
        net = F.relu(net)
        net = self.lin_2(net)
        return net


#Load MNIST dataset 
mnist_train = datasets.MNIST(root = './data/', train = True, transform = transforms.ToTensor(), download = True)
mnist_test = datasets.MNIST(root = './data/', train = False, transform = transforms.ToTensor(), download = True)

train_iter = torch.utils.data.DataLoader(mnist_train, batch_size = BATCH_SIZE, shuffle=True, num_workers=0)
test_iter = torch.utils.data.DataLoader(mnist_test, batch_size = BATCH_SIZE, shuffle=True, num_workers=0)

#init Model
M = MLP(x_dim = 784, h_dim = 256, y_dim = 10).to(device)
loss = nn.CrossEntropyLoss()
optm = optim.Adam(M.parameters(), lr=1e-3)

print("start training")
M.init_param()
M.train()
EPOCHS, print_every = 10, 1
for epoch in range(EPOCHS):
    loss_val_sum  = 0
    for batch_in, batch_out in train_iter:
        #FORWARD
        y_pred = M.forward(batch_in.view(-1, 28*28).to(device))
        loss_out = loss(y_pred,batch_out.to(device))

        #BACKWARD
        optm.zero_grad()
        loss_out.backward()
        optm.step()

        #loss
        loss_val_sum += loss_out
    loss_val_avg = loss_val_sum/len(train_iter)
    if((epoch%print_every)==0) or (epoch==(EPOCHS - 1)):
        train_accr = evaluate(M, train_iter, device)
        test_accr = evaluate(M, test_iter, device)
        print("epoch:[%d] loss: [%.3f] train_accr: [%.3f] test_accr: [%.3f]."%(epoch, loss_val_avg, train_accr, test_accr))
        print("Done")