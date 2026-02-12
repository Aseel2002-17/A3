import random
import numpy as np
import torch as tr

seed = 4410624  # <<<<<<<<<<<<<<<< Your UPM ID Goes Here
random.seed(seed)
np.random.seed(seed)
tr.manual_seed(seed)


class SimpleFeedForwardNet(tr.nn.Module):

    def __init__(self):
        super().__init__()
        self.linear1 = tr.nn.Linear(784, 128, bias=True)
        self.linear2 = tr.nn.Linear(128, 64, bias=True)
        self.linear3 = tr.nn.Linear(64, 10, bias=True)
        #self.init_weights()

        tr.nn.init.kaiming_normal_(self.linear1.weight, nonlinearity='linear')
        tr.nn.init.zeros_(self.linear1.bias)
        tr.nn.init.kaiming_normal_(self.linear2.weight, nonlinearity='linear')
        tr.nn.init.zeros_(self.linear2.bias)
        tr.nn.init.kaiming_normal_(self.linear3.weight, nonlinearity='linear')
        tr.nn.init.zeros_(self.linear3.bias)



    def forward(self, x):
        x = self.linear1(x)
        x = self.linear2(x)
        x = self.linear3(x)

        return x


model = SimpleFeedForwardNet()  # Architecture
optimizer = tr.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)  # Optimizer

loss_fn = tr.nn.CrossEntropyLoss()  # Objective Function [DO NOT CHANGE !]
