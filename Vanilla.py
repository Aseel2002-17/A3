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
        self.linear1 = tr.nn.Linear(784, 512)
        self.linear2 = tr.nn.Linear(512, 256)
        self.linear3 = tr.nn.Linear(256, 10)


        self.act = tr.nn.GELU()
        #self.init_weights()


        # Initializers
        tr.nn.init.xavier_normal_(self.linear1.weight)
        tr.nn.init.zeros_(self.linear1.bias)

        tr.nn.init.xavier_normal_(self.linear2.weight)
        tr.nn.init.zeros_(self.linear2.bias)

        tr.nn.init.xavier_normal_(self.linear3.weight)
        tr.nn.init.zeros_(self.linear3.bias)



    def forward(self, x):
        x = self.act(self.linear1(x))
        x = self.act(self.linear2(x))
        x = self.linear3(x)
        return x


model = SimpleFeedForwardNet()  # Architecture
optimizer = tr.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4) # Optimizer

loss_fn = tr.nn.CrossEntropyLoss()  # Objective Function [DO NOT CHANGE !]
