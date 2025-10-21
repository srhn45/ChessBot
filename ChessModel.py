import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=3, padding="same"),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 64, kernel_size=3, padding="same"),
            nn.BatchNorm2d(64),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.conv(x))


class ChessModel(nn.Module):
    def __init__(self, num_classes=4096, num_resnets=3, num_skips=2):
        super().__init__()
        self.input_conv = nn.Conv2d(16, 64, kernel_size=3, padding="same")
        self.relu = nn.ReLU()
        self.num_skips = num_skips

        self.resnets = nn.ModuleList()

        for _ in range(num_skips):
            group = nn.Sequential(*[ResidualBlock() for _ in range(num_resnets)])
            self.resnets.append(group)

        self.flatten = nn.Flatten()
        self.linear = nn.Linear(64*8*8, 2048)
        self.linear1 = nn.Linear(2048, 2048)
        self.linear2 = nn.Linear(2048, num_classes)

        self.eval_linear = nn.Linear(64*8*8, 2048)
        self.evaluator = nn.Linear(2048, 1)

        for layer in [self.linear, self.linear1, self.linear2, self.evaluator, self.eval_linear]:
            nn.init.xavier_uniform_(layer.weight)


    def forward(self, x):
        x = self.relu(self.input_conv(x))  

        for group in self.resnets:
            x = x + group(x)
                          
        x = self.flatten(x)

        move_x = self.relu(self.linear(x))
        move_x = self.relu(self.linear1(move_x))
        move = self.linear2(move_x)

        value_x = self.relu(self.eval_linear(x))
        value = torch.tanh(self.evaluator(value_x))                    
        return move, value