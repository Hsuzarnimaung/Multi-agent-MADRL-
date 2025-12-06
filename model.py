import torch as th
import torch.nn as nn
import torch.nn.functional as F



class Critic(nn.Module):
    def __init__(self, n_agent, dim_observation, dim_action):
        super(Critic, self).__init__()
        self.n_agent = n_agent
        self.dim_observation = dim_observation
        self.dim_action = dim_action
        obs_dim = dim_observation * n_agent
        act_dim = self.dim_action * n_agent

        self.FC1 = nn.Linear(obs_dim, 1024)
        self.FC2 = nn.Linear(1024+act_dim, 512)
        #self.FC3 = nn.Linear(512, 300)
        self.lstm = nn.LSTM(input_size=512, hidden_size=300, batch_first=True)
        self.FC4 = nn.Linear(300, 1)

    # obs: batch_size * obs_dim
    def forward(self, obs, acts):

        result = F.relu(self.FC1(obs))
        combined = th.cat([result, acts], 1)
        result = F.relu(self.FC2(combined))
        x = result.unsqueeze(1)  # shape: (batch, seq=1, 512)

        x, (h, c) = self.lstm(x)
        x = h[-1]  # shape: (batch, 300)

        q = self.FC4(x)
        return q


class Actor(nn.Module):
    def __init__(self, dim_observation, dim_action):
        super().__init__()

        self.FC1 = nn.Linear(dim_observation, 500)

        # LSTM takes the 500 features
        self.lstm = nn.LSTM(
            input_size=500,
            hidden_size=300,
            batch_first=True
        )

        # FC2 now takes LSTM hidden size (300)
        self.FC2 = nn.Linear(300, 128)

        self.FC3 = nn.Linear(128, dim_action)

    def forward(self, obs):
        # Remove wrong last dimensions
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        x = F.relu(self.FC1(obs))  # (batch, 500)
        x = x.unsqueeze(1)  # (batch, 1, 500)

        x, (h, c) = self.lstm(x)  # h: (1, batch, 300)

        x = h[-1]  # (batch, 300)

        x = F.relu(self.FC2(x))
        x = th.tanh(self.FC3(x))
        return x

