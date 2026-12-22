"""The four-layer GAT RaPP latency regressor from the Jetson kit."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import scatter


class RaPPGNNEncoder(nn.Module):
    def __init__(self, x, h):
        super().__init__()
        self.conv1 = GATConv(x, h)
        self.conv2 = GATConv(h, h)
        self.conv3 = GATConv(h, h)
        self.conv4 = GATConv(h, h)
        self.norm1 = nn.LayerNorm(h)
        self.norm2 = nn.LayerNorm(h)
        self.norm3 = nn.LayerNorm(h)
        self.norm4 = nn.LayerNorm(h)

    def forward(self, x, edge_index):
        for conv, norm in ((self.conv1, self.norm1), (self.conv2, self.norm2),
                           (self.conv3, self.norm3)):
            x = F.dropout(F.relu(norm(conv(x, edge_index))), 0.15, self.training)
        return self.norm4(self.conv4(x, edge_index))


class GlobalFeatureProcessor(nn.Module):
    def __init__(self, s, h):
        super().__init__()
        self.fc1 = nn.Linear(s, h)
        self.fc2 = nn.Linear(h, h)
        self.fc3 = nn.Linear(h, h)
        self.fc4 = nn.Linear(h, h)

    def forward(self, x):
        for layer in (self.fc1, self.fc2, self.fc3):
            x = F.dropout(F.relu(layer(x)), 0.15, self.training)
        return self.fc4(x)


class RaPP(nn.Module):
    def __init__(self, x=32, s=5, h=64):
        super().__init__()
        self.encoder = RaPPGNNEncoder(x, h)
        self.static_net = GlobalFeatureProcessor(s, h)
        self.head = nn.Sequential(
            nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(h, 1), nn.Softplus(),
        )

    def forward(self, data):
        nodes = self.encoder(data.x, data.edge_index)
        graph = scatter(nodes, data.batch, dim=0, dim_size=data.num_graphs, reduce="sum")
        static = self.static_net(data.static)
        return self.head(torch.cat((graph, static), dim=1)).flatten()
