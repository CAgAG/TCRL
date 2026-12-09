import torch
from torch import nn
from torch_scatter import scatter


class GlobalMemory(nn.Module):
    def __init__(self, n_nodes, hid_dim, device):
        super().__init__()
        self.n_nodes = n_nodes
        self.device = device
        self.dims = hid_dim
        self.memory_gru = nn.Parameter(torch.zeros(n_nodes, hid_dim, device=device), requires_grad=False)
        self.memory_updater = nn.GRUCell(hid_dim, hid_dim)
        self.message_updater = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid_dim)
        )

    def get_updated_memory(self, nodes, node_embedding, update_memory=True):
        message = torch.cat([self.memory_gru[nodes], node_embedding], dim=1)
        unique_nodes, inverse = torch.unique(nodes, return_inverse=True)
        message = self.message_updater(scatter(message, inverse, reduce="mean", dim=0))
        updated = self.memory_updater(message)
        if update_memory:
            self.memory_gru[unique_nodes] = updated
        return updated[inverse]

    def detach_all(self):
        self.memory_gru.detach_()

    def init_memory(self):
        with torch.no_grad():
            self.memory_gru.detach_().zero_()
