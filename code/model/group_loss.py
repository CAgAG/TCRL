import torch
import torch.nn.functional as F


class ClusteringConsistencyLoss:
    def __init__(self, num_clusters=10, temperature=0.1):
        super().__init__()
        self.num_clusters = num_clusters
        self.temperature = temperature

    def forward(self, llm_out_src, llm_out_his):
        B, _, D = llm_out_src.shape
        T = llm_out_his.shape[1]

        all_features = torch.cat(
            [llm_out_src.squeeze(1), llm_out_his.reshape(-1, D)], dim=0
        )

        total_samples = all_features.shape[0]

        with torch.no_grad():
            indices = torch.randperm(total_samples)[:self.num_clusters]
            centers = all_features[indices]

            distances = torch.cdist(all_features, centers)
            assignments = torch.argmin(distances, dim=1)

        src_assignments = assignments[:B]
        his_assignments = assignments[B:]

        his_assignments_reshaped = his_assignments.reshape(B, T)

        src_onehot = F.one_hot(
            src_assignments, num_classes=self.num_clusters
        ).float()
        his_onehot = F.one_hot(
            his_assignments_reshaped, num_classes=self.num_clusters
        ).float()

        his_avg = his_onehot.mean(dim=1)

        loss = F.kl_div(
            F.log_softmax(src_onehot, dim=1), his_avg, reduction="batchmean"
        )

        return loss


class GraphConsistencyLoss:
    def __init__(self, k_neighbors=5, alpha=0.5):
        self.k_neighbors = k_neighbors
        self.alpha = alpha

    def _build_graph(self, features):
        B = features.shape[0]

        distances = torch.cdist(features, features)
        distances.fill_diagonal_(float("inf"))

        _, indices = torch.topk(
            -distances, min(self.k_neighbors, max(B - 1, 0)), dim=1
        )

        adj_matrix = torch.zeros(B, B, device=features.device)
        for i in range(B):
            adj_matrix[i, indices[i]] = 1

        return adj_matrix

    def forward(self, llm_out_src, llm_out_his):
        B, _, D = llm_out_src.shape

        src_features = llm_out_src.squeeze(1)
        his_features = llm_out_his.reshape(-1, D)

        src_graph = self._build_graph(src_features)
        his_graph = self._build_graph(his_features)

        min_size = min(B, his_graph.size(0))
        src_graph = src_graph[:min_size, :min_size]
        his_graph = his_graph[:min_size, :min_size]

        graph_loss = F.mse_loss(src_graph, his_graph)

        feature_loss = F.mse_loss(
            src_features[:min_size], his_features[:min_size]
        )

        total_loss = self.alpha * graph_loss + (1 - self.alpha) * feature_loss

        return total_loss
