import torch
import torch.nn as nn
import torch.nn.functional as F


class DPRLoss(nn.Module):
    def __init__(self, temperature: float = 0.05, normalize: bool = True):
        """
        @param temperature: Divides the similarity scores. Cosine similarities lie in [-1, 1],
                            so without a small temperature the softmax would be almost uniform.
        @param normalize: If True, use cosine similarity instead of the raw dot product.
        """
        super().__init__()
        self.temperature = temperature
        self.normalize = normalize

    def forward(self, queries: torch.tensor, documents: torch.tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between each query and all passages in the batch,
        where the passage at the same batch position is the positive (in-batch negatives).

        Returns: A 1d torch tensor with one loss per query
        """
        if self.normalize:
            queries = F.normalize(queries, dim=-1)
            documents = F.normalize(documents, dim=-1)

        scores = queries @ documents.T / self.temperature  # [batch_size, batch_size]
        targets = torch.arange(queries.size(0), device=queries.device)
        return F.cross_entropy(scores, targets, reduction="none")
