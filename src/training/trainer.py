import torch
import torch.nn as nn
from src.training.loss import DPRLoss

class Trainer:
    def __init__(self, temperature: float = 0.05):
        self.criterion = DPRLoss(temperature=temperature, normalize=True)

    def train(
        self,
        query_encoder: nn.Module,
        document_encoder: nn.Module,
        train_loader,
        num_epochs: int,
        learning_rate: float,
        device: torch.device,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
    ):
        query_encoder.to(device)
        document_encoder.to(device)
        query_encoder.train()
        document_encoder.train()

        # If the two encoders are the same object (shared weights), only pass each parameter once.
        parameters = list({id(p): p for p in
                           list(query_encoder.parameters()) + list(document_encoder.parameters())
                           }.values())

        optimizer = torch.optim.AdamW(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Learning rate schedule: linear warmup from 0 to learning_rate, then linear decay to 0.
        # Transformers trained from scratch are unstable if they start at the full learning rate.
        total_steps = num_epochs * len(train_loader)
        warmup_steps = max(1, int(warmup_ratio * total_steps))

        def lr_lambda(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        epoch_losses = []
        for epoch in range(num_epochs):
            total_loss = 0.0
            n_batches = 0

            for (
                query_tokens,
                query_attention_mask,
                document_tokens,
                document_attention_mask,
            ) in train_loader:
                query_tokens = query_tokens.to(device)
                query_attention_mask = query_attention_mask.to(device)
                document_tokens = document_tokens.to(device)
                document_attention_mask = document_attention_mask.to(device)

                query_vectors = query_encoder(query_tokens, query_attention_mask)
                document_vectors = document_encoder(
                    document_tokens,
                    document_attention_mask,
                )
                # Each query is paired with the passage at the same batch position.
                per_query_losses = self.criterion(query_vectors, document_vectors)
                loss = per_query_losses.mean()
                # Clears gradients from the previous batch.
                optimizer.zero_grad()
                # Update both encoders.
                loss.backward()
                # Gradient clipping: stops single bad batches from making huge updates.
                torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                n_batches += 1

            # The average loss is the mean batch loss for that epoch.
            average_loss = total_loss / max(n_batches, 1)
            epoch_losses.append(average_loss)
            print(f"Epoch {epoch + 1}/{num_epochs}, loss: {average_loss:.4f}, "
                  f"lr: {scheduler.get_last_lr()[0]:.2e}")

        return epoch_losses
