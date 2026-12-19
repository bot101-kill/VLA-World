"""Small, inspectable action + predictive-dynamics baseline (not a pretrained VLA)."""
from __future__ import annotations

import torch
from torch import nn


class TinyVisionLanguageEncoder(nn.Module):
    """Toy image/text encoder for smoke tests; replace with a licensed pretrained VLM."""
    def __init__(self, image_channels: int, hidden_dim: int, vocab_size: int,
                 max_text_tokens: int, image_size: int):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(image_channels, 32, kernel_size=5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, hidden_dim),
        )
        self.token = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.text_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, image: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        visual = self.image(image)
        mask = (token_ids != 0).float().unsqueeze(-1)
        text = (self.token(token_ids) * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return self.norm(visual + self.text_proj(text))


class ActionWorldModel(nn.Module):
    """Predict action chunks and next latent state, conditioned on embodiment ID."""
    def __init__(self, image_channels=3, hidden_dim=128, action_dim=7,
                 action_horizon=4, num_embodiments=2, vocab_size=256,
                 max_text_tokens=16, image_size=64, latent_dim=64):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.encoder = TinyVisionLanguageEncoder(
            image_channels, hidden_dim, vocab_size, max_text_tokens, image_size)
        self.embodiment = nn.Embedding(num_embodiments, hidden_dim)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, action_horizon * action_dim),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(hidden_dim * 2 + action_horizon * action_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, image, token_ids, embodiment_id, future_latent=None):
        state = self.encoder(image, token_ids)
        emb = self.embodiment(embodiment_id)
        conditioned = torch.cat([state, emb], dim=-1)
        actions = self.action_head(conditioned).view(
            image.shape[0], self.action_horizon, self.action_dim)
        predicted_future = self.dynamics(torch.cat(
            [conditioned, actions.flatten(1)], dim=-1))
        return {"actions": actions, "predicted_future_latent": predicted_future,
                "state_latent": self.to_latent(state)}


def loss_fn(outputs, target_actions, target_future_latent, world_loss_weight=1.0):
    """Supervised action regression + predictive latent objective.

    target_future_latent must be produced from the actual future observation by the
    dataset pipeline; do not expose future observations to the model input.
    """
    action_loss = torch.nn.functional.smooth_l1_loss(outputs["actions"], target_actions)
    world_loss = torch.nn.functional.mse_loss(
        outputs["predicted_future_latent"], target_future_latent)
    return action_loss + world_loss_weight * world_loss, {
        "action_loss": action_loss.detach(), "world_loss": world_loss.detach()}
