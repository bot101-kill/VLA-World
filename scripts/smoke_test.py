"""Shape/gradient smoke test using synthetic tensors; not a task-performance test."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.models.action_world_model import ActionWorldModel, loss_fn


def main():
    batch, horizon, action_dim, latent_dim = 8, 4, 7, 64
    model = ActionWorldModel(action_horizon=horizon, action_dim=action_dim)
    image = torch.rand(batch, 3, 64, 64)
    tokens = torch.randint(1, 256, (batch, 16))
    embodiment = torch.randint(0, 2, (batch,))
    target_actions = torch.randn(batch, horizon, action_dim)
    target_future = torch.randn(batch, latent_dim)
    out = model(image, tokens, embodiment)
    assert out["actions"].shape == target_actions.shape
    assert out["predicted_future_latent"].shape == target_future.shape
    loss, metrics = loss_fn(out, target_actions, target_future)
    loss.backward()
    assert torch.isfinite(loss)
    print(f"PASS: model shapes, finite loss, gradients; loss={loss.item():.4f}")
    print("This synthetic smoke test is not evidence of benchmark performance.")


if __name__ == "__main__":
    main()
