"""Synthetic training-loop smoke test. Replace synthetic targets with a real dataset adapter."""
from pathlib import Path
import argparse
import json
import sys
import yaml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.action_world_model import ActionWorldModel, loss_fn
from src.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text())
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionWorldModel(**cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["learning_rate"])
    model.train()
    records = []
    for step in range(cfg["train"]["steps"]):
        b = cfg["train"]["batch_size"]
        m = cfg["model"]
        x = torch.rand(b, m["image_channels"], m["image_size"], m["image_size"], device=device)
        tokens = torch.randint(1, m["text_vocab_size"], (b, m["max_text_tokens"]), device=device)
        embodiment = torch.randint(0, m["num_embodiments"], (b,), device=device)
        y_action = torch.randn(b, m["action_horizon"], m["action_dim"], device=device)
        y_future = torch.randn(b, m["latent_dim"], device=device)
        out = model(x, tokens, embodiment)
        loss, metrics = loss_fn(out, y_action, y_future)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        records.append({"step": step, "loss": float(loss.detach().cpu()),
                        "action_loss": float(metrics["action_loss"].cpu()),
                        "world_loss": float(metrics["world_loss"].cpu())})
    run_dir = root / cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg}, run_dir / "smoke.pt")
    (run_dir / "metrics.json").write_text(json.dumps(records, indent=2))
    print(f"Synthetic smoke training complete on {device}; artifacts: {run_dir}")
    print("These outputs validate code execution only; they are not real task results.")


if __name__ == "__main__":
    main()
