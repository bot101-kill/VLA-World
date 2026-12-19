"""Checkpoint shape check only; add benchmark evaluation after a real data adapter exists."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.action_world_model import ActionWorldModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = ActionWorldModel(**cfg["model"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    m = cfg["model"]
    with torch.no_grad():
        out = model(torch.zeros(1, m["image_channels"], m["image_size"], m["image_size"]),
                    torch.ones(1, m["max_text_tokens"], dtype=torch.long),
                    torch.zeros(1, dtype=torch.long))
    print("Checkpoint loaded; output shapes:", {k: tuple(v.shape) for k, v in out.items()})
    print("Shape validation only. No robot-task or benchmark performance was evaluated.")


if __name__ == "__main__":
    main()
