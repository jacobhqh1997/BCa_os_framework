import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Network.MacroVisionNet import MacroVisionNet


class MacroMapDataset(Dataset):
    """Dataset of multi-channel macro-level tissue maps stored as .npy arrays."""

    def __init__(self, input_dir: str, input_size: int = 336) -> None:
        self.input_dir = input_dir
        self.input_size = input_size
        self.files = self._collect_files(input_dir)

    @staticmethod
    def _collect_files(path: str) -> List[str]:
        files: List[str] = []
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            for filename in sorted(filenames):
                if filename.lower().endswith(".npy"):
                    files.append(os.path.join(dirpath, filename))
        return files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        filepath = self.files[idx]
        array = np.load(filepath)
        if array.ndim != 3:
            raise ValueError(f"Expected a 3D array (H, W, C) in {filepath}, got shape {array.shape}")

        tensor = torch.from_numpy(np.ascontiguousarray(array)).float().permute(2, 0, 1)
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(self.input_size, self.input_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        return tensor, filepath


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    cleaned_state_dict = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned_state_dict, strict=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract macro-level features with MacroVisionNet.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing macro .npy files.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save extracted .pt files.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to MacroVisionNet checkpoint.")
    parser.add_argument("--in_channels", type=int, default=8, help="Number of channels in macro maps.")
    parser.add_argument("--input_size", type=int, default=336, help="Spatial size to resize macro maps to.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for inference.")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader worker processes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = MacroMapDataset(args.input_dir, input_size=args.input_size)
    if len(dataset) == 0:
        print(f"No .npy files found in {args.input_dir}.")
        return

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = MacroVisionNet(in_channels=args.in_channels)
    load_checkpoint(model, args.checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    with torch.no_grad():
        for inputs, filepaths in dataloader:
            inputs = inputs.to(device)
            features, _ = model(inputs)
            for feat, filepath in zip(features, filepaths):
                slide_id = os.path.splitext(os.path.basename(filepath))[0]
                save_path = os.path.join(args.output_dir, f"{slide_id}.pt")
                torch.save(feat.cpu(), save_path)


if __name__ == "__main__":
    main()
