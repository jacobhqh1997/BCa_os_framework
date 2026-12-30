import argparse
import os
import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import timm
import torch
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked
from torch.utils.data import DataLoader, Dataset

COORD_PATTERN = re.compile(r"patch_x(\d+)_y(\d+).*\.png$", re.IGNORECASE)


class PatchImageDataset(Dataset):
    """Dataset of patch PNG images organized in per-slide subdirectories."""

    def __init__(self, image_dir: str, transform: Optional[Callable] = None) -> None:
        self.image_dir = image_dir
        self.transform = transform
        self.images = self._collect_images(image_dir)

    @staticmethod
    def _collect_images(path: str) -> List[str]:
        imgs: List[str] = []
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            for filename in sorted(filenames):
                if filename.lower().endswith(".png"):
                    imgs.append(os.path.join(dirpath, filename))
        return imgs

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[Any, Tuple[int, int], str]:
        img_path = self.images[idx]
        filename = os.path.basename(img_path)
        match = COORD_PATTERN.search(filename)
        if match is None:
            raise ValueError(f"Unable to parse patch coordinates from filename: {filename}")
        x, y = int(match.group(1)), int(match.group(2))

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, (x, y), img_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract patch features with Virchow2.")
    parser.add_argument("--image_dir", type=str, required=True, help="Root directory of patch PNG images.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save extracted .pt files.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for inference.")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader worker processes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model = timm.create_model(
        "hf-hub:paige-ai/Virchow2",
        pretrained=True,
        mlp_layer=SwiGLUPacked,
        act_layer=torch.nn.SiLU,
    )
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

    dataset = PatchImageDataset(args.image_dir, transform=transform)
    if len(dataset) == 0:
        print(f"No .png patch images found in {args.image_dir}.")
        return

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    features_dict: Dict[str, Dict[str, list]] = defaultdict(lambda: {"features": [], "coords": []})

    with torch.no_grad():
        for patches, (x_coords, y_coords), paths in dataloader:
            patches = patches.to(device)
            output = model(patches)
            class_token = output[:, 0]
            patch_tokens = output[:, 5:]
            features = torch.cat([class_token, patch_tokens.mean(dim=1)], dim=-1)

            for feat, x, y, path in zip(features, x_coords, y_coords, paths):
                slide_id = os.path.basename(os.path.dirname(os.path.abspath(path)))
                features_dict[slide_id]["features"].append(feat.cpu())
                features_dict[slide_id]["coords"].append((int(x.item()), int(y.item())))

    for slide_id, data in features_dict.items():
        save_path = os.path.join(args.output_dir, f"{slide_id}_features.pt")
        torch.save(
            {
                "features": torch.stack(data["features"]),
                "coords": data["coords"],
            },
            save_path,
        )


if __name__ == "__main__":
    main()
