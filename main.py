from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


@dataclass
class TilePrediction:
    index: int
    row: int
    col: int
    score: float


def _find_grid_bbox(image_bgr: np.ndarray) -> tuple[int, int, int, int]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = gray.shape
        return 0, 0, w, h

    h, w = gray.shape
    image_area = float(h * w)
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch
        if area < image_area * 0.08:
            continue
        aspect = cw / max(ch, 1)
        aspect_penalty = abs(1.0 - min(aspect, 1 / max(aspect, 1e-6)))
        score = area - (aspect_penalty * area * 0.25)
        candidates.append((score, (x, y, cw, ch)))

    if not candidates:
        return 0, 0, w, h

    _, (x, y, cw, ch) = max(candidates, key=lambda item: item[0])
    return x, y, cw, ch


def _detect_grid_size(grid_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=120,
        minLineLength=int(min(gray.shape) * 0.6),
        maxLineGap=12,
    )

    if lines is None:
        return 3

    vertical = 0
    horizontal = 0
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx < 8 and dy > gray.shape[0] * 0.5:
            vertical += 1
        elif dy < 8 and dx > gray.shape[1] * 0.5:
            horizontal += 1

    if vertical >= 4 and horizontal >= 4:
        return 4
    return 3


def _split_tiles(grid_bgr: np.ndarray, grid_size: int) -> list[Image.Image]:
    h, w = grid_bgr.shape[:2]
    tiles: list[Image.Image] = []
    for r in range(grid_size):
        for c in range(grid_size):
            y1 = int(r * h / grid_size)
            y2 = int((r + 1) * h / grid_size)
            x1 = int(c * w / grid_size)
            x2 = int((c + 1) * w / grid_size)
            tile_bgr = grid_bgr[y1:y2, x1:x2]
            tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
            tiles.append(Image.fromarray(tile_rgb))
    return tiles


def predict_tiles(image_path: Path, target: str, threshold: float = 0.26) -> tuple[int, list[TilePrediction]]:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Nie mozna wczytac pliku: {image_path}")

    x, y, w, h = _find_grid_bbox(image_bgr)
    grid_bgr = image_bgr[y : y + h, x : x + w]
    grid_size = _detect_grid_size(grid_bgr)
    tiles = _split_tiles(grid_bgr, grid_size)

    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id)
    model.eval()

    prompt = f"a photo of {target}"
    with torch.no_grad():
        inputs = processor(
            text=[prompt],
            images=tiles,
            return_tensors="pt",
            padding=True,
        )
        outputs = model(**inputs)
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        logits = (100.0 * image_embeds @ text_embeds.T).squeeze(-1)
        probs = logits.sigmoid().cpu().numpy()

    predictions: list[TilePrediction] = []
    for idx, score in enumerate(probs.tolist()):
        if score < threshold:
            continue
        predictions.append(
            TilePrediction(
                index=idx + 1,
                row=(idx // grid_size) + 1,
                col=(idx % grid_size) + 1,
                score=float(score),
            )
        )
    predictions.sort(key=lambda p: p.score, reverse=True)
    return grid_size, predictions


def main() -> None:
    image_path = Path("examples\\20260408101110.jpg")
    target = "bus"
    threshold = 0.5

    grid_size, selected = predict_tiles(image_path, target, threshold)
    print(f"Siatka: {grid_size}x{grid_size}")
    if not selected:
        print("Brak kafelkow powyzej progu.")
        return

    print("Zaznacz kafelki:")
    for p in selected:
        print(f"- idx={p.index} (r={p.row}, c={p.col}) score={p.score:.3f}")


if __name__ == "__main__":
    main()
