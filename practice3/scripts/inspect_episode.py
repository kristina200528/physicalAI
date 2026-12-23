"""Показать структуру NPZ-эпизода и сохранить кадры с камеры."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path, default=Path("episode-frames.png"))
    args = parser.parse_args()

    with np.load(args.episode, allow_pickle=False) as episode:
        for key in ("obs", "actions", "dones", "success"):
            array = episode[key]
            print(f"{key}: shape={array.shape}, dtype={array.dtype}")
        frames = episode["obs"]
        actions = episode["actions"]
        dones = episode["dones"]
        success = bool(episode["success"].item())

    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) == 0:
        raise ValueError(f"Ожидалась непустая последовательность RGB-кадров, получено {frames.shape}")
    if actions.shape != (len(frames), 8) or dones.shape != (len(frames),):
        raise ValueError("Каждому кадру должны соответствовать вектор действия и флаг завершения.")

    indices = np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int)
    figure, axes = plt.subplots(1, len(indices), squeeze=False, figsize=(2.6 * len(indices), 3))
    for axis, index in zip(axes[0], indices, strict=True):
        axis.imshow(frames[index])
        axis.set_title(f"Шаг {index}")
        axis.axis("off")
    figure.suptitle(f"{args.episode.name} · {len(frames)} кадров · успех: {'да' if success else 'нет'}")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    print(f"Кадры сохранены в {args.output}")


if __name__ == "__main__":
    main()
