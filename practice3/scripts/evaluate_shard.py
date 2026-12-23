"""Оценить часть из 50 эпизодов с общей последовательностью seed."""

import argparse
from pathlib import Path

import numpy as np
import torch

from env import PandaPickCubeEnv
from inference import load_bc_policy, run_episode_bc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--first", required=True, type=int)
    parser.add_argument("--last", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.first <= args.last <= 50:
        parser.error("Номера эпизодов должны лежать в диапазоне от 1 до 50.")

    torch.set_num_threads(1)
    seeds = np.random.RandomState(999).randint(0, 2**31, size=50)
    policy = load_bc_policy(str(args.checkpoint), "cpu")
    environment = PandaPickCubeEnv()
    try:
        completed = args.output.read_text(encoding="utf-8").splitlines() if args.output.exists() else []
        expected = [f"Episode {index}/50: " for index in range(args.first, args.last + 1)]
        if len(completed) > len(expected) or any(
            not line.startswith(prefix) for line, prefix in zip(completed, expected)
        ):
            raise ValueError(f"Некорректный диапазон в журнале {args.output}")
        with args.output.open("a", encoding="utf-8", buffering=1) as journal:
            for index in range(args.first + len(completed), args.last + 1):
                success, steps = run_episode_bc(environment, policy, "cpu", int(seeds[index - 1]))
                status = "success" if success else f"fail — {environment.get_rollout_diagnostic()}"
                line = f"Episode {index}/50: {status} ({steps} steps)"
                journal.write(line + "\n")
                print(line, flush=True)
    finally:
        environment.close()


if __name__ == "__main__":
    main()
