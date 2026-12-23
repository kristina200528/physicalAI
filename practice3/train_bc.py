"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy


def train_step(model, optimizer, obs_batch, action_batch):
    """Обновить модель по MSE между предсказанными и экспертными действиями."""
    optimizer.zero_grad()
    predicted_actions = model(obs_batch)
    loss = nn.functional.mse_loss(predicted_actions, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_root", default="logs", help="Каталог для журналов и весов")
    parser.add_argument("--resume", action="store_true", help="Продолжить с последней сохранённой эпохи")
    return parser.parse_args()


class EpisodeDataset(Dataset):
    """Ленивая обёртка над LeRobotDataset: один кадр = одна пара (obs, action)."""

    def __init__(self, data_dir: str):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.dataset = LeRobotDataset(
            repo_id="local/practice3",
            root=data_dir,
            video_backend="torchcodec",
        )
        print(
            f"Loaded {self.dataset.meta.total_episodes} episodes, "
            f"{len(self)} steps from {data_dir}"
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        obs = sample["observation.images.front"].to(torch.float32)
        action = sample["action"].to(torch.float32)
        return obs, action


def evaluate(model, eval_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for obs, actions in eval_loader:
            obs, actions = obs.to(device), actions.to(device)
            pred = model(obs)
            loss = criterion(pred, actions)
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def save_checkpoint(checkpoint, path):
    temporary_path = path + ".tmp"
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_dataset = EpisodeDataset(args.train_dir)
    eval_dataset = EpisodeDataset(args.eval_dir)

    pin = (device == "cuda")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )

    model = BCPolicy(action_dim=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    log_dir = os.path.join(args.log_root, args.exp_name)
    ckpt_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path = os.path.join(ckpt_dir, "last.pt")
    best_path = os.path.join(ckpt_dir, "best.pt")

    best_eval_loss = float("inf")
    best_epoch = 0
    start_epoch = 1
    if args.resume and os.path.isfile(last_path):
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        start_epoch = state["epoch"] + 1
        if os.path.isfile(best_path):
            best_state = torch.load(best_path, map_location="cpu", weights_only=True)
            best_epoch = best_state["epoch"]
            best_eval_loss = best_state["eval_loss"]
        print(f"Возобновление со следующей эпохи: {start_epoch}")
        if start_epoch > args.epochs:
            print(f"Обучение уже завершено. Чекпоинт: {last_path}")
            return

    writer = SummaryWriter(log_dir=log_dir, purge_step=start_epoch if start_epoch > 1 else None)

    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for obs, actions in train_loader:
            obs, actions = obs.to(device), actions.to(device)
            loss_value = train_step(model, optimizer, obs, actions)
            train_loss_sum += loss_value
            n_batches += 1

        train_loss = train_loss_sum / max(n_batches, 1)
        eval_loss = evaluate(model, eval_loader, criterion, device)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/loss", eval_loss, epoch)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "eval_loss": eval_loss,
            "train_loss": train_loss,
            "torch_rng_state": torch.get_rng_state(),
        }
        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            best_epoch = epoch
            save_checkpoint(checkpoint, best_path)
        save_checkpoint(checkpoint, last_path)
        writer.flush()

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | "
              f"{elapsed:.0f}s")

    writer.close()

    print()
    print(f"Checkpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
