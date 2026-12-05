"""Run the five PandaPickCube experiments from Practice 2."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
LOGS = ROOT / "logs"
NUM_ENVS = 1024  # Tesla T4 profile, held fixed in every experiment.
EXPERIMENTS = {
    "baseline": (1001, None, None, "Без изменений в профиле T4"),
    "max_iters_500": (500, None, None, "max_iters: 1001 → 500"),
    "box_target_strong": (1001, "box_target", 40.0, "box_target = 40,0"),
    "qpos_strong": (1001, "robot_target_qpos", 30.0, "robot_target_qpos = 30,0"),
    "learning_rate_00003": (1001, "learning_rate", 0.0003, "learning_rate: 0,001 → 0,0003"),
}


def train_experiment(name):
    sys.path.insert(0, str(PROJ))
    import torch
    import train

    iters, parameter, value, _ = EXPERIMENTS[name]
    torch.manual_seed(1)
    registry = train.registry
    original_config = train.build_runner_cfg

    def environment_config(env_name):
        cfg = registry.get_default_config(env_name)
        if parameter in {"box_target", "robot_target_qpos"}:
            cfg.reward_config.scales[parameter] = value
        return cfg

    def runner_config(obs_size):
        cfg = original_config(obs_size)
        if parameter == "learning_rate":
            cfg["algorithm"]["learning_rate"] = value
        return cfg

    train.registry = SimpleNamespace(get_default_config=environment_config, load=registry.load)
    train.build_runner_cfg = runner_config
    sys.argv = ["train.py", "--exp_name", name, "--num_envs", str(NUM_ENVS),
                "--max_iters", str(iters), "--seed", "1", "--device", "cuda:0"]
    train.main()


def run_logged(arguments, log_path, label):
    print(f"\n{label}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen([sys.executable, "-u", *map(str, arguments)], cwd=ROOT, text=True,
                              encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                log.write(line)
                if re.search(r"Learning iteration\s+(?:0|[1-9]\d*00)/|Error:|Эпизод \d|Итого:|Обучение завершено", line):
                    print(line.rstrip(), flush=True)
            if process.wait():
                raise RuntimeError(f"Сбой {label}. См. {log_path}.")
    return log_path.read_text(encoding="utf-8")


def run_experiment(name):
    run_dir = LOGS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = run_dir / f"model_{EXPERIMENTS[name][0] - 1}.pt"
    train_log = run_dir / "training.log"
    if not (last_checkpoint.is_file() and train_log.exists() and "Обучение завершено" in train_log.read_text(encoding="utf-8")):
        training = run_logged([__file__, "--train-one", name], train_log, f"Обучение {name}")
    else:
        training = train_log.read_text(encoding="utf-8")

    record = run_dir / "evaluation.mp4"
    eval_log = run_dir / "evaluation.log"
    if not (record.is_file() and eval_log.exists() and "Готово!" in eval_log.read_text(encoding="utf-8")):
        evaluation = run_logged([PROJ / "inference.py", "--checkpoint", last_checkpoint,
                                 "--device", "cuda:0", "--seed", "42", "--episodes", "10",
                                 "--record", record], eval_log, f"Инференс {name}")
    else:
        evaluation = eval_log.read_text(encoding="utf-8")
    reward = float(re.findall(r"Mean reward:\s*([-\d.]+)", training)[-1])
    duration = int(re.findall(r"Обучение завершено за (\d+) с", training)[-1])
    grasped, placed, episodes = re.findall(r"захватов (\d+)/\d+,\s*success rate = (\d+)/(\d+)", evaluation)[-1]
    result = {"mean_reward": reward, "successes": int(placed), "episodes": int(episodes),
              "grasps": int(grasped), "training_seconds": duration, "num_envs": NUM_ENVS,
              "iterations": EXPERIMENTS[name][0], "seed": 1, "eval_seed": 42}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def write_table(results):
    baseline = results["baseline"]
    rows = ["# Практика 2. Сравнение экспериментов", "",
            "Гипотеза самостоятельного эксперимента: меньший начальный learning rate сделает обновления осторожнее, поэтому к тому же числу итераций mean_reward может снизиться. SR может остаться близким к baseline.", "",
            "| Эксперимент | Изменение | Mean reward | Δ награды | SR | Δ SR, п. п. | Обучение, с | Поведение по метрикам |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, result in results.items():
        reward = result["mean_reward"]
        placed = result["successes"]
        episodes = result["episodes"]
        delta_reward = reward - baseline["mean_reward"]
        delta_sr = 100 * (placed / episodes - baseline["successes"] / baseline["episodes"])
        rows.append(f"| {name} | {EXPERIMENTS[name][3]} | {reward:.2f} | {delta_reward:+.2f} | "
                    f"{placed}/{episodes} | {delta_sr:+.0f} | {result['training_seconds']} | "
                    f"Подъём: {result['grasps']}/{episodes}. Доставка: {placed}/{episodes}. |")
    rows += ["", "Аргументы запуска приведены в run.py. Все модели оценены без изменения весов награды, с одинаковыми начальными seed и по 10 эпизодов. SR учитывает доставку в пределах 0,05 м. Mean reward двух опытов с весами награды рассчитана по разным функциям, поэтому её абсолютные значения приведены для справки."]
    (ROOT / "results.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-one", choices=EXPERIMENTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.train_one:
        train_experiment(args.train_one)
        return

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax-cache"))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    results = {}
    for name in EXPERIMENTS:
        results[name] = run_experiment(name)
        write_table(results)


if __name__ == "__main__":
    main()
