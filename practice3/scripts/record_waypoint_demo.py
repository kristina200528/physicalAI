"""Записать демонстрацию Panda с заранее выбранными точками движения."""

import numpy as np

from env import PandaPickCubeEnv
from expert_scripted import ScriptedExpert
from teleop import save_npz_episode


def main():
    env = PandaPickCubeEnv()
    try:
        seed = 41
        image = env.reset(seed=seed)
        ik = ScriptedExpert(env)
        cube = env.data.xpos[env._cube_body_id].copy()
        target = env.model.body_pos[env._target_body_id].copy()
        observations = []
        actions = []

        # Оператор задаёт точки подвода, захвата, подъёма и переноса.
        approach = cube + np.array([0.0, 0.0, 0.08])
        lift = cube + np.array([0.0, 0.0, 0.20])
        over_target = target + np.array([0.0, 0.0, 0.09])
        waypoints = (
            (approach, 1.0, 35, 0.018),
            (cube, 1.0, 30, 0.008),
            (cube, -1.0, 8, None),
            (lift, -1.0, 35, 0.018),
            (over_target, -1.0, 45, 0.015),
            (target, -1.0, 25, None),
        )
        for index, (point, grip, max_steps, tolerance) in enumerate(waypoints, start=1):
            for _ in range(max_steps):
                action = np.empty(env.action_dim, dtype=np.float32)
                action[:-1] = ik._ik_delta(point)
                action[-1] = grip
                observations.append(image)
                actions.append(action)
                image, success, done = env.step(action)
                if success:
                    error = np.linalg.norm(env.data.xpos[env._cube_body_id] - target)
                    print(f"Успех на шаге {len(actions)}, расстояние до цели {error:.4f} м")
                    save_npz_episode("dataset/waypoint_demo", observations, actions, success)
                    return
                if done:
                    raise RuntimeError(f"Эпизод завершился без успеха: {env.get_rollout_diagnostic()}")
                if tolerance is not None and np.linalg.norm(ik._grasp_point() - point) < tolerance:
                    break
            print(f"Точка {index}/{len(waypoints)}, шагов с начала эпизода: {len(actions)}")

        raise RuntimeError(f"Куб не достиг цели: {env.get_rollout_diagnostic()}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
