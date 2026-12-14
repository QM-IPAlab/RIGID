"""Evaluate a RIGID checkpoint on one LIBERO or LIBERO-Plus suite."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

from . import SUITES
from .paths import use_benchmark, use_spatial_forcing


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default=SUITES[0])
    parser.add_argument("--plus", action="store_true", help="Use LIBERO-Plus")
    parser.add_argument(
        "--benchmark-root", type=Path, help="Override the benchmark checkout directory"
    )
    parser.add_argument("--base", type=Path, default=Path("ckpts/openvla-7b"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--trials", type=int, help="Episodes per task (50 on LIBERO, 1 on Plus)"
    )
    parser.add_argument("--limit", type=int, help="Only run the first N tasks")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check task definitions without a GPU or policy",
    )
    args = parser.parse_args()
    if args.trials is None:
        args.trials = 1 if args.plus else 50
    if args.trials < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--trials and --limit must be positive")
    if not args.check and not args.checkpoint:
        parser.error("Evaluation requires --checkpoint")
    return args


def initial_states(suite, index):
    # The pinned benchmarks store NumPy arrays in their PyTorch init files.
    allowed = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
    ]
    with torch.serialization.safe_globals(allowed):
        return suite.get_task_init_states(index)


def episode(cfg, env, state, instruction, policy):
    from experiments.robot.libero.libero_utils import get_libero_dummy_action
    from experiments.robot.libero.run_libero_eval import (
        TASK_MAX_STEPS,
        prepare_observation,
        process_action,
    )
    from experiments.robot.robot_utils import get_action, get_image_resize_size

    model, processor, proprio, action_head = policy
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(cfg.num_steps_wait):
        obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
    queue = deque()
    for _ in range(TASK_MAX_STEPS[cfg.task_suite_name]):
        if not queue:
            observation, _ = prepare_observation(obs, get_image_resize_size(cfg))
            queue.extend(
                get_action(
                    cfg,
                    model,
                    observation,
                    instruction,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio,
                )
            )
        action = process_action(queue.popleft(), cfg.model_family)
        obs, _, done, _ = env.step(action.tolist())
        if done:
            return True
    return False


def main():
    args = arguments()
    use_spatial_forcing()
    categories = use_benchmark(args.plus, args.benchmark_root)
    from experiments.robot.libero.libero_utils import get_libero_env
    from experiments.robot.libero.run_libero_eval import (
        GenerateConfig,
        check_unnorm_key,
    )
    from experiments.robot.robot_utils import set_seed_everywhere
    from libero.libero import benchmark

    from .policy import load_policy

    set_seed_everywhere(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    entries = json.loads(categories.read_text())[args.suite] if args.plus else []
    if args.plus and [e["name"] for e in entries] != [
        suite.get_task(i).name for i in range(suite.n_tasks)
    ]:
        raise ValueError("LIBERO-Plus task order differs from classification file")
    if args.check:
        print(
            f"{args.suite}: {suite.n_tasks} tasks, first initial states {initial_states(suite, 0).shape}"
        )
        return

    cfg = GenerateConfig(task_suite_name=args.suite, seed=args.seed)
    policy = load_policy(args.base, args.checkpoint, "cuda")
    check_unnorm_key(cfg, policy[0])
    counts, successes = Counter(), Counter()
    tasks = min(args.limit or suite.n_tasks, suite.n_tasks)
    for index in range(tasks):
        task = suite.get_task(index)
        category = entries[index]["category"] if args.plus else args.suite
        states = initial_states(suite, index)
        env, instruction = get_libero_env(
            task, cfg.model_family, resolution=cfg.env_img_res
        )
        try:
            for trial in range(args.trials):
                success = episode(
                    cfg, env, states[trial % len(states)], instruction, policy
                )
                counts[category] += 1
                successes[category] += int(success)
                print(f"task={index} trial={trial} success={success}", flush=True)
        finally:
            env.close()
    for category in sorted(counts):
        print(
            f"{category}: {successes[category]}/{counts[category]} ({successes[category] / counts[category]:.2%})"
        )
    print(f"Overall: {sum(successes.values()) / sum(counts.values()):.2%}")


if __name__ == "__main__":
    main()
