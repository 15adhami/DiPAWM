from __future__ import annotations

import argparse
from pathlib import Path

from dipawm.config import EvalConfig
from dipawm.eval import EVAL_CHECKPOINT_TYPES, run_policy_eval


def main(argv: list[str] | None = None) -> None:
    """Evaluate a checkpoint. `argv` defaults to the command line."""
    run_policy_eval(EvalConfig(**vars(parse_args(argv))))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Flags that are not given are left out, so their defaults come from EvalConfig alone.
    parser = argparse.ArgumentParser(
        description="Evaluate a saved DiPA-WM policy checkpoint.", argument_default=argparse.SUPPRESS
    )
    parser.add_argument("checkpoint", type=Path, help="Path to the checkpoint file (.pt).")
    parser.add_argument(
        "--checkpoint_type",
        choices=EVAL_CHECKPOINT_TYPES,
        required=True,
        help="Type of checkpoint to evaluate.",
    )
    parser.add_argument("--env_id", required=True, help="Gymnasium environment ID.")
    parser.add_argument("--num_episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use deterministic actor (tanh(mean) noise, no sampling).")
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--num_policy_flow_steps", type=int)
    parser.add_argument(
        "--stage1_checkpoint", type=Path,
        help="Path to the Stage 1 world-model checkpoint (required for diffusion_pretrain "
             "when the path in the config is no longer valid).",
    )
    parser.add_argument("--output", type=Path, help="Optional path to save eval results as JSON.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
