from __future__ import annotations

from .train_ensemble_expert_trajectory_vehicle_adapter import build_parser, train


def main() -> None:
    parser = build_parser()
    parser.description = (
        "Train one post-ensemble Vehicle Adapter from conservative "
        "state-and-intent matched Tesla expert trajectories"
    )
    args = parser.parse_args()
    args.teacher_mode = "state_intent_selective"
    train(args)


if __name__ == "__main__":
    main()
