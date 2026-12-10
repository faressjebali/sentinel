"""Command-line entry point: `sentinel run` and `sentinel evaluate`."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='sentinel', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run', help='simulate logs, train models, write risk scores')
    p_run.add_argument('--data-dir', type=Path, default=Path('data'))
    p_run.add_argument('--model-dir', type=Path, default=Path('models'))
    p_run.add_argument('--force', action='store_true', help='regenerate the simulated logs')
    p_run.add_argument('--seed', type=int, default=42)
    p_run.add_argument('--users', type=int, default=60)
    p_run.add_argument('--days', type=int, default=90)
    p_run.add_argument('--epochs', type=int, default=40)

    p_eval = sub.add_parser('evaluate', help='print metrics against simulated ground truth')
    p_eval.add_argument('--data-dir', type=Path, default=Path('data'))

    args = parser.parse_args(argv)

    if args.command == 'run':
        from sentinel.pipeline import run

        run(data_dir=args.data_dir, model_dir=args.model_dir, force=args.force,
            seed=args.seed, n_users=args.users, n_days=args.days, epochs=args.epochs)
    elif args.command == 'evaluate':
        from sentinel.evaluate import main as evaluate

        evaluate(args.data_dir)


if __name__ == '__main__':
    main()
