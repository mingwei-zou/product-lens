"""Run python -m lens --help."""

import argparse
from pathlib import Path

from .demo import fixtures
from .experiment import run


def main():
    parser = argparse.ArgumentParser(description="Product Lens retrieval experiments")
    commands = parser.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("fixtures", help="Create a local multiview fixture dataset")
    demo.add_argument("destination", type=Path)
    train = commands.add_parser("train", help="Train, select, evaluate and export a gallery")
    train.add_argument("data", type=Path)
    train.add_argument("out", type=Path)
    train.add_argument("--size", type=int, default=128)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--seeds", type=int, nargs="+", default=[37, 71, 101])
    train.add_argument("--tune-layer4", action="store_true")
    train.add_argument("--profile", action="store_true")
    train.add_argument("--mlflow-uri")
    train.add_argument(
        "--offline",
        dest="pretrained",
        action="store_false",
        help="Random frozen features for dependency checks, without downloads",
    )
    args = vars(parser.parse_args())
    if args.pop("action") == "fixtures":
        fixtures(args["destination"])
    else:
        run(**args)


if __name__ == "__main__":
    main()
