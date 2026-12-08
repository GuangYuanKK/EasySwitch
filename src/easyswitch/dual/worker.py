"""Run one GPU stage in its own process so the next stage can use the whole card."""
import argparse
import json
from pathlib import Path

from .conditioning import joint_condition, vae_inputs
from .media import decode
from .sampling import sample


def main():
    stages = {"vae": vae_inputs, "condition": joint_condition, "sample": sample, "decode": decode}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("settings", type=Path)
    parser.add_argument("index", type=int, choices=(0, 1))
    args = parser.parse_args()
    stages[args.stage](json.loads(args.settings.read_bytes()), args.settings.resolve().parent, args.index)


if __name__ == "__main__":
    main()
