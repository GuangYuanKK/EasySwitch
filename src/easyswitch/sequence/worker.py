"""Process entry point for the single-GPU sequence stages."""
import json
from pathlib import Path
import sys


def main(stage, work):
    spec = json.loads((work / "inputs.json").read_text())
    paths = {k: Path(v) for k, v in spec["paths"].items()}
    if stage == "conditions":
        from .conditions import encode_inputs
        from .solver import single_gpu
        with single_gpu() as (device, context):
            encode_inputs(spec["windows"], spec["assets"], spec["first"], paths["model_root"], work, device, context)
    elif stage == "sample":
        from .pipeline import _generate
        parts = _generate(spec["windows"], paths, work)
        (work / "media.json").write_text(json.dumps(parts))
    else:
        raise ValueError(f"Unknown sequence stage: {stage}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
