"""Select the local OpenVLA implementation and one benchmark per process."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def use_spatial_forcing():
    path = Path(
        os.environ.get("SF_ROOT", ROOT / "third_party/Spatial-Forcing/openvla-SF")
    ).resolve()
    for name in ("prismatic", "vggt", "experiments/robot"):
        if not (path / name).is_dir():
            raise FileNotFoundError(
                f"Missing {path / name}. Follow the dependency setup in README.md."
            )
    sys.path.insert(0, str(path))


def use_benchmark(plus, checkout=None):
    name = "LIBERO-plus" if plus else "LIBERO"
    checkout = Path(checkout or ROOT / "third_party" / name).resolve()
    package = checkout / "libero/libero"
    categories = package / "benchmark/task_classification.json"
    if categories.is_file() != plus:
        raise ValueError(f"Expected a {name} checkout at {checkout}")
    paths = {
        "benchmark_root": package,
        "bddl_files": package / "bddl_files",
        "init_states": package / "init_files",
        "assets": package / "assets",
        "datasets": ROOT / "data/libero",
    }
    for key in ("bddl_files", "init_states", "assets"):
        if not paths[key].is_dir():
            raise FileNotFoundError(
                f"Missing {paths[key]}. See the {name} setup in README.md."
            )
    paths["datasets"].mkdir(exist_ok=True, parents=True)
    config = ROOT / "outputs/config" / name
    config.mkdir(exist_ok=True, parents=True)
    # JSON is a YAML subset, including paths containing spaces or colons.
    temp = config / f".config-{os.getpid()}"
    temp.write_text(json.dumps(paths, default=str, indent=2))
    temp.replace(config / "config.yaml")
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    sys.path.insert(0, str(checkout))
    return categories
