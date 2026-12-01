from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@cache
def cfg() -> dict:
    return yaml.safe_load(open(ROOT / "config.yaml"))


def path(key: str) -> Path:
    p = Path(cfg()["paths"][key])
    return p if p.is_absolute() else (ROOT / p).resolve()


def out(*parts: str) -> Path:
    p = ROOT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
