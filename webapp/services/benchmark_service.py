"""Read the portable offline benchmark snapshot; no inference or GPU needed."""
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def get_benchmark():
    return json.loads((Path(__file__).resolve().parents[1] / 'data' / 'benchmark.json').read_text(encoding='utf-8'))
