"""Tables that need not fit in memory: random rows of a CSV file, read in one pass."""

import io
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

UNKNOWN = ["?", " ?"]  # what many published files write, besides what pandas recognizes
SOURCE_ROWS = "ageml_source_rows"  # an attribute of a table that was sampled
CHUNK_BYTES = 16 << 20
EXPANSION = 5  # how much larger than its file a table gets, measured on numbers
FEW_CLASSES = 30


@dataclass(frozen=True)
class Sample:
    """Rows of a file, as the text they are, and how many it has."""

    text: str
    rows: int


def sample_csv(path: Path, rows: int, *, seed: int = 0, target: str | None = None) -> Sample:
    """Draw rows with equal chances and keep their order; `target` guards its rarest classes."""
    if rows < 1:
        raise ValueError("a sample needs at least one row")
    rng = np.random.default_rng(seed)
    kept, keys, total = pd.DataFrame(), np.empty(0), 0
    seen: set[str] | None = set()
    with pd.read_csv(path, dtype="str", na_values=UNKNOWN, chunksize=_chunk_rows(path)) as chunks:
        for chunk in chunks:
            total += len(chunk)
            # The rows with the smallest random keys are a uniform sample, however they arrive.
            keys = np.concatenate([keys, rng.random(len(chunk))])
            kept = pd.concat([kept, chunk]) if len(kept) else chunk
            if len(keys) > rows:
                chosen = np.sort(np.argpartition(keys, rows)[:rows])
                keys, kept = keys[chosen], kept.iloc[chosen]
            if target in chunk and seen is not None:
                seen.update(chunk[target].dropna().unique())
                seen = seen if len(seen) <= FEW_CLASSES else None
    if seen and (lost := sorted(seen - set(kept[target].dropna()))):
        raise ValueError(
            f"{rows} random rows have none with {target} = {', '.join(lost[:5])}; ask for more rows"
        )
    return Sample(kept.to_csv(index=False), total)


def require_memory(path: Path) -> None:
    """Refuse a file that would exhaust the memory, where the system tells how much there is."""
    needed, free = path.stat().st_size * EXPANSION, _available()
    if free is not None and needed > free:
        raise ValueError(
            f"{path} would take about {needed / 1e9:.1f} GB of memory, and {free / 1e9:.1f} are "
            "available; work on random rows of it, such as `--rows 100000`"
        )


def _available() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
        return None
    except OSError:
        pass
    try:  # macOS tells only the whole memory
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def _chunk_rows(path: Path) -> int:
    with path.open("rb") as stream:
        head = stream.read(1 << 20)
    return max(100, CHUNK_BYTES * max(head.count(b"\n"), 1) // max(len(head), 1))


def read(source: Path | Sample, **options: object) -> pd.DataFrame:
    file = io.StringIO(source.text) if isinstance(source, Sample) else source
    table: pd.DataFrame = pd.read_csv(file, na_values=UNKNOWN, **options)  # type: ignore[call-overload]
    if isinstance(source, Sample):
        table.attrs[SOURCE_ROWS] = source.rows
    return table
