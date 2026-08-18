"""Small helpers for JSONL experiment artifacts."""

import json
from pathlib import Path


def prepare_output_path(output_path: Path) -> None:
    """Create an output parent directory and refuse to overwrite a result."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing result file: {output_path}"
        )


def write_jsonl_line(file, record) -> None:
    """Write and flush one JSON-serializable experiment record."""
    json.dump(record, file)
    file.write("\n")
    file.flush()
