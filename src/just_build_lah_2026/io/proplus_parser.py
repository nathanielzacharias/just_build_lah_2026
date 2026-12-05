"""Parser for ProPlus semiconductor parameter analyzer ``.dat`` files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DeviceSweep:
    """Single bias sweep extracted from a ProPlus ``.dat`` measurement file.

    Attributes:
        sweep_name: Identifier for the sweep (e.g., ``"IdVg_lin"`` or ``"IdVd"``).
        vgs: Gate-to-source voltage array in volts.
        vds: Drain-to-source voltage array in volts.
        vbs: Bulk-to-source voltage array in volts.
        ids: Drain current array in amperes.
        width_m: Drawn channel width in meters.
        length_m: Drawn channel length in meters.
        temp_c: Measurement temperature in degrees Celsius.
        metadata: Optional key-value header metadata parsed from the file.
    """

    sweep_name: str
    vgs: FloatArray
    vds: FloatArray
    vbs: FloatArray
    ids: FloatArray
    width_m: float
    length_m: float
    temp_c: float = 25.0
    metadata: dict[str, str] = field(default_factory=dict)


def parse_proplus_dat(content: str, *, source_name: str = "upload.dat") -> list[DeviceSweep]:
    """Parse ProPlus ``.dat`` text content into structured ``DeviceSweep`` records.

    This is a preparation stub supporting whitespace/comma-delimited numeric tables
    with optional ``#``/``!`` header comments. Extend header/block parsing once a
    representative ProPlus ``.dat`` fixture is supplied.

    Args:
        content: Raw UTF-8 text of the ``.dat`` file.
        source_name: Filename label attached to the parsed sweep.

    Returns:
        List of parsed ``DeviceSweep`` instances.

    Raises:
        ValueError: If no valid 4-column ``(Vgs, Vds, Vbs, Ids)`` numeric rows exist.
    """
    metadata: dict[str, str] = {}
    rows: list[tuple[float, float, float, float]] = []

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("#", "!", "*")):
            # Capture key=value or key:value header metadata when present.
            cleaned = line.lstrip("#!* ").strip()
            for sep in ("=", ":"):
                if sep in cleaned:
                    key, val = cleaned.split(sep, 1)
                    metadata[key.strip().lower()] = val.strip()
                    break
            continue

        tokens = line.replace(",", " ").split()
        if len(tokens) < 4:
            continue
        try:
            vgs, vds, vbs, ids = (float(tokens[i]) for i in range(4))
        except ValueError:
            # Skip column header rows (e.g., "Vgs Vds Vbs Ids").
            continue
        rows.append((vgs, vds, vbs, ids))

    if not rows:
        raise ValueError(f"No valid numeric IV rows found in '{source_name}'.")

    data = np.asarray(rows, dtype=np.float64)
    width_m = float(metadata.get("w", "1e-6"))
    length_m = float(metadata.get("l", "1e-6"))
    temp_c = float(metadata.get("temp", "25.0"))

    return [
        DeviceSweep(
            sweep_name=Path(source_name).stem,
            vgs=data[:, 0],
            vds=data[:, 1],
            vbs=data[:, 2],
            ids=data[:, 3],
            width_m=width_m,
            length_m=length_m,
            temp_c=temp_c,
            metadata=metadata,
        )
    ]
