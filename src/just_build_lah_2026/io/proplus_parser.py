"""Parser for single-die, multi-die, and multi-file ProPlus ``.dat`` files."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from just_build_lah_2026.contracts import DeviceSweep, FloatArray, SweepType, WaferDataset

__all__ = [
    "DeviceSweep",
    "FloatArray",
    "WaferDataset",
    "classify_sweep",
    "compute_wafer_median",
    "load_wafer_dataset",
    "parse_proplus_dat",
    "parse_proplus_files",
]


def classify_sweep(vgs: FloatArray, vds: FloatArray) -> SweepType:
    """Classify a DC IV sweep into ``idvg_lin``, ``idvg_sat``, ``idvd``, or ``unknown``."""
    if vgs.size == 0 or vds.size == 0:
        return "unknown"

    vgs_span = float(np.ptp(vgs))
    vds_span = float(np.ptp(vds))

    if vgs_span > 1.0e-6 and vds_span <= 1.0e-3:
        return "idvg_lin" if float(np.median(np.abs(vds))) <= 0.5 else "idvg_sat"
    if vds_span > 1.0e-6:
        n_unique_vgs = int(np.unique(np.round(vgs, 6)).size)
        if n_unique_vgs <= 10 or vds_span >= vgs_span:
            return "idvd"
    if vgs_span > 1.0e-6:
        return "idvg_lin" if float(np.median(np.abs(vds))) <= 0.5 else "idvg_sat"
    return "unknown"


def _build_sweep(
    rows: list[tuple[float, float, float, float]],
    metadata: dict[str, str],
    *,
    source_stem: str,
    block_idx: int,
) -> DeviceSweep:
    data = np.asarray(rows, dtype=np.float64)
    width_m = float(metadata.get("w", metadata.get("width", "10e-6")))
    length_m = float(metadata.get("l", metadata.get("length", "0.6e-6")))
    temp_c = float(metadata.get("temp", metadata.get("temperature", "25.0")))
    die_id = metadata.get(
        "die",
        metadata.get("die_id", metadata.get("site", f"die_{block_idx:02d}")),
    )
    sweep_type = classify_sweep(data[:, 0], data[:, 1])
    has_die_meta = any(k in metadata for k in ("die", "die_id", "site"))
    sweep_name = f"{source_stem}_{die_id}" if (block_idx > 1 or has_die_meta) else source_stem

    return DeviceSweep(
        sweep_name=sweep_name,
        vgs=data[:, 0],
        vds=data[:, 1],
        vbs=data[:, 2],
        ids=data[:, 3],
        width_m=width_m,
        length_m=length_m,
        temp_c=temp_c,
        die_id=die_id,
        sweep_type=sweep_type,
        metadata=dict(metadata),
    )


def _parse_kv(cleaned: str) -> tuple[str, str] | None:
    """Extract a normalized ``(key, value)`` pair from a comment line."""
    for sep in ("=", ":"):
        if sep in cleaned:
            key, val = cleaned.split(sep, 1)
            return key.strip().lower(), val.strip()
    return None


def _parse_numeric_row(line: str) -> tuple[float, float, float, float] | None:
    """Parse a 4-column ``(Vgs, Vds, Vbs, Ids)`` numeric row, or return ``None``."""
    tokens = line.replace(",", " ").split()
    if len(tokens) < 4:
        return None
    try:
        return (
            float(tokens[0]),
            float(tokens[1]),
            float(tokens[2]),
            float(tokens[3]),
        )
    except ValueError:
        return None


def _apply_comment_line(
    line: str,
    *,
    has_sweeps: bool,
    has_rows: bool,
    global_meta: dict[str, str],
    block_meta: dict[str, str],
) -> tuple[bool, dict[str, str]]:
    """Process a comment/metadata line; return ``(should_flush, updated_block_meta)``."""
    cleaned = line.lstrip("#!* ").strip()
    if cleaned.upper().startswith(("BEGIN_DIE", "END_DIE", "---")):
        kv = _parse_kv(cleaned)
        return True, ({"die": kv[1]} if kv else {})

    kv = _parse_kv(cleaned)
    if kv is None:
        return False, block_meta

    k_norm, v_norm = kv
    if k_norm in ("die", "die_id", "site"):
        if has_rows:
            return True, {k_norm: v_norm}
        block_meta[k_norm] = v_norm
    elif not has_sweeps and not has_rows:
        global_meta[k_norm] = v_norm
    else:
        block_meta[k_norm] = v_norm
    return False, block_meta


def parse_proplus_dat(content: str, *, source_name: str = "upload.dat") -> list[DeviceSweep]:
    """Parse single-die or multi-die ProPlus ``.dat`` text into ``DeviceSweep`` records.

    Supports whitespace- or comma-delimited 4-column ``(Vgs, Vds, Vbs, Ids)`` tables
    with ``#``/``!``/``*`` header metadata (e.g. ``# W=10e-6``, ``# die=die_01``).
    Multi-die files may separate dies with repeated ``# die=...`` / ``# site=...``
    headers, ``[die_id]`` section markers, or ``BEGIN_DIE`` delimiters.

    Args:
        content: Raw UTF-8 text of the ``.dat`` file.
        source_name: Filename label attached to parsed sweeps.

    Returns:
        List of parsed ``DeviceSweep`` instances (one per die/block).

    Raises:
        ValueError: If no valid 4-column numeric IV rows exist.
    """
    source_stem = Path(source_name).stem
    sweeps: list[DeviceSweep] = []
    global_meta: dict[str, str] = {}
    block_meta: dict[str, str] = {}
    rows: list[tuple[float, float, float, float]] = []

    def _flush() -> None:
        if rows:
            merged = {**global_meta, **block_meta}
            sweep = _build_sweep(
                rows,
                merged,
                source_stem=source_stem,
                block_idx=len(sweeps) + 1,
            )
            sweeps.append(sweep)
            rows.clear()

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("[") and line.endswith("]") and len(line) > 2:
            _flush()
            block_meta = {"die": line[1:-1].strip()}
            continue

        if line.startswith(("#", "!", "*")):
            should_flush, new_block_meta = _apply_comment_line(
                line,
                has_sweeps=bool(sweeps),
                has_rows=bool(rows),
                global_meta=global_meta,
                block_meta=block_meta,
            )
            if should_flush:
                _flush()
            block_meta = new_block_meta
            continue

        parsed_row = _parse_numeric_row(line)
        if parsed_row is not None:
            rows.append(parsed_row)

    _flush()

    if not sweeps:
        raise ValueError(f"No valid numeric IV rows found in '{source_name}'.")
    return sweeps


def parse_proplus_files(files: Mapping[str, str] | Sequence[tuple[str, str]]) -> list[DeviceSweep]:
    """Parse multiple ProPlus ``.dat`` files into a flat list of ``DeviceSweep`` records.

    Args:
        files: Mapping of ``{filename: text_content}`` or sequence of ``(filename, text_content)``.

    Returns:
        Combined list of ``DeviceSweep`` instances across all files.

    Raises:
        ValueError: If ``files`` is empty or any file contains no valid IV rows.
    """
    items = list(files.items()) if isinstance(files, Mapping) else list(files)
    if not items:
        raise ValueError("No ProPlus .dat files provided.")

    all_sweeps: list[DeviceSweep] = []
    for filename, content in items:
        parsed = parse_proplus_dat(content, source_name=filename)
        for sweep in parsed:
            # Ensure unique die_id when single-die files omit explicit die metadata.
            if sweep.die_id == "die_01" and len(parsed) == 1 and len(items) > 1:
                die_label = Path(filename).stem
                sweep = DeviceSweep(
                    sweep_name=sweep.sweep_name,
                    vgs=sweep.vgs,
                    vds=sweep.vds,
                    vbs=sweep.vbs,
                    ids=sweep.ids,
                    width_m=sweep.width_m,
                    length_m=sweep.length_m,
                    temp_c=sweep.temp_c,
                    die_id=die_label,
                    sweep_type=sweep.sweep_type,
                    metadata=sweep.metadata,
                )
            all_sweeps.append(sweep)
    return all_sweeps


def compute_wafer_median(
    die_sweeps: Sequence[DeviceSweep],
    *,
    source_description: str = "",
) -> WaferDataset:
    """Compute per-bias median ``Ids`` across dies while retaining all die sweeps.

    Args:
        die_sweeps: Non-empty sequence of ``DeviceSweep`` records sharing a common bias grid.
        source_description: Provenance label stored on the returned ``WaferDataset``.

    Returns:
        ``WaferDataset`` with ``die_sweeps`` preserved and ``median_sweep`` computed.

    Raises:
        ValueError: If ``die_sweeps`` is empty or sweeps have mismatched point counts.
    """
    sweeps = list(die_sweeps)
    if not sweeps:
        raise ValueError("Cannot compute wafer median from an empty sweep list.")

    ref = sweeps[0]
    expected_len = ref.ids.size
    for sweep in sweeps[1:]:
        if sweep.ids.size != expected_len:
            msg = (
                f"Bias grid length mismatch: '{sweep.sweep_name}' has "
                f"{sweep.ids.size} points, expected {expected_len}."
            )
            raise ValueError(msg)

    median_ids = np.median(np.vstack([s.ids for s in sweeps]), axis=0).astype(np.float64)
    median_sweep = DeviceSweep(
        sweep_name=f"{ref.sweep_type}_median",
        vgs=ref.vgs.copy(),
        vds=ref.vds.copy(),
        vbs=ref.vbs.copy(),
        ids=median_ids,
        width_m=ref.width_m,
        length_m=ref.length_m,
        temp_c=ref.temp_c,
        die_id="median",
        sweep_type=ref.sweep_type,
        metadata={"n_dies": str(len(sweeps))},
    )

    return WaferDataset(
        die_sweeps=sweeps,
        median_sweep=median_sweep,
        source_description=source_description or f"Wafer median ({len(sweeps)} dies)",
    )


def load_wafer_dataset(
    files: Mapping[str, str] | Sequence[tuple[str, str]],
    *,
    source_description: str = "Uploaded ProPlus .dat",
) -> WaferDataset:
    """Parse one or more ProPlus ``.dat`` files and aggregate into a ``WaferDataset``."""
    sweeps = parse_proplus_files(files)
    return compute_wafer_median(sweeps, source_description=source_description)
