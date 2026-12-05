"""OpenVAF + ngspice (>=40) OSDI simulation backend for BSIM-BULK 107.2+."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from just_build_lah_2026.backends.surrogate import SurrogateEvaluator
from just_build_lah_2026.contracts import (
    BsimBulkModelCard,
    DeviceSweep,
    FloatArray,
    ModelEvaluator,
)

DEFAULT_OSDI_PATH = Path(os.environ.get("BSIMBULK_OSDI_PATH", "/opt/bsimbulk/bsimbulk.osdi"))
MIN_NGSPICE_MAJOR = 40
_VERSION_RE = re.compile(r"ngspice[- ]+(\d+)", re.IGNORECASE)


def _parse_ngspice_major(version_output: str) -> int | None:
    """Extract the major version integer from ``ngspice --version`` output."""
    match = _VERSION_RE.search(version_output)
    return int(match.group(1)) if match else None


def is_ngspice_osdi_available(
    osdi_path: Path | str | None = None,
    ngspice_bin: str = "ngspice",
) -> bool:
    """Check whether ngspice (>=40) and a compiled BSIM-BULK ``.osdi`` exist.

    Args:
        osdi_path: Path to the compiled ``bsimbulk.osdi`` library. Defaults to
            ``BSIMBULK_OSDI_PATH`` or ``/opt/bsimbulk/bsimbulk.osdi``.
        ngspice_bin: Executable name or path for ``ngspice``.

    Returns:
        ``True`` if ngspice >= 40 is on PATH and the ``.osdi`` file exists.
    """
    target_osdi = Path(osdi_path) if osdi_path is not None else DEFAULT_OSDI_PATH
    if not target_osdi.is_file():
        return False
    if shutil.which(ngspice_bin) is None:
        return False
    try:
        proc = subprocess.run(
            [ngspice_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:
        return False
    major = _parse_ngspice_major(proc.stdout + "\n" + proc.stderr)
    return major is not None and major >= MIN_NGSPICE_MAJOR


def build_ngspice_deck(
    card: BsimBulkModelCard,
    sweep: DeviceSweep,
    osdi_path: Path,
    output_path: Path,
) -> str:
    """Build a batch-mode ngspice deck evaluating each bias point in ``sweep``.

    Args:
        card: BSIM-BULK modelcard to instantiate.
        sweep: Bias sweep and geometry specification.
        osdi_path: Path to the compiled ``bsimbulk.osdi`` shared library.
        output_path: Path where ngspice writes drain currents (one value per line).

    Returns:
        Complete SPICE netlist text.
    """
    lines = [
        "* Auto-generated BSIM-BULK 107.2+ OSDI evaluation deck",
        f".temp {sweep.temp_c:.4g}",
        card.to_spice_modelcard().strip(),
        "Vd d 0 0",
        "Vg g 0 0",
        "Vs s 0 0",
        "Vb b 0 0",
        f"M1 d g s b {card.model_name} W={sweep.width_m:.6e} L={sweep.length_m:.6e}",
        ".control",
        "set noaskquit",
        f"pre_osdi {osdi_path.as_posix()}",
        f"echo -n > {output_path.as_posix()}",
    ]
    for vgs_i, vds_i, vbs_i in zip(sweep.vgs, sweep.vds, sweep.vbs, strict=True):
        lines.extend(
            [
                f"alter Vg = {float(vgs_i):.8g}",
                f"alter Vd = {float(vds_i):.8g}",
                f"alter Vb = {float(vbs_i):.8g}",
                "op",
                f"echo $&@vd[i] >> {output_path.as_posix()}",
            ]
        )
    lines.extend(["quit", ".endc", ".end"])
    return "\n".join(lines) + "\n"


def parse_ngspice_currents(raw_text: str, expected_len: int) -> FloatArray:
    """Parse drain currents from ngspice ``echo $&@vd[i]`` output.

    ngspice reports current entering the positive terminal of ``Vd`` as negative
    for NMOS drain current, so the sign is inverted to match ``Ids = -I(Vd)``.

    Args:
        raw_text: Text content written by ngspice.
        expected_len: Expected number of bias points.

    Returns:
        Drain current array ``Ids`` in amperes.

    Raises:
        RuntimeError: If the parsed point count does not match ``expected_len``.
    """
    values: list[float] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        values.append(-float(stripped.split()[-1]))
    if len(values) != expected_len:
        raise RuntimeError(
            f"ngspice returned {len(values)} current points, expected {expected_len}."
        )
    return np.asarray(values, dtype=np.float64)


class NgspiceOsdiEvaluator:
    """OpenVAF + ngspice (>=40) OSDI backend implementing ``ModelEvaluator``."""

    def __init__(
        self,
        osdi_path: Path | str | None = None,
        ngspice_bin: str = "ngspice",
        fallback: ModelEvaluator | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        """Initialize the ngspice OSDI evaluator.

        Args:
            osdi_path: Path to compiled ``bsimbulk.osdi``.
            ngspice_bin: Executable name or path for ``ngspice``.
            fallback: Optional fallback evaluator used when ngspice/OSDI is unavailable.
                Defaults to ``SurrogateEvaluator()``.
            timeout_s: Subprocess timeout in seconds.
        """
        self.osdi_path = Path(osdi_path) if osdi_path is not None else DEFAULT_OSDI_PATH
        self.ngspice_bin = ngspice_bin
        self.fallback: ModelEvaluator | None = (
            fallback if fallback is not None else SurrogateEvaluator()
        )
        self.timeout_s = timeout_s

    def is_available(self) -> bool:
        """Return ``True`` when ngspice >= 40 and the ``.osdi`` library are available."""
        return is_ngspice_osdi_available(self.osdi_path, self.ngspice_bin)

    def __call__(self, card: BsimBulkModelCard, sweep: DeviceSweep) -> FloatArray:
        """Simulate drain current ``Ids`` (A) via ngspice OSDI or graceful fallback."""
        if not self.is_available():
            if self.fallback is not None:
                return self.fallback(card, sweep)
            raise RuntimeError(f"ngspice (>=40) or OSDI library not available at {self.osdi_path}.")

        with tempfile.TemporaryDirectory(prefix="bsimbulk_osdi_") as tmpdir:
            tmp = Path(tmpdir)
            deck_path = tmp / "eval.cir"
            out_path = tmp / "ids.txt"
            deck_path.write_text(
                build_ngspice_deck(card, sweep, self.osdi_path, out_path),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [self.ngspice_bin, "-b", str(deck_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ngspice exited with code {proc.returncode}: {proc.stderr.strip()}"
                )
            if not out_path.is_file():
                raise RuntimeError("ngspice completed without producing current output file.")
            return parse_ngspice_currents(
                out_path.read_text(encoding="utf-8"),
                expected_len=len(sweep.vgs),
            )
