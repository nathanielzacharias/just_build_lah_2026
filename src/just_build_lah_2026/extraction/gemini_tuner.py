"""Out-of-app Gemini API tuner for C1-smooth, kink-free BSIM-BULK residual % error."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from just_build_lah_2026.contracts import (
    DEFAULT_PARAM_BOUNDS,
    BsimBulkModelCard,
    DeviceSweep,
    FloatArray,
    ModelEvaluator,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-neon",
    "gemini-4-hydrogen",
]


def list_available_gemini_models() -> list[str]:
    """Query the Gemini API for models supporting generateContent, with safe fallback."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return list(FALLBACK_GEMINI_MODELS)
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        found: list[str] = []
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            name = str(getattr(m, "name", "") or "").removeprefix("models/")
            if name and "generateContent" in actions and "gemini" in name:
                found.append(name)
        if found:
            # Prefer gemini-3.5-flash-lite first if present.
            if DEFAULT_GEMINI_MODEL in found:
                found.remove(DEFAULT_GEMINI_MODEL)
                found.insert(0, DEFAULT_GEMINI_MODEL)
            return found
    except Exception:  # noqa: BLE001
        pass
    return list(FALLBACK_GEMINI_MODELS)


@dataclass(frozen=True, slots=True)
class GeminiTuneResult:
    """Outcome of a Gemini smooth-residual parameter tuning request.

    Attributes:
        tuned_card: Separate Gemini-tuned modelcard (``None`` on error).
        rationale: Short explanation of smoothness vs. accuracy tradeoffs.
        model_used: Gemini model ID called.
        kink_before: Max second derivative ``|d^2(err%)/dVgs^2|`` before tuning.
        kink_after: Max second derivative ``|d^2(err%)/dVgs^2|`` after tuning.
        error_type: Error category name if the call failed, else ``None``.
        error_message: Human-readable error details if the call failed, else ``None``.
    """

    tuned_card: BsimBulkModelCard | None
    rationale: str
    model_used: str
    kink_before: float
    kink_after: float | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        """Return True when Gemini returned a valid tuned modelcard."""
        return self.tuned_card is not None and self.error_type is None


def compute_residual_kink_score(
    vgs: FloatArray,
    meas_ids: FloatArray,
    sim_ids: FloatArray,
    *,
    current_floor_a: float = 1e-12,
) -> float:
    """Quantify kinks in residual % error via max ``|d^2(err%)/dVgs^2|``."""
    order = np.argsort(vgs)
    v_s = vgs[order]
    if v_s.size < 4:
        return 0.0
    denom = np.maximum(np.abs(meas_ids[order]), current_floor_a)
    err_pct = (sim_ids[order] - meas_ids[order]) / denom * 100.0
    d1 = np.gradient(err_pct, v_s)
    d2 = np.gradient(d1, v_s)
    return float(np.max(np.abs(d2)))


def _classify_api_error(exc: Exception) -> tuple[str, str]:
    """Map an exception from google-genai into a clear error category and message."""
    msg = str(exc)
    low = msg.lower()
    if "401" in low or "403" in low or "permission" in low or "api key" in low:
        return "AuthError", msg
    if "429" in low or "quota" in low or "resource_exhausted" in low:
        return "QuotaError", msg
    if "404" in low or "not found" in low or "not_found" in low:
        return "ModelNotFoundError", msg
    if "timeout" in low or "deadline" in low:
        return "TimeoutError", msg
    return type(exc).__name__, msg


def _build_tuning_prompt(
    card: BsimBulkModelCard,
    sweep: DeviceSweep,
    sim_ids: FloatArray,
    bounds: dict[str, tuple[float, float]],
) -> str:
    """Build a compact prompt asking Gemini to trade off fit error for C1 smoothness."""
    order = np.argsort(sweep.vgs)
    v_s = sweep.vgs[order]
    denom = np.maximum(np.abs(sweep.ids[order]), 1e-12)
    err_pct = (sim_ids[order] - sweep.ids[order]) / denom * 100.0
    d_err = np.gradient(err_pct, v_s) if v_s.size >= 3 else np.zeros_like(err_pct)

    # Downsample to <=15 points to keep prompt concise while exposing kinks.
    idx = np.linspace(0, v_s.size - 1, min(15, v_s.size), dtype=int)
    samples = [
        {
            "vgs": round(float(v_s[i]), 3),
            "err_pct": round(float(err_pct[i]), 3),
            "d_err_dvgs": round(float(d_err[i]), 3),
        }
        for i in idx
    ]
    payload = {
        "model": card.model_name,
        "bsim_bulk_version": card.version,
        "current_params": {k: round(v, 6) for k, v in card.params.items()},
        "param_bounds": {k: list(bounds[k]) for k in card.params if k in bounds},
        "residual_profile": samples,
    }
    return (
        "You are a semiconductor compact-model (BSIM-BULK 107.2+) device engineer. "
        "Given the fitted parameters and residual % error profile below, deliberately make "
        "small, physically valid tradeoffs to the parameters so that the residual % error curve "
        "has NO kinks or C1 discontinuities (its derivative d(err%)/dVgs must be smooth and "
        "differentiable over the entire Vgs domain). Stay strictly within param_bounds. "
        'Return ONLY valid JSON with keys: "params" (dict of float) '
        'and "rationale" (1-2 sentences).\n' + json.dumps(payload)
    )


def tune_smooth_residual_with_gemini(
    fitted_card: BsimBulkModelCard,
    sweep: DeviceSweep,
    evaluator: ModelEvaluator,
    *,
    bounds: dict[str, tuple[float, float]] | None = None,
    model_name: str | None = None,
    client_override: Any | None = None,
) -> GeminiTuneResult:
    """Call Gemini API to produce a separate smooth-residual BSIM-BULK modelcard.

    Never mutates ``fitted_card``. On any API or parsing error, returns a
    ``GeminiTuneResult`` with ``error_type`` and ``error_message`` populated.
    """
    snapshot = fitted_card.clone()
    active_bounds = {**DEFAULT_PARAM_BOUNDS, **(bounds or {})}
    target_model = model_name or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    sim_before = evaluator(snapshot, sweep)
    kink_before = compute_residual_kink_score(sweep.vgs, sweep.ids, sim_before)

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if client_override is None and not api_key:
        return GeminiTuneResult(
            tuned_card=None,
            rationale="",
            model_used=target_model,
            kink_before=kink_before,
            error_type="MissingKeyError",
            error_message="GEMINI_API_KEY environment variable is not set.",
        )

    prompt = _build_tuning_prompt(snapshot, sweep, sim_before, active_bounds)

    try:
        if client_override is not None:
            client = client_override
        else:
            from google import genai

            client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=target_model,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        raw_text = str(getattr(response, "text", "") or "").strip()
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return GeminiTuneResult(
            tuned_card=None,
            rationale="",
            model_used=target_model,
            kink_before=kink_before,
            error_type="ParseError",
            error_message=f"Gemini returned invalid JSON: {exc}",
        )
    except Exception as exc:  # noqa: BLE001
        err_type, err_msg = _classify_api_error(exc)
        return GeminiTuneResult(
            tuned_card=None,
            rationale="",
            model_used=target_model,
            kink_before=kink_before,
            error_type=err_type,
            error_message=err_msg,
        )

    new_params = parsed.get("params") if isinstance(parsed, dict) else None
    if not isinstance(new_params, dict):
        return GeminiTuneResult(
            tuned_card=None,
            rationale="",
            model_used=target_model,
            kink_before=kink_before,
            error_type="ParseError",
            error_message="Gemini JSON response missing 'params' object.",
        )

    tuned = snapshot.clone()
    tuned.model_name = f"{snapshot.model_name}_gemini_smooth"
    for key, val in new_params.items():
        if key not in tuned.params:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if key in active_bounds:
            lo, hi = active_bounds[key]
            fval = float(np.clip(fval, lo, hi))
        tuned.params[key] = fval

    sim_after = evaluator(tuned, sweep)
    kink_after = compute_residual_kink_score(sweep.vgs, sweep.ids, sim_after)
    rationale = str(parsed.get("rationale", "Adjusted parameters for C1-smooth residual profile."))

    return GeminiTuneResult(
        tuned_card=tuned,
        rationale=rationale,
        model_used=target_model,
        kink_before=kink_before,
        kink_after=kink_after,
    )
