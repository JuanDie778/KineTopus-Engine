"""
KineTopus Engine — Comprehensive Audit of Testing, Metrics & Evaluation System
===============================================================================
Permanent, deterministic, local-first diagnostic suite (`float64` contiguous,
16GB RAM compliant, zero network calls, read-only on `src/`, `app.py`, `paper/`).

Audits four foundational pillars:
  1. Testing Infrastructure, CBE Evaluator Contracts & Runtime Bottlenecks
  2. In-Sample Function-to-Price Coupling (`SINDy R2` Pathology & Candidates)
  3. Out-of-Sample Predictive Metrics (`unified_benchmark_db.csv`, MC Cone, Ljung-Box)
  4. Walk-Forward Protocol, Data Leakage, Provenance & `optimization_lab` Audit

Usage:
    python scripts/audit_evaluation_system.py
    python scripts/audit_evaluation_system.py --json-out audit_report.json
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import ctypes.wintypes
import glob
import io
import json
import logging
import os
import subprocess
import sys
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.stats import norm, spearmanr
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Silence verbose engine loggers during structured diagnostic runs
for _lg in [
    "src.quant_engine.sensor",
    "src.quant_engine.blender",
    "src.quant_engine.nervous",
    "src.quant_engine.physics",
    "src.quant_engine.evaluator",
    "src.quant_engine.arima_evaluator",
    "src.quant_engine.lstm_evaluator",
    "src.ui.market_loader",
]:
    logging.getLogger(_lg).setLevel(logging.CRITICAL)

from src.quant_engine.arima_evaluator import AutoARIMAWalkForwardEvaluator
from src.quant_engine.blender import ContinuousBlender
from src.quant_engine.evaluator import WalkForwardEvaluator
from src.quant_engine.lstm_evaluator import LSTMWalkForwardEvaluator
from src.quant_engine.naive_evaluator import NaiveWalkForwardEvaluator
from src.quant_engine.nervous import RegimeShiftDetector
from src.quant_engine.physics import PhysicsDiscoverer
from src.quant_engine.sensor import SpectralAnalyzer
from src.quant_engine.symbolic import SymbolicTranslator
from src.ui.market_loader import MarketLoader

SEED = 42


# =============================================================================
# UTILITIES: RAM TELEMETRY, GIT HEAD FALLBACK & DETERMINISTIC HELPERS
# =============================================================================

def get_process_rss_mb() -> float:
    """Return Peak Working Set Size (RSS) in MiB on 64-bit Windows/POSIX."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
        GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = GetCurrentProcess()
        for fn_Getter in (
            getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None),
            getattr(ctypes.windll.psapi, "GetProcessMemoryInfo", None),
        ):
            if fn_Getter is not None:
                fn_Getter.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
                fn_Getter.restype = ctypes.wintypes.BOOL
                if fn_Getter(handle, ctypes.byref(pmc), pmc.cb):
                    return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0
    try:
        import resource  # type: ignore[attr-defined]
        ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return ru_max / (1024.0 * 1024.0)
        return ru_max / 1024.0
    except Exception:
        return 0.0


def read_repo_bytes(rel_path: str) -> Tuple[Optional[bytes], str]:
    """
    Read a repository file from disk if present; otherwise fall back to `git show HEAD:<rel_path>`.
    Returns `(content_bytes, source_status)` where `source_status` is `'disk'`, `'git_HEAD'`, or `'missing'`.
    """
    disk_path = PROJECT_ROOT / rel_path
    if disk_path.is_file():
        return disk_path.read_bytes(), "disk"
    git_rel = rel_path.replace("\\", "/")
    try:
        raw = subprocess.check_output(
            ["git", "show", f"HEAD:{git_rel}"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return raw, "git_HEAD"
    except Exception:
        return None, "missing"


def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Lin's Concordance Correlation Coefficient (1989) in [-1, 1].
    Penalizes Pearson correlation by location shift and scale distortion—
    measuring true visual 1:1 superposition between curve and price.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) < 2 or not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        return np.nan
    mu_t, mu_p = float(np.mean(yt)), float(np.mean(yp))
    var_t, var_p = float(np.var(yt)), float(np.var(yp))
    cov_tp = float(np.mean((yt - mu_t) * (yp - mu_p)))
    denom = var_t + var_p + (mu_t - mu_p) ** 2
    if denom < 1e-15:
        return 1.0
    return float((2.0 * cov_tp) / denom)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pure NumPy float64 coefficient of determination R^2."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) < 2 or not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        return np.nan
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot < 1e-15:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def newey_west_se_mean(series: np.ndarray, max_lag: int) -> Tuple[float, float, float]:
    """
    Compute Bartlett-kernel Newey-West HAC standard error of the sample mean,
    variance inflation factor (VIF), and effective sample size N_eff.
    """
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan, 1.0, float(n)
    xc = x - np.mean(x)
    gamma_0 = float(np.sum(xc ** 2)) / n
    if gamma_0 < 1e-18:
        return 0.0, 1.0, float(n)
    L = min(max_lag, n - 1)
    hac_var_sum = gamma_0
    for lag in range(1, L + 1):
        weight = 1.0 - lag / (L + 1.0)
        gamma_l = float(np.sum(xc[lag:] * xc[:-lag])) / n
        hac_var_sum += 2.0 * weight * gamma_l
    hac_var_sum = max(hac_var_sum, gamma_0 * 0.05)
    vif = hac_var_sum / gamma_0
    n_eff = n / vif
    se_hac = float(np.sqrt(hac_var_sum / n))
    return se_hac, float(vif), float(n_eff)


# =============================================================================
# PILLAR 0: ENVIRONMENT & GIT WORKING-TREE HYGIENE
# =============================================================================

def audit_environment_and_git() -> Dict[str, Any]:
    import pysindy
    import scipy
    import sklearn
    import statsmodels
    import torch

    git_status_lines: List[str] = []
    deleted_in_wt: List[str] = []
    modified_in_wt: List[str] = []
    untracked_in_wt: List[str] = []
    physics_backup_commits: List[str] = []

    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(PROJECT_ROOT)
        ).decode("utf-8", errors="replace")
        for line in out.splitlines():
            if not line.strip():
                continue
            git_status_lines.append(line)
            code = line[:2]
            path = line[3:].strip()
            if "D" in code:
                deleted_in_wt.append(path)
            elif "M" in code:
                modified_in_wt.append(path)
            elif "?" in code:
                untracked_in_wt.append(path)

        pb_out = subprocess.check_output(
            ["git", "log", "--all", "--full-history", "--oneline", "--", "*physics_backup_v1*"],
            cwd=str(PROJECT_ROOT),
        ).decode("utf-8", errors="replace").strip()
        if pb_out:
            physics_backup_commits = pb_out.splitlines()
    except Exception as exc:
        git_status_lines = [f"git_error: {exc}"]

    return {
        "python_version": sys.version.split()[0],
        "libraries": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "pysindy": pysindy.__version__,
            "torch": torch.__version__,
            "scikit_learn": sklearn.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "git_working_tree": {
            "tracked_dirty_entries": len(deleted_in_wt) + len(modified_in_wt),
            "total_porcelain_entries": len(git_status_lines),
            "unstaged_deleted_count": len(deleted_in_wt),
            "unstaged_modified_count": len(modified_in_wt),
            "untracked_count": len(untracked_in_wt),
            "untracked_files": untracked_in_wt,
            "unstaged_modified_files": modified_in_wt,
            "key_deleted_files_in_HEAD": [
                p for p in [
                    "TEST_INFRA.md",
                    "PROJECT.md",
                    "src/quant_engine/evaluator_original.py",
                    "optimization_lab/parameter_tuner/validation/tuner_utils.py",
                    "optimization_lab/core/quant_engine/meta_optimizer.py",
                ]
                if p in deleted_in_wt
            ],
            "physics_backup_v1_on_disk": (PROJECT_ROOT / "src" / "quant_engine" / "physics_backup_v1.py").exists(),
            "physics_backup_v1_git_commits": len(physics_backup_commits),
        },
    }


# =============================================================================
# PILLAR 1: TESTING INFRASTRUCTURE, EVALUATOR CONTRACTS & BOTTLENECKS
# =============================================================================

def audit_pillar1_testing_and_contracts() -> Dict[str, Any]:
    np.random.seed(SEED)

    # 1.1 Module-to-Test Coverage Map
    src_modules = sorted(
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for p in (PROJECT_ROOT / "src").rglob("*.py")
        if p.name != "__init__.py"
    )
    test_files = sorted(
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for p in (PROJECT_ROOT / "tests").glob("test_*.py")
    )
    test_sources = {tf: (PROJECT_ROOT / tf).read_text(encoding="utf-8", errors="replace") for tf in test_files}

    module_coverage: Dict[str, List[str]] = {}
    for mod in src_modules:
        stem = Path(mod).stem
        importers = [tf for tf, content in test_sources.items() if stem in content]
        module_coverage[mod] = importers

    untested_modules = [m for m, imps in module_coverage.items() if len(imps) == 0]

    # 1.2 Evaluator Contract & Boundary Matrix
    n_synth = 500
    dates = pd.date_range("2024-01-01", periods=n_synth, freq="1D")
    log_ret = np.random.normal(0.0005, 0.015, size=n_synth).astype(np.float64)
    close = 100.0 * np.exp(np.cumsum(log_ret))
    vol = np.random.uniform(1e5, 1e6, size=n_synth).astype(np.float64)
    df_std = pd.DataFrame({"Close": close, "Volume": vol, "Ticker": "AUDIT"}, index=dates)
    df_short = df_std.iloc[:100].copy()
    df_no_close = pd.DataFrame({"Open": close, "Volume": vol}, index=dates)

    evaluators_cls = {
        "Kinetopus": WalkForwardEvaluator,
        "ARIMA": AutoARIMAWalkForwardEvaluator,
        "Naive": NaiveWalkForwardEvaluator,
        "LSTM": LSTMWalkForwardEvaluator,
    }

    import inspect
    contract_matrix: Dict[str, Any] = {}
    expected_meta_7 = [
        "Model", "Ticker", "Iteracion (Velas Vistas)", "Drift (k)", "SINDy R2", "Validez", "Latencia_ms"
    ]

    for name, cls in evaluators_cls.items():
        init_sig = inspect.signature(cls.__init__)
        run_sig = inspect.signature(cls.run)
        has_context_window = "context_window" in init_sig.parameters
        default_horizon = run_sig.parameters["horizon"].default
        default_blocks = run_sig.parameters["blocks"].default

        # Standard 1-step run (initial_window=200, stride=50, horizon=300, blocks=60 on 500-candle df -> 1 row)
        t0 = time.perf_counter()
        ev = cls(df_std.copy(), disable_norm=False, disable_returns=False)
        with contextlib.redirect_stdout(io.StringIO()):
            res_60 = ev.run(initial_window=200, stride=50, horizon=300, blocks=60)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        missing_meta = [c for c in expected_meta_7 if c not in res_60.columns]

        # Short-series check (< initial_window + horizon)
        ev_short = cls(df_short.copy())
        with contextlib.redirect_stdout(io.StringIO()):
            res_short = ev_short.run(initial_window=150, stride=20, horizon=300, blocks=60)

        # Indivisible horizon % blocks check (e.g., horizon=30, blocks=7 -> 1 fast step)
        try:
            if name == "Kinetopus":
                # Use predictive fallback window (30 <= 50) to test WalkForwardEvaluator's exact block loop without a 2nd 50-drift ProcessPool spawn
                ev_indiv = cls(df_std.iloc[:60].copy(), tuner_type="predictive")
                with contextlib.redirect_stdout(io.StringIO()):
                    res_indiv = ev_indiv.run(initial_window=30, stride=50, horizon=30, blocks=7)
            else:
                ev_indiv = cls(df_std.iloc[:180].copy())
                with contextlib.redirect_stdout(io.StringIO()):
                    res_indiv = ev_indiv.run(initial_window=150, stride=50, horizon=30, blocks=7)
            indivisible_behavior = f"SILENT_TRUNCATION (cols={res_indiv.shape[1]}, drops {30 - (30 // 7) * 7}/30 candles)"
        except ValueError:
            indivisible_behavior = "RAISES_ValueError"
        except Exception as exc:
            indivisible_behavior = f"RAISES_{type(exc).__name__}"

        # Missing 'Close' column check
        try:
            ev_nc = cls(df_no_close.copy())
            with contextlib.redirect_stdout(io.StringIO()):
                res_nc = ev_nc.run(initial_window=200, stride=50, horizon=300, blocks=60)
            no_close_behavior = f"NO_ERROR (rows={len(res_nc)})"
        except KeyError:
            no_close_behavior = "RAISES_KeyError"
        except Exception as exc:
            no_close_behavior = f"RAISES_{type(exc).__name__}"

        contract_matrix[name] = {
            "has_context_window_arg": has_context_window,
            "default_horizon": int(default_horizon),
            "default_blocks": int(default_blocks),
            "cols_at_60_blocks": int(res_60.shape[1]),
            "matches_247_col_test_infra": bool(res_60.shape[1] == 247),
            "matches_367_col_db_schema": bool(res_60.shape[1] == 367),
            "missing_metadata_cols": missing_meta,
            "short_series_shape": [int(res_short.shape[0]), int(res_short.shape[1])],
            "indivisible_blocks_behavior": indivisible_behavior,
            "missing_close_behavior": no_close_behavior,
            "measured_1_step_latency_ms": round(float(wall_ms), 2),
        }

    # Check OriginalWalkForwardEvaluator from HEAD if present
    orig_bytes, orig_src = read_repo_bytes("src/quant_engine/evaluator_original.py")
    orig_import_check = "missing"
    if orig_bytes is not None:
        orig_text = orig_bytes.decode("utf-8", errors="replace")
        if "from src.quant_engine.physics_backup_v1 import PhysicsDiscoverer" in orig_text:
            try:
                __import__("src.quant_engine.physics_backup_v1")
                orig_import_check = "import_ok"
            except ModuleNotFoundError as exc:
                orig_import_check = f"ModuleNotFoundError: {exc} (source={orig_src})"

    # 1.3 Direct Defect Reproduction in Untested / Failing Components
    # Bug A: RegimeShiftDetector.detect returns Python `list` for shift_indices, breaking test_nervous.py:59
    t_nerv = np.arange(300, dtype=np.float64)
    model_v = np.sin(0.05 * t_nerv)
    real_v = model_v.copy()
    real_v[150:] += 5.0
    nerv_rep = RegimeShiftDetector(threshold=10.0, drift=1.0).detect(real_v, model_v)
    shift_indices_type = type(nerv_rep["shift_indices"]).__name__

    # Bug B: SymbolicTranslator.get_numerical_fallback checks `pred.get('t_next')` instead of `'t_path'`
    t_osc = np.linspace(0, 10, 200, dtype=np.float64)
    x_osc = np.column_stack([np.cos(t_osc), np.sin(t_osc)]).astype(np.float64)
    xd_osc = np.column_stack([-np.sin(t_osc), np.cos(t_osc)]).astype(np.float64)
    phys_osc = PhysicsDiscoverer(threshold=0.1, poly_degree=1).extract_equations(
        t=t_osc, x=x_osc, x_dot=xd_osc, dt=0.05, horizon_steps=20, sigma_res_r=0.02, sigma_res_v=0.02, last_price=100.0
    )
    sym_fallback_msg = SymbolicTranslator(phys_osc).get_numerical_fallback()
    symbolic_bug_confirmed = "Datos numéricos no disponibles" in sym_fallback_msg

    # Bug C: WalkForwardEvaluator (`src/quant_engine/evaluator.py:108`) raises UnboundLocalError on `best_drift`
    # instead of setting Validez='FALLO MATEMÁTICO' whenever `tuner.run_search()` fails inside `try:` (e.g. initial_window=3 < spline k+1)
    evaluator_unbound_local_bug = False
    try:
        ev_ub = WalkForwardEvaluator(df_std.iloc[:10].copy())
        with contextlib.redirect_stdout(io.StringIO()):
            _ = ev_ub.run(initial_window=3, stride=10, horizon=5, blocks=1)
    except UnboundLocalError:
        evaluator_unbound_local_bug = True

    # Bug D: Untested `src/components/quant_widgets.py` defects (dead `vol_percentiles` branch, post-reset CUSUM marker, missing `disable_norm` guard)
    qw_text = (PROJECT_ROOT / "src" / "components" / "quant_widgets.py").read_text(encoding="utf-8", errors="replace")
    qw_dead_vol_pcts = ("'vol_percentiles' in pred" in qw_text) and ("vol_percentiles" not in phys_osc["prediction"])
    cusum_trigger_after_reset_zero = (
        len(nerv_rep["shift_indices"]) > 0
        and max(
            float(nerv_rep["s_pos"][nerv_rep["shift_indices"][0]]),
            float(nerv_rep["s_neg"][nerv_rep["shift_indices"][0]]),
        )
        < 10.0
    )
    qw_missing_disable_norm_guard = "if disable_returns:" in qw_text and "disable_norm" not in qw_text

    # 1.4 Micro-Benchmarks of Architectural Bottlenecks
    np.random.seed(SEED + 1)
    # Bottleneck 1: SpectralAnalyzer ProcessPoolExecutor spawn vs in-process FFT on (1000, 2)
    arr_fft = np.random.randn(1000, 2).astype(np.float64)
    sa = SpectralAnalyzer(top_k=2)
    t0 = time.perf_counter()
    sa.analyze(arr_fft, dt=1.0)
    fft_multiproc_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    SpectralAnalyzer._compute_fft(arr_fft[:, 0], 1.0, 2)
    SpectralAnalyzer._compute_fft(arr_fft[:, 1], 1.0, 2)
    fft_inproc_ms = (time.perf_counter() - t0) * 1000.0

    # Bottleneck 2: PhysicsDiscoverer 150-step x 1000-path rollout via `self.model.predict()` vs pure NumPy
    disc_bench = PhysicsDiscoverer(threshold=0.1, poly_degree=2)
    t0 = time.perf_counter()
    _ = disc_bench.extract_equations(
        t=t_osc, x=x_osc, x_dot=xd_osc, dt=0.02, horizon_steps=150, sigma_res_r=0.05, sigma_res_v=0.08, last_price=1.0
    )
    mc_pysindy_predict_ms = (time.perf_counter() - t0) * 1000.0

    # Pure NumPy equivalent of 150 steps x 1000 trajectories degree-2 polynomial rollout
    coefs_np = np.ascontiguousarray(disc_bench.model.coefficients(), dtype=np.float64)  # (2, 6)
    x_mc = np.repeat(x_osc[-1:], 1000, axis=0)
    t0 = time.perf_counter()
    for _ in range(150):
        x0 = x_mc[:, 0]
        x1 = x_mc[:, 1]
        theta = np.column_stack([np.ones(1000), x0, x1, x0 * x0, x0 * x1, x1 * x1])
        xdot_np = theta @ coefs_np.T
        noise = np.random.normal(0.0, 0.01, size=(1000, 2))
        x_mc = np.clip(x_mc * 0.99 + xdot_np * 0.02 + noise, -3.0, 3.0)
    mc_numpy_pure_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "module_coverage": module_coverage,
        "untested_src_modules": untested_modules,
        "evaluator_contracts": contract_matrix,
        "evaluator_original_status": orig_import_check,
        "reproduced_bugs": {
            "nervous_shift_indices_return_type": shift_indices_type,
            "symbolic_get_numerical_fallback_broken": symbolic_bug_confirmed,
            "symbolic_prediction_keys_present": sorted(list(phys_osc["prediction"].keys())),
            "evaluator_unbound_best_drift_on_tuner_failure": evaluator_unbound_local_bug,
            "quant_widgets_dead_vol_percentiles_branch": qw_dead_vol_pcts,
            "quant_widgets_cusum_marker_reads_post_reset_zero": cusum_trigger_after_reset_zero,
            "quant_widgets_missing_disable_norm_guard": qw_missing_disable_norm_guard,
        },
        "bottlenecks": {
            "fft_1000x2_processpool_ms": round(float(fft_multiproc_ms), 3),
            "fft_1000x2_inprocess_ms": round(float(fft_inproc_ms), 4),
            "fft_processpool_slowdown_x": round(float(fft_multiproc_ms / max(fft_inproc_ms, 1e-6)), 1),
            "mc_150x1000_extract_equations_ms": round(float(mc_pysindy_predict_ms), 2),
            "mc_150x1000_pure_numpy_rollout_ms": round(float(mc_numpy_pure_ms), 2),
            "mc_rollout_speedup_potential_x": round(float(mc_pysindy_predict_ms / max(mc_numpy_pure_ms, 1e-6)), 1),
        },
    }


# =============================================================================
# PILLAR 2: IN-SAMPLE FUNCTION-TO-PRICE COUPLING AUDIT
# =============================================================================

def _evaluate_coupling_on_slice(
    df_slice: pd.DataFrame,
    smooth_tol: float = 0.005,
    cusum_h: float = 5.0,
    cusum_k: float = 1.0,
    poly_degree: int = 1,
    disable_norm: bool = False,
    disable_returns: bool = False,
    oos_horizon: int = 0,
) -> Dict[str, Any]:
    """
    Run the exact KineTopus Layers 1-5 on `df_slice` and compute both reported `SINDy R2`
    and decomposed diagnostic & candidate coupling metrics on the active regime.
    """
    log_r, vol_z, p_raw, dt_val = MarketLoader.prepare_quant_input(
        df_slice.copy(), disable_norm=disable_norm, disable_returns=disable_returns
    )
    t = np.arange(len(log_r), dtype=np.float64) * dt_val

    sa = SpectralAnalyzer(top_k=2)
    # Call _compute_fft directly to avoid Windows ProcessPool spawn overhead inside 100+ loops (mathematically identical!)
    periods_r = sa._compute_fft(log_r, dt_val, 2)["periods"]
    periods_v = sa._compute_fft(vol_z, dt_val, 2)["periods"]

    blender = ContinuousBlender(tolerance=smooth_tol)
    blender.fit(t, log_r, periods_r, feature_idx=0)
    blender.fit(t, vol_z, periods_v, feature_idx=1)

    r_smooth, r_dot, r_dot2 = blender.compute_continuous(0, t)
    v_smooth, v_dot, _ = blender.compute_continuous(1, t)

    # Inspect spline knot collapse & smoothing factor s vs TSS
    spline_r = blender._models[0]
    n_knots_r = len(spline_r.get_knots())
    interior_knots_r = max(0, n_knots_r - 2)
    s_used_r = (float(np.max(periods_r)) * len(log_r) * smooth_tol * 0.1) if len(periods_r) > 0 else (len(log_r) * smooth_tol)
    tss_r = float(np.sum((log_r - np.mean(log_r)) ** 2))

    detector = RegimeShiftDetector(threshold=cusum_h, drift=cusum_k)
    cusum_rep = detector.detect(log_r, r_smooth)
    shifts = cusum_rep["shift_indices"]
    start_reg = shifts[-1] if len(shifts) > 0 else 0
    if len(t) - start_reg < 15:
        start_reg = shifts[-2] if len(shifts) > 1 else 0

    t_reg = t[start_reg:]
    x_reg = np.column_stack((r_smooth[start_reg:], v_smooth[start_reg:]))
    xd_reg = np.column_stack((r_dot[start_reg:], v_dot[start_reg:]))
    p_reg = p_raw[start_reg:]
    n_reg = len(t_reg)

    disc = PhysicsDiscoverer(poly_degree=poly_degree)
    rep = disc.extract_equations(
        t=t_reg,
        x=x_reg,
        x_dot=xd_reg,
        dt=dt_val,
        horizon_steps=1,
        sigma_res_r=0.0,
        sigma_res_v=0.0,
        last_price=float(p_reg[-1]),
        disable_norm=disable_norm,
        disable_returns=disable_returns,
    )

    # Reconstruct exact scaled inputs used inside PhysicsDiscoverer to decompose R2_dr vs R2_dV
    x_scaled = x_reg.copy()
    xd_scaled = xd_reg.copy()
    if not disable_norm:
        if not disable_returns:
            x_scaled[:, 0] *= 100.0
            xd_scaled[:, 0] *= 100.0
        mu_v = float(np.mean(x_reg[:, 1]))
        sig_v = float(np.std(x_reg[:, 1]))
        if sig_v < 1e-8:
            sig_v = 1.0
        x_scaled[:, 1] = (x_reg[:, 1] - mu_v) / sig_v
        xd_scaled[:, 1] = xd_reg[:, 1] / sig_v

    xd_hat = disc.model.predict(x_scaled)
    r2_dr_only = r2_score_np(xd_scaled[:, 0], xd_hat[:, 0])
    r2_dv_only = r2_score_np(xd_scaled[:, 1], xd_hat[:, 1])

    # Spline-to-price fidelity:
    # 1) Regime-anchored (`p_reg[0] * exp(cumsum(r_smooth[start_reg:]) - r_smooth[start_reg])`)
    # 2) Actual UI QuantDashboard reconstruction (`quant_widgets.py:84`: globally anchored at `p_raw[0]` without regime reset!)
    if disable_returns or disable_norm:
        p_spline_reg = r_smooth[start_reg:]
        p_ui_full = r_smooth
    else:
        p_spline_reg = p_reg[0] * np.exp(np.cumsum(r_smooth[start_reg:]) - r_smooth[start_reg])
        p_ui_full = p_raw[0] * np.exp(np.cumsum(r_smooth))
    p_ui_reg = p_ui_full[start_reg:]
    spline_price_r2 = r2_score_np(p_reg, p_spline_reg)
    ui_global_spline_price_r2 = r2_score_np(p_reg, p_ui_reg)
    ui_cliff_jump_at_t_pct = float(abs(p_ui_full[-1] - p_raw[-1]) / max(abs(p_raw[-1]), 1e-12) * 100.0)
    spline_var_ratio = float(np.var(r_smooth[start_reg:]) / max(np.var(log_r[start_reg:]), 1e-15))

    # In-sample ODE Rollout on Active Regime [start_reg : end] (starting at x_scaled[0], p_reg[0])
    # Uses exact SINDy polynomial library coefficients in pure float64 to avoid sklearn check_array overhead
    coefs_mat = np.ascontiguousarray(disc.model.coefficients(), dtype=np.float64)

    def _sindy_rhs_1d(state_2d: np.ndarray) -> np.ndarray:
        x0, x1 = float(state_2d[0, 0]), float(state_2d[0, 1])
        if poly_degree == 1:
            theta = np.array([[1.0, x0, x1]], dtype=np.float64)
        elif poly_degree == 2:
            theta = np.array([[1.0, x0, x1, x0 * x0, x0 * x1, x1 * x1]], dtype=np.float64)
        else:
            return disc.model.predict(state_2d)
        return theta @ coefs_mat.T

    x_cur_damped = x_scaled[0:1].copy()
    x_cur_undamped = x_scaled[0:1].copy()
    path_damped = [float(x_cur_damped[0, 0])]
    path_undamped = [float(x_cur_undamped[0, 0])]
    damped_alive = True
    undamped_alive = True

    for _ in range(n_reg - 1):
        if damped_alive:
            d_damped = _sindy_rhs_1d(x_cur_damped)
            x_cur_damped = x_cur_damped * 0.99 + d_damped * dt_val
            if not disable_norm:
                x_cur_damped = np.clip(x_cur_damped, -3.0, 3.0)
            if not np.all(np.isfinite(x_cur_damped)) or np.max(np.abs(x_cur_damped)) > 1e8:
                damped_alive = False
        path_damped.append(float(x_cur_damped[0, 0]) if damped_alive else np.nan)

        if undamped_alive:
            d_undamped = _sindy_rhs_1d(x_cur_undamped)
            x_cur_undamped = x_cur_undamped + d_undamped * dt_val
            if not np.all(np.isfinite(x_cur_undamped)) or np.max(np.abs(x_cur_undamped)) > 1e8:
                undamped_alive = False
        path_undamped.append(float(x_cur_undamped[0, 0]) if undamped_alive else np.nan)

    arr_damped = np.array(path_damped, dtype=np.float64)
    arr_undamped = np.array(path_undamped, dtype=np.float64)

    if disable_returns or disable_norm:
        p_hat_damped = arr_damped
        p_hat_undamped = arr_undamped
    else:
        r_d = arr_damped / 100.0
        r_u = arr_undamped / 100.0
        p_hat_damped = p_reg[0] * np.exp(np.cumsum(r_d) - r_d[0])
        p_hat_undamped = p_reg[0] * np.exp(np.cumsum(r_u) - r_u[0])

    # Candidate Coupling Metrics on Production Rollout vs Real Price p_reg
    traj_r2_damped = r2_score_np(p_reg, p_hat_damped)
    traj_r2_undamped = r2_score_np(p_reg, p_hat_undamped)
    ccc_damped = lins_ccc(p_reg, p_hat_damped)
    ccc_undamped = lins_ccc(p_reg, p_hat_undamped)

    if np.all(np.isfinite(p_hat_damped)):
        rmse_p = float(np.sqrt(np.mean((p_reg - p_hat_damped) ** 2)))
        std_p = float(np.std(p_reg))
        nrmse_p = rmse_p / max(std_p, 1e-12)
        coupling_inv_nrmse = 1.0 / (1.0 + nrmse_p)
        mae_p = float(np.mean(np.abs(p_reg - p_hat_damped)))
        rw_mae = float(np.mean(np.abs(np.diff(p_reg)))) if len(p_reg) > 1 else 1.0
        mase_p = mae_p / max(rw_mae, 1e-12)
    else:
        nrmse_p = np.nan
        coupling_inv_nrmse = 0.0
        mase_p = np.nan

    # BIC on return derivative channel
    coefs_r = disc.model.coefficients()[0]
    k_r = int(np.count_nonzero(coefs_r))
    mse_dr = float(np.mean((xd_scaled[:, 0] - xd_hat[:, 0]) ** 2))
    bic_dr = float(n_reg * np.log(max(mse_dr, 1e-15)) + (k_r + 1) * np.log(max(n_reg, 2)))

    # Ljung-Box on both Layer-2 spline return residuals and Layer-4 total SINDy return residuals (LOGICA_DEL_SISTEMA §3)
    res_spline = log_r[start_reg:] - r_smooth[start_reg:]
    lb_pval_lag10 = np.nan
    if len(res_spline) > 15 and np.std(res_spline) > 1e-12:
        lb_df = acorr_ljungbox(res_spline, lags=[10], return_df=True)
        lb_pval_lag10 = float(lb_df["lb_pvalue"].iloc[0])

    lb_sindy_pval_lag10 = np.nan
    if np.all(np.isfinite(arr_damped)):
        r_sindy_in = arr_damped if (disable_returns or disable_norm) else (arr_damped / 100.0)
        res_sindy_tot = log_r[start_reg:] - r_sindy_in
        if len(res_sindy_tot) > 15 and np.std(res_sindy_tot) > 1e-12:
            lb_s_df = acorr_ljungbox(res_sindy_tot, lags=[10], return_df=True)
            lb_sindy_pval_lag10 = float(lb_s_df["lb_pvalue"].iloc[0])

    # Optional bit-exact OOS deterministic rollout from `x_scaled[-1:]` matching `physics.py:181-216`
    oos_det_prices: List[float] = []
    if oos_horizon > 0:
        det_x_cur = x_scaled[-1:].copy()
        det_path_r0: List[float] = []
        for _ in range(oos_horizon):
            d_oos = _sindy_rhs_1d(det_x_cur)
            det_x_cur = det_x_cur * 0.99 + d_oos * dt_val
            if not disable_norm:
                det_x_cur[:, 0] = np.clip(det_x_cur[:, 0], -3.0, 3.0)
                if det_x_cur.shape[1] > 1:
                    det_x_cur[:, 1] = np.clip(det_x_cur[:, 1], -3.0, 3.0)
            if np.any(np.isnan(det_x_cur)) or np.max(np.abs(det_x_cur)) > 1e10:
                break
            det_path_r0.append(float(det_x_cur[0, 0]))
        if len(det_path_r0) > 0:
            arr_oos = np.array(det_path_r0, dtype=np.float64)
            if disable_returns:
                oos_det_prices = arr_oos.tolist()
            else:
                oos_det_prices = (float(p_raw[-1]) * np.exp(np.cumsum(arr_oos / 100.0))).tolist()

    out_dict: Dict[str, Any] = {
        "regime_len": int(n_reg),
        "s_over_tss_ratio": float(s_used_r / max(tss_r, 1e-15)),
        "interior_knots_r": int(interior_knots_r),
        "spline_var_retained_ratio": float(spline_var_ratio),
        "spline_price_r2": float(spline_price_r2),
        "ui_global_spline_price_r2": float(ui_global_spline_price_r2) if np.isfinite(ui_global_spline_price_r2) else -999.0,
        "ui_cliff_jump_at_t_pct": float(ui_cliff_jump_at_t_pct) if np.isfinite(ui_cliff_jump_at_t_pct) else 999.0,
        "sindy_r2_reported": float(rep["score"]),
        "r2_dr_only": float(r2_dr_only),
        "r2_dv_only": float(r2_dv_only),
        "threshold_used": float(rep["threshold_used"]),
        "complexity_total": int(rep["complexity"]),
        "complexity_r": k_r,
        "empty_r_eq": bool(rep["empty_r_eq"]),
        "equations": rep["equations"],
        "traj_r2_damped": float(traj_r2_damped) if np.isfinite(traj_r2_damped) else -999.0,
        "traj_r2_undamped": float(traj_r2_undamped) if np.isfinite(traj_r2_undamped) else -999.0,
        "lins_ccc_damped": float(ccc_damped) if np.isfinite(ccc_damped) else 0.0,
        "lins_ccc_undamped": float(ccc_undamped) if np.isfinite(ccc_undamped) else 0.0,
        "nrmse_damped": float(nrmse_p) if np.isfinite(nrmse_p) else 999.0,
        "coupling_score_inv_nrmse": float(coupling_inv_nrmse),
        "mase_damped": float(mase_p) if np.isfinite(mase_p) else 999.0,
        "sindy_bic_dr": float(bic_dr),
        "ljung_box_p_lag10": float(lb_pval_lag10) if np.isfinite(lb_pval_lag10) else np.nan,
        "ljung_box_sindy_p_lag10": float(lb_sindy_pval_lag10) if np.isfinite(lb_sindy_pval_lag10) else np.nan,
    }
    if oos_horizon > 0:
        out_dict["_oos_det_prices"] = oos_det_prices
    return out_dict


def audit_pillar2_coupling() -> Dict[str, Any]:
    np.random.seed(SEED)

    # 2.1 Audit all 6 Toy Models under Classical Mode (disable_norm=True, disable_returns=True, poly=2)
    # and Default Financial Mode (disable_norm=False, disable_returns=False, poly=1)
    toy_results: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(str(PROJECT_ROOT / "data" / "toy_models" / "*.csv"))):
        name = Path(p).name
        df_toy = pd.read_csv(p)
        res_classic = _evaluate_coupling_on_slice(
            df_toy, smooth_tol=0.0005, cusum_h=50.0, cusum_k=2.0,
            poly_degree=2, disable_norm=True, disable_returns=True
        )
        res_fin = _evaluate_coupling_on_slice(
            df_toy, smooth_tol=0.005, cusum_h=5.0, cusum_k=1.0,
            poly_degree=1, disable_norm=False, disable_returns=False
        )
        toy_results.append({
            "file": name,
            "rows": len(df_toy),
            "classical_mode": res_classic,
            "financial_mode": res_fin,
        })

    # Verify `notebooks_val/toy_model_validation.py` bypasses src/quant_engine/
    tmv_text = (PROJECT_ROOT / "notebooks_val" / "toy_model_validation.py").read_text(encoding="utf-8")
    tmv_imports_engine = ("ContinuousBlender" in tmv_text) or ("PhysicsDiscoverer" in tmv_text)

    # 2.2 Pure Random Walk / White-Noise Illusion Benchmark (30 Monte Carlo seeds, T=500)
    # Ground truth: dr/dt = 0 (pure i.i.d. Gaussian log-returns + independent lognormal volume)
    rw_records = []
    true_ode_records = []
    for s_idx in range(30):
        rng = np.random.default_rng(SEED + s_idx)
        n_w = 500
        # Pure driftless random walk
        r_rw = rng.normal(0.0, 0.02, size=n_w)
        p_rw = 100.0 * np.exp(np.cumsum(r_rw))
        v_rw = np.exp(rng.normal(12.0, 0.5, size=n_w))
        df_rw = pd.DataFrame({"Close": p_rw, "Volume": v_rw})
        rw_records.append(
            _evaluate_coupling_on_slice(df_rw, smooth_tol=0.005, cusum_h=5.0, cusum_k=1.0, poly_degree=1)
        )

        # True coupled damped harmonic log-price wave with low noise
        t_grid = np.arange(n_w, dtype=np.float64)
        omega = 2.0 * np.pi / 80.0
        r_true = 0.015 * np.cos(omega * t_grid) * np.exp(-0.001 * t_grid) + rng.normal(0.0, 0.0015, size=n_w)
        v_true = 1e5 * (2.0 + np.sin(omega * t_grid)) + rng.normal(0.0, 2e3, size=n_w)
        p_true = 100.0 * np.exp(np.cumsum(r_true))
        df_true = pd.DataFrame({"Close": p_true, "Volume": v_true})
        true_ode_records.append(
            _evaluate_coupling_on_slice(
                df_true, smooth_tol=0.0002, cusum_h=15.0, cusum_k=1.5, poly_degree=1
            )
        )

    df_rw_res = pd.DataFrame(rw_records)
    df_true_res = pd.DataFrame(true_ode_records)

    # Compute Cohen's d & AUROC separating True Coupled ODE (1) vs Pure Random Walk Illusion (0)
    candidate_cols = [
        "sindy_r2_reported",
        "r2_dr_only",
        "spline_price_r2",
        "traj_r2_damped",
        "lins_ccc_damped",
        "coupling_score_inv_nrmse",
    ]
    discrimination_bench: Dict[str, Any] = {}
    for col in candidate_cols:
        v1 = df_true_res[col].values.astype(np.float64)
        v0 = df_rw_res[col].values.astype(np.float64)
        v1 = np.clip(v1, -10.0, 10.0)
        v0 = np.clip(v0, -10.0, 10.0)
        pooled_sd = np.sqrt(0.5 * (np.var(v1) + np.var(v0)))
        cohens_d = float((np.mean(v1) - np.mean(v0)) / max(pooled_sd, 1e-12))
        # Exact Mann-Whitney AUROC
        u_stat = np.sum(v1[:, None] > v0[None, :]) + 0.5 * np.sum(v1[:, None] == v0[None, :])
        auroc = float(u_stat / (len(v1) * len(v0)))
        discrimination_bench[col] = {
            "true_ode_mean": round(float(np.mean(v1)), 4),
            "random_walk_mean": round(float(np.mean(v0)), 4),
            "cohens_d": round(cohens_d, 3),
            "auroc": round(auroc, 4),
        }

    # 2.3 Rolling Market Windows on `data_sintetica/btc_sintetico_2000.csv` (78 windows)
    df_btc_syn = pd.read_csv(PROJECT_ROOT / "data_sintetica" / "btc_sintetico_2000.csv")
    close_btc = df_btc_syn["Close"].values.astype(np.float64)
    rolling_rows = []
    for end_idx in range(150, len(df_btc_syn) - 300 + 1, 20):
        df_sl = df_btc_syn.iloc[:end_idx].copy()
        c_metrics = _evaluate_coupling_on_slice(
            df_sl, smooth_tol=0.005, cusum_h=5.0, cusum_k=1.0, poly_degree=1, oos_horizon=50
        )

        # Measure 5-step (B1) and 50-step (B10) OOS MAPE of this exact model
        pred_50 = np.array(c_metrics.pop("_oos_det_prices", []), dtype=np.float64)
        act_50 = close_btc[end_idx : end_idx + 50]
        if len(pred_50) == 50:
            oos_mape_b1 = float(np.mean(np.abs((act_50[:5] - pred_50[:5]) / act_50[:5])) * 100.0)
            oos_mape_b10 = float(np.mean(np.abs((act_50 - pred_50) / act_50)) * 100.0)
        else:
            oos_mape_b1, oos_mape_b10 = np.nan, np.nan

        c_metrics["end_idx"] = end_idx
        c_metrics["oos_mape_b1"] = oos_mape_b1
        c_metrics["oos_mape_b10"] = oos_mape_b10
        rolling_rows.append(c_metrics)

    df_roll = pd.DataFrame(rolling_rows)

    # Visual Coupling Ground-Truth Oracle in-sample = Lin's CCC(P_reg, P_hat_damped) and -NRMSE(P_reg, P_hat_damped)
    corr_vs_visual_coupling: Dict[str, Any] = {}
    for col in [
        "sindy_r2_reported",
        "r2_dr_only",
        "spline_price_r2",
        "ui_global_spline_price_r2",
        "traj_r2_damped",
        "coupling_score_inv_nrmse",
        "lins_ccc_damped",
    ]:
        rho_vis, p_vis = spearmanr(df_roll[col], -df_roll["nrmse_damped"], nan_policy="omit")
        rho_oos, p_oos = spearmanr(df_roll[col], -df_roll["oos_mape_b1"], nan_policy="omit")
        corr_vs_visual_coupling[col] = {
            "spearman_vs_insample_price_accuracy": round(float(rho_vis), 4),
            "p_val_insample": round(float(p_vis), 4),
            "spearman_vs_oos_b1_accuracy": round(float(rho_oos), 4),
            "p_val_oos_b1": round(float(p_oos), 4),
        }

    thresh_counts = df_roll["threshold_used"].value_counts().to_dict()

    return {
        "toy_model_validation_script_uses_engine_classes": bool(tmv_imports_engine),
        "toy_models_audit": toy_results,
        "random_walk_illusion_30_seeds": {
            "mean_sindy_r2_reported": round(float(df_rw_res["sindy_r2_reported"].mean()), 4),
            "max_sindy_r2_reported": round(float(df_rw_res["sindy_r2_reported"].max()), 4),
            "mean_r2_dr_only": round(float(df_rw_res["r2_dr_only"].mean()), 4),
            "mean_r2_dv_only": round(float(df_rw_res["r2_dv_only"].mean()), 4),
            "zero_interior_knots_pct": round(float((df_rw_res["interior_knots_r"] == 0).mean() * 100.0), 2),
            "mean_s_over_tss_ratio": round(float(df_rw_res["s_over_tss_ratio"].mean()), 1),
            "mean_spline_var_retained_pct": round(float(df_rw_res["spline_var_retained_ratio"].mean() * 100.0), 3),
            "min_threshold_0001_selected_pct": round(float((df_rw_res["threshold_used"] == 0.0001).mean() * 100.0), 2),
            "ljung_box_white_noise_pass_pct": round(float((df_rw_res["ljung_box_p_lag10"] > 0.05).mean() * 100.0), 2),
        },
        "candidate_metrics_discrimination_true_vs_rw": discrimination_bench,
        "rolling_78_windows_btc_sintetico": {
            "mean_sindy_r2_reported": round(float(df_roll["sindy_r2_reported"].mean()), 4),
            "mean_r2_dr_only": round(float(df_roll["r2_dr_only"].mean()), 4),
            "mean_r2_dv_only": round(float(df_roll["r2_dv_only"].mean()), 4),
            "zero_interior_knots_pct": round(float((df_roll["interior_knots_r"] == 0).mean() * 100.0), 2),
            "mean_s_over_tss_ratio": round(float(df_roll["s_over_tss_ratio"].mean()), 1),
            "median_regime_spline_price_r2": round(float(df_roll["spline_price_r2"].median()), 4),
            "median_ui_global_spline_price_r2": round(float(df_roll["ui_global_spline_price_r2"].median()), 4),
            "median_ui_cliff_jump_at_t_pct": round(float(df_roll["ui_cliff_jump_at_t_pct"].median()), 2),
            "mean_traj_r2_damped": round(float(df_roll["traj_r2_damped"].mean()), 4),
            "median_lins_ccc_damped": round(float(df_roll["lins_ccc_damped"].median()), 4),
            "threshold_used_distribution": {str(k): int(v) for k, v in thresh_counts.items()},
            "ljung_box_pass_rate_pct": round(float((df_roll["ljung_box_p_lag10"] > 0.05).mean() * 100.0), 2),
            "ljung_box_sindy_total_pass_rate_pct": round(
                float((df_roll["ljung_box_sindy_p_lag10"] > 0.05).mean() * 100.0), 2
            ),
            "correlations_vs_visual_and_oos": corr_vs_visual_coupling,
        },
    }


# =============================================================================
# PILLAR 3: OUT-OF-SAMPLE PREDICTIVE METRICS AUDIT
# =============================================================================

def exact_reconstruct_market_signs(
    abs_profit_mat: np.ndarray,
    naive_mape_mat: np.ndarray,
    exact_zero_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Reconstruct exact ground-truth cumulative return signs `sign(P_{t+5b} - P_t)` for all
    iterations k in [0..N-1] and blocks b in [1..60] from `|Profit_B{b}|` and `Naive_MAPE_B{b}`
    using sparse-Jacobian nonlinear least-squares over the 15x-overdetermined stride=20 grid.
    When `exact_zero_mask` (`Naive['CumHit_B{b}'] == 1.0`) is supplied, exact flat closes are
    distinguished from small non-zero moves (`0 < |ret| < 0.005%`) that round to `0.00%`.
    """
    N = abs_profit_mat.shape[0]
    M = N + 15
    rows_i, cols_j, targets_r, targets_nm = [], [], [], []
    for k in range(N):
        for m in range(1, 16):
            rows_i.append(k)
            cols_j.append(k + m)
            targets_r.append(abs_profit_mat[k, 4 * m - 1] / 100.0)
            targets_nm.append(naive_mape_mat[k, 4 * m - 1] / 100.0)
    rows_i_arr = np.array(rows_i, dtype=np.int32)
    cols_j_arr = np.array(cols_j, dtype=np.int32)
    targets_r_arr = np.array(targets_r, dtype=np.float64)
    targets_nm_arr = np.array(targets_nm, dtype=np.float64)

    P_init = np.ones(M, dtype=np.float64)
    for j in range(1, M):
        mask = cols_j_arr == j
        i_prev, r_prev, nm_prev = rows_i_arr[mask], targets_r_arr[mask], targets_nm_arr[mask]
        cands = []
        for ip, rp in zip(i_prev, r_prev):
            cands.append(P_init[ip] * (1.0 + rp))
            if 1.0 - rp > 0.05:
                cands.append(P_init[ip] * (1.0 - rp))
        best_c, best_loss = P_init[j - 1], 1e18
        for c in cands:
            loss = float(np.sum(np.abs(np.abs(c / P_init[i_prev] - 1.0) - r_prev)))
            loss += 0.2 * float(np.sum(np.abs(nm_prev - np.abs(c - P_init[i_prev]) / c)))
            if loss < best_loss:
                best_loss, best_c = loss, c
        P_init[j] = best_c

    # Sparse Jacobian structure: each equation e depends ONLY on u[rows_i[e]] and u[cols_j[e]]
    n_eq = len(rows_i_arr)
    sparsity = lil_matrix((2 * n_eq, M), dtype=int)
    for e_idx in range(n_eq):
        ii, jj = int(rows_i_arr[e_idx]), int(cols_j_arr[e_idx])
        sparsity[e_idx, ii] = 1
        sparsity[e_idx, jj] = 1
        sparsity[n_eq + e_idx, ii] = 1
        sparsity[n_eq + e_idx, jj] = 1

    best_P, best_cost = P_init, 1e18
    for sign_flip in [1.0, -1.0]:
        u0 = np.clip(sign_flip * np.log(np.maximum(P_init, 1e-6)), -12.0, 12.0)
        u0 -= u0[0]

        def res_fn(u: np.ndarray) -> np.ndarray:
            P = np.exp(u)
            ratio = P[cols_j_arr] / P[rows_i_arr]
            r_err = np.abs(ratio - 1.0) - targets_r_arr
            nm_err = 0.05 * (np.abs(ratio - 1.0) / ratio - targets_nm_arr)
            return np.concatenate([r_err, nm_err])

        sol = least_squares(
            res_fn,
            u0,
            jac_sparsity=sparsity,
            bounds=(-15.0, 15.0),
            loss="soft_l1",
            f_scale=0.002,
            max_nfev=80,
        )
        if sol.cost < best_cost:
            best_cost, best_P = float(sol.cost), np.exp(sol.x)

    signs = np.zeros((N, 60), dtype=np.float64)
    tri_errs = []
    for r_mod in range(1, 5):
        candle_map: Dict[int, List[Tuple[int, int]]] = {}
        for k in range(N):
            for b in range(r_mod, 61, 4):
                candle_map.setdefault(4 * k + b, []).append((k, b - 1))
        for _, obs_list in candle_map.items():
            cands = []
            for k, b_idx in obs_list:
                rb = abs_profit_mat[k, b_idx] / 100.0
                cands.append(best_P[k] * (1.0 + rb))
                if 1.0 - rb > 0.02:
                    cands.append(best_P[k] * (1.0 - rb))
            best_c, best_loss = cands[0], 1e18
            for c in cands:
                loss = sum(
                    abs(abs(c / best_P[k] - 1.0) - abs_profit_mat[k, b_idx] / 100.0)
                    + 0.1 * abs(naive_mape_mat[k, b_idx] / 100.0 - abs(c - best_P[k]) / c)
                    for k, b_idx in obs_list
                )
                if loss < best_loss:
                    best_loss, best_c = loss, c
            if len(obs_list) > 1:
                tri_errs.append(best_loss / len(obs_list))
            for k, b_idx in obs_list:
                rb = abs_profit_mat[k, b_idx] / 100.0
                if exact_zero_mask is not None:
                    is_exact_zero = bool(exact_zero_mask[k, b_idx])
                else:
                    is_exact_zero = rb < 1e-9
                signs[k, b_idx] = 0.0 if is_exact_zero else (1.0 if best_c >= best_P[k] else -1.0)
    return signs, best_P, float(np.median(tri_errs))


def audit_pillar3_oos_metrics() -> Dict[str, Any]:
    np.random.seed(SEED)

    # 3.0 Verify sign-reconstructor accuracy on known synthetic ground truth (`btc_sintetico_2000.csv`)
    df_syn = pd.read_csv(PROJECT_ROOT / "data_sintetica" / "btc_sintetico_2000.csv")
    c_syn = df_syn["Close"].values.astype(np.float64)
    iters_syn = list(range(150, len(c_syn) - 300 + 1, 20))
    gt_signs = np.zeros((len(iters_syn), 60), dtype=np.float64)
    abs_p_syn = np.zeros((len(iters_syn), 60), dtype=np.float64)
    nm_syn = np.zeros((len(iters_syn), 60), dtype=np.float64)
    for i, end_idx in enumerate(iters_syn):
        p0 = c_syn[end_idx - 1]
        for b in range(1, 61):
            p_blk = c_syn[end_idx + (b - 1) * 5 : end_idx + b * 5]
            ret = ((p_blk[-1] - p0) / p0) * 100.0
            gt_signs[i, b - 1] = np.sign(ret)
            abs_p_syn[i, b - 1] = round(abs(ret), 2)
            nm_syn[i, b - 1] = round(float(np.mean(np.abs((p_blk - p0) / p_blk)) * 100.0), 2)

    rec_signs_syn, _, _ = exact_reconstruct_market_signs(abs_p_syn, nm_syn)
    nz_mask = gt_signs != 0
    reconstructor_verification = {
        "overall_60_blocks_accuracy_pct": round(float((rec_signs_syn[nz_mask] == gt_signs[nz_mask]).mean() * 100.0), 4),
        "B1_accuracy_pct": round(float((rec_signs_syn[:, 0] == gt_signs[:, 0]).mean() * 100.0), 2),
        "B10_accuracy_pct": round(float((rec_signs_syn[:, 9] == gt_signs[:, 9]).mean() * 100.0), 2),
        "B30_accuracy_pct": round(float((rec_signs_syn[:, 29] == gt_signs[:, 29]).mean() * 100.0), 2),
        "B60_accuracy_pct": round(float((rec_signs_syn[:, 59] == gt_signs[:, 59]).mean() * 100.0), 2),
    }

    # 3.1 Reconstruct true market directional outcomes across all 715 episodes of `unified_benchmark_db.csv`
    df_db = pd.read_csv(PROJECT_ROOT / "notebooks_val" / "unified_benchmark_db.csv")
    true_sign_lookup: Dict[Tuple[str, int], np.ndarray] = {}
    lstm_abs_profit_lookup: Dict[Tuple[str, int], np.ndarray] = {}
    asset_bull_rates: Dict[str, Any] = {}

    p_cols = [f"Profit_B{b}" for b in range(1, 61)]
    nm_cols = [f"Naive_MAPE_B{b}" for b in range(1, 61)]
    ch_cols = [f"CumHit_B{b}" for b in range(1, 61)]

    for ticker in sorted(df_db["Ticker"].unique()):
        sub = (
            df_db[(df_db["Ticker"] == ticker) & (df_db["Model"] == "LSTM")]
            .sort_values("Iteracion (Velas Vistas)")
            .reset_index(drop=True)
        )
        sub_nv = (
            df_db[(df_db["Ticker"] == ticker) & (df_db["Model"] == "Naive")]
            .sort_values("Iteracion (Velas Vistas)")
            .reset_index(drop=True)
        )
        abs_p = np.abs(sub[p_cols].values.astype(np.float64))
        nm = sub[nm_cols].values.astype(np.float64)
        # Naive records CumHit_B{b} == 1.0 iff delta_act_cum == 0.0 BEFORE 2-decimal Profit rounding
        ez_mask = (sub_nv[ch_cols].values.astype(np.float64) == 1.0) if len(sub_nv) == len(sub) else None
        signs, p_est, med_err = exact_reconstruct_market_signs(abs_p, nm, exact_zero_mask=ez_mask)
        asset_bull_rates[ticker] = {
            "episodes": int(len(sub)),
            "price_multiple_10y": round(float(p_est[-1] / p_est[0]), 2),
            "median_triangulation_err": round(med_err, 6),
            "bull_pct_B1": round(float((signs[:, 0] > 0).mean() * 100.0), 2),
            "bull_pct_B10": round(float((signs[:, 9] > 0).mean() * 100.0), 2),
            "bull_pct_B30": round(float((signs[:, 29] > 0).mean() * 100.0), 2),
            "bull_pct_B60": round(float((signs[:, 59] > 0).mean() * 100.0), 2),
        }
        for idx, row in sub.iterrows():
            key_ti = (ticker, int(row["Iteracion (Velas Vistas)"]))
            true_sign_lookup[key_ti] = signs[idx]
            lstm_abs_profit_lookup[key_ti] = abs_p[idx]

    # Compute Confusion Matrices, True MCC, Balanced Accuracy, Skill vs Always-Long
    horizon_audit: Dict[str, Any] = {}
    for b in [1, 10, 30, 60]:
        sub_lstm_all = df_db[df_db["Model"] == "LSTM"]
        al_hits, al_profs = [], []
        for _, r in sub_lstm_all.iterrows():
            ts = true_sign_lookup[(r["Ticker"], int(r["Iteracion (Velas Vistas)"]))][b - 1]
            abs_ret = abs(float(r[f"Profit_B{b}"]))
            al_hits.append(1.0 if ts == 1.0 else 0.0)
            al_profs.append(ts * abs_ret)
        bull_base_pct = float(np.mean(al_hits) * 100.0)
        al_mean_profit = float(np.mean(al_profs))

        models_b: Dict[str, Any] = {
            "Always_Long_Trivial": {
                "n_valid": len(al_hits),
                "n_aligned": len(al_hits),
                "excluded_recycled_rows": 0,
                "cumhit_pct": round(bull_base_pct, 2),
                "aligned_cumhit_pct": round(bull_base_pct, 2),
                "matched_always_long_pct": round(bull_base_pct, 2),
                "skill_vs_always_long_pp": 0.0,
                "skill_vs_matched_long_pp": 0.0,
                "long_pred_pct": 100.0,
                "flat_pred_count": 0,
                "tp": int(sum(1 for x in al_hits if x == 1.0)),
                "fp": int(sum(1 for _, r in sub_lstm_all.iterrows() if true_sign_lookup[(r["Ticker"], int(r["Iteracion (Velas Vistas)"]))][b - 1] < 0)),
                "tn": 0,
                "fn": 0,
                "true_mcc": 0.0,
                "balanced_acc_pct": 50.0,
                "mean_profit_pct": round(al_mean_profit, 2),
            }
        }

        for m in ["LSTM", "Kinetopus", "Kinetopus_Original", "ARIMA", "Naive"]:
            sub_raw = df_db[(df_db["Model"] == m) & (df_db["Validez"] == "OK") & df_db[f"CumHit_B{b}"].notna()]
            # Exclude recycled legacy rows (specifically the 54 `(XLF, ARIMA)` rows from 5y `backtest_arima_.csv`
            # where `Profit_B{b}` is NaN and calendar dates do not align with the 10y `true_sign_lookup`)
            sub = sub_raw[sub_raw[f"Profit_B{b}"].notna()]
            excluded_recycled = int(len(sub_raw) - len(sub))

            tp = fp = tn = fn = flat_pred = 0
            matched_al_hits: List[float] = []
            for _, r in sub.iterrows():
                key = (r["Ticker"], int(r["Iteracion (Velas Vistas)"]))
                if key not in true_sign_lookup:
                    continue
                ts = true_sign_lookup[key][b - 1]
                matched_al_hits.append(1.0 if ts == 1.0 else 0.0)
                if ts == 0.0:
                    continue
                hit = float(r[f"CumHit_B{b}"])
                prof = float(r[f"Profit_B{b}"])
                lstm_abs_ret = float(lstm_abs_profit_lookup[key][b - 1])
                if hit == 1.0:
                    ps = ts
                elif abs(prof) < 1e-9 and (lstm_abs_ret > 1e-9 or not np.signbit(prof)):
                    # Exact flat prediction (`delta_pred_cum == 0.0`):
                    # In `arima_evaluator.py:111`, `0.0 * (-5.23)` yields IEEE-754 `-0.0`, so whenever
                    # `lstm_abs_ret > 0.00%` and `abs(prof) == 0.0`, `delta_pred_cum` is guaranteed `0.0`.
                    # On tiny non-zero `<0.005%` moves (`lstm_abs_ret == 0.0`, e.g. XLF@1370 B10),
                    # `Naive` has `+0.0` (`not signbit`) whereas active wrong calls have `-0.0` (`signbit`).
                    flat_pred += 1
                    continue
                else:
                    ps = -ts
                if ps > 0 and ts > 0:
                    tp += 1
                elif ps > 0 and ts < 0:
                    fp += 1
                elif ps < 0 and ts < 0:
                    tn += 1
                elif ps < 0 and ts > 0:
                    fn += 1

            non_flat = tp + fp + tn + fn
            long_pct = (tp + fp) / max(non_flat, 1) * 100.0
            denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
            mcc = float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0
            bal_acc = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) * 100.0
            cond_hit_non_flat = (tp + tn) / max(non_flat, 1) * 100.0
            hr_raw = float(sub_raw[f"CumHit_B{b}"].mean() * 100.0)
            hr_aligned = float(sub[f"CumHit_B{b}"].mean() * 100.0) if len(sub) > 0 else np.nan
            matched_al_pct = float(np.mean(matched_al_hits) * 100.0) if matched_al_hits else bull_base_pct
            mp = float(sub[f"Profit_B{b}"].mean()) if len(sub) > 0 else np.nan

            models_b[m] = {
                "n_valid": int(len(sub_raw)),
                "n_aligned": int(len(sub)),
                "excluded_recycled_rows": excluded_recycled,
                "cumhit_pct": round(hr_raw, 2),
                "aligned_cumhit_pct": round(hr_aligned, 2),
                "conditional_hit_nonflat_pct": round(cond_hit_non_flat, 2),
                "matched_always_long_pct": round(matched_al_pct, 2),
                "skill_vs_always_long_pp": round(hr_raw - bull_base_pct, 2),
                "skill_vs_matched_long_pp": round(hr_aligned - matched_al_pct, 2),
                "long_pred_pct": round(long_pct, 2),
                "flat_pred_count": int(flat_pred),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "true_mcc": round(mcc, 4),
                "balanced_acc_pct": round(bal_acc, 2),
                "mean_profit_pct": round(mp, 2) if np.isfinite(mp) else None,
            }
        horizon_audit[f"B{b}"] = models_b

    # Per-asset B30 comparison: Kinetopus vs Always-Long
    b30_per_asset: Dict[str, Any] = {}
    for ticker in sorted(df_db["Ticker"].unique()):
        sub_kt = df_db[(df_db["Ticker"] == ticker) & (df_db["Model"] == "Kinetopus") & (df_db["Validez"] == "OK")]
        kt_hr = float(sub_kt["CumHit_B30"].mean() * 100.0)
        kt_prof = float(sub_kt["Profit_B30"].mean())
        bull_b30 = asset_bull_rates[ticker]["bull_pct_B30"]
        sub_l = df_db[(df_db["Ticker"] == ticker) & (df_db["Model"] == "LSTM")]
        al_p = float(np.mean([
            true_sign_lookup[(ticker, int(r["Iteracion (Velas Vistas)"]))][29] * abs(float(r["Profit_B30"]))
            for _, r in sub_l.iterrows()
        ]))
        b30_per_asset[ticker] = {
            "always_long_b30_pct": bull_b30,
            "kinetopus_b30_pct": round(kt_hr, 2),
            "edge_over_always_long_pp": round(kt_hr - bull_b30, 2),
            "always_long_profit_b30_pct": round(al_p, 2),
            "kinetopus_profit_b30_pct": round(kt_prof, 2),
        }

    # 3.2 MAPE Asymmetry & Explosion Audit
    mape_explosion_audit: Dict[str, Any] = {}
    for m in ["Kinetopus", "Kinetopus_Original", "LSTM", "ARIMA", "Naive"]:
        sub = df_db[(df_db["Model"] == m) & (df_db["Validez"] == "OK")]
        vals_b60 = sub["MAPE_B60"].dropna().values.astype(np.float64)
        mape_explosion_audit[m] = {
            "median_B60": round(float(np.median(vals_b60)), 2),
            "mean_B60": round(float(np.mean(vals_b60)), 2),
            "p95_B60": round(float(np.percentile(vals_b60, 95)), 2),
            "max_B60": round(float(np.max(vals_b60)), 2),
            "pct_over_100_mape_B60": round(float((vals_b60 > 100.0).mean() * 100.0), 2),
        }

    # Empirical Naive_MAPE up-move vs down-move asymmetry on unified_benchmark_db.csv at B60 (for 20%..40% magnitude moves)
    up_nmapes, dn_nmapes = [], []
    for _, r in df_db[df_db["Model"] == "LSTM"].iterrows():
        ts = true_sign_lookup[(r["Ticker"], int(r["Iteracion (Velas Vistas)"]))][59]
        mag = abs(float(r["Profit_B60"]))
        if 20.0 <= mag <= 40.0:
            if ts > 0:
                up_nmapes.append(float(r["Naive_MAPE_B60"]))
            elif ts < 0:
                dn_nmapes.append(float(r["Naive_MAPE_B60"]))

    # 3.3 Endpoint Profit Path-Blindness Audit (adverse intermediate excursions on winning B60 trades)
    sub_kt_ok = df_db[(df_db["Model"] == "Kinetopus") & (df_db["Validez"] == "OK")].copy()
    prof_mat_kt = sub_kt_ok[p_cols].values.astype(np.float64)
    # Note: in WalkForwardEvaluator, Profit_B{b} uses delta_pred_cum(b), which for monotonic SINDy drift has constant sign.
    # Measure worst intermediate Profit_B1..B59 among episodes where final Profit_B60 > 0:
    win_b60_mask = prof_mat_kt[:, 59] > 0
    min_intermediate_on_winners = np.min(prof_mat_kt[win_b60_mask, :59], axis=1)
    pct_winners_with_10pct_dd = float((min_intermediate_on_winners < -10.0).mean() * 100.0)
    pct_winners_with_20pct_dd = float((min_intermediate_on_winners < -20.0).mean() * 100.0)

    # Asset concentration of Kinetopus B30 total profit
    kt_b30_sum_all = float(sub_kt_ok["Profit_B30"].sum())
    kt_b30_sum_btc = float(sub_kt_ok[sub_kt_ok["Ticker"] == "BTC-USD"]["Profit_B30"].sum())

    # 3.4 Probabilistic Monte Carlo Cone Coverage Audit on `btc_sintetico_2000.csv` (78 windows, horizon=300)
    # Also scan codebase for Ljung-Box usage in src/ and tests/
    ljung_box_refs_in_src_tests = 0
    for folder in ["src", "tests"]:
        for pyf in (PROJECT_ROOT / folder).rglob("*.py"):
            txt = pyf.read_text(encoding="utf-8", errors="replace").lower()
            if "ljung" in txt or "acorr_ljungbox" in txt:
                ljung_box_refs_in_src_tests += 1

    cone_cov_90 = {1: [], 10: [], 30: [], 60: []}
    cone_cov_50 = {1: [], 10: [], 30: [], 60: []}
    cone_width_90_pct = {1: [], 10: [], 30: [], 60: []}
    cone_aborted = 0
    mc_eval_iters = iters_syn[::2]  # 39 deterministic windows (stride=40) across full 2000-candle series

    np.random.seed(SEED)
    ones_1000 = np.ones(1000, dtype=np.float64)
    for end_idx in mc_eval_iters:
        df_sl = df_syn.iloc[:end_idx].copy()
        log_r, vol_z, p_raw, dt_val = MarketLoader.prepare_quant_input(df_sl)
        t = np.arange(len(log_r), dtype=np.float64)
        sa = SpectralAnalyzer(top_k=2)
        pr = sa._compute_fft(log_r, 1.0, 2)["periods"]
        pv = sa._compute_fft(vol_z, 1.0, 2)["periods"]
        bl = ContinuousBlender(tolerance=0.005)
        bl.fit(t, log_r, pr, 0)
        bl.fit(t, vol_z, pv, 1)
        rs, rd, _ = bl.compute_continuous(0, t)
        vs, vd, _ = bl.compute_continuous(1, t)
        shifts = RegimeShiftDetector(threshold=5.0, drift=1.0).detect(log_r, rs)["shift_indices"]
        st = shifts[-1] if len(shifts) > 0 else 0
        if len(t) - st < 15:
            st = shifts[-2] if len(shifts) > 1 else 0

        sig_r = float(np.std(log_r[st:] - rs[st:]))
        sig_v = float(np.std(vol_z[st:] - vs[st:]))
        x_reg_mc = np.column_stack((rs[st:], vs[st:]))
        xd_reg_mc = np.column_stack((rd[st:], vd[st:]))
        disc_mc = PhysicsDiscoverer(poly_degree=1)
        rep_mc = disc_mc.extract_equations(
            t=t[st:],
            x=x_reg_mc,
            x_dot=xd_reg_mc,
            dt=1.0,
            horizon_steps=0,
            sigma_res_r=sig_r,
            sigma_res_v=sig_v,
            last_price=float(p_raw[-1]),
        )
        # Bit-exact float64 execution of `physics.py:218-280` (max_abs_diff == 0.0 vs `self.model.predict`)
        coefs_mc = np.ascontiguousarray(disc_mc.model.coefficients(), dtype=np.float64)
        mu_v_mc = float(np.mean(x_reg_mc[:, 1]))
        sig_v_z = float(np.std(x_reg_mc[:, 1]))
        if sig_v_z < 1e-8:
            sig_v_z = 1.0
        x_last_mc = np.array([[x_reg_mc[-1, 0] * 100.0, (x_reg_mc[-1, 1] - mu_v_mc) / sig_v_z]], dtype=np.float64)
        x_cur_mc = np.repeat(x_last_mc, 1000, axis=0)
        unstable_mc = (rep_mc["score"] < 0.05) or bool(rep_mc["empty_r_eq"])
        pred_path_mc: List[np.ndarray] = []
        if not unstable_mc:
            for _ in range(300):
                theta_mc = np.column_stack((ones_1000, x_cur_mc[:, 0], x_cur_mc[:, 1]))
                xd_pred_mc = theta_mc @ coefs_mc.T
                noise_r = np.random.normal(0, 1, size=(1000, 1)) * sig_r * 100.0
                noise_r = np.clip(noise_r, -3.0 * sig_r * 100.0, 3.0 * sig_r * 100.0)
                noise_v = np.random.normal(0, 1, size=(1000, 1)) * sig_v
                noise_v = np.clip(noise_v, -3.0 * sig_v, 3.0 * sig_v)
                x_cur_mc = x_cur_mc * 0.99 + xd_pred_mc + np.column_stack((noise_r, noise_v))
                x_cur_mc[:, 0] = np.clip(x_cur_mc[:, 0], -3.0, 3.0)
                x_cur_mc[:, 1] = np.clip(x_cur_mc[:, 1], -3.0, 3.0)
                if np.any(np.isnan(x_cur_mc)) or np.any(np.isinf(x_cur_mc)) or np.max(np.abs(x_cur_mc)) > 1e6:
                    unstable_mc = True
                    break
                pred_path_mc.append(x_cur_mc.copy())
        if unstable_mc or len(pred_path_mc) != 300:
            cone_aborted += 1
            continue
        path_3d_mc = np.array(pred_path_mc, dtype=np.float64)
        price_paths_mc = float(p_raw[-1]) * np.exp(np.cumsum(path_3d_mc[:, :, 0] / 100.0, axis=0))
        p5, p25, p50, p75, p95 = np.percentile(price_paths_mc, [5, 25, 50, 75, 95], axis=1)
        act_300 = c_syn[end_idx : end_idx + 300]
        for b in [1, 10, 30, 60]:
            step_idx = b * 5 - 1
            pa = act_300[step_idx]
            cone_cov_90[b].append(1.0 if (p5[step_idx] <= pa <= p95[step_idx]) else 0.0)
            cone_cov_50[b].append(1.0 if (p25[step_idx] <= pa <= p75[step_idx]) else 0.0)
            cone_width_90_pct[b].append(float((p95[step_idx] - p5[step_idx]) / p_raw[-1] * 100.0))

    mc_cone_summary = {
        "total_windows": len(mc_eval_iters),
        "aborted_unstable_cones": int(cone_aborted),
        "horizons": {
            f"B{b}_step_{b*5}": {
                "empirical_90_pi_coverage_pct": round(float(np.mean(cone_cov_90[b]) * 100.0), 2) if cone_cov_90[b] else None,
                "empirical_50_pi_coverage_pct": round(float(np.mean(cone_cov_50[b]) * 100.0), 2) if cone_cov_50[b] else None,
                "mean_90_cone_width_pct_of_spot": round(float(np.mean(cone_width_90_pct[b])), 2) if cone_width_90_pct[b] else None,
            }
            for b in [1, 10, 30, 60]
        },
    }

    return {
        "sign_reconstructor_self_test": reconstructor_verification,
        "asset_bull_base_rates": asset_bull_rates,
        "horizon_directional_audit": horizon_audit,
        "b30_per_asset_vs_always_long": b30_per_asset,
        "mape_asymmetry_and_explosions": {
            "by_model_B60": mape_explosion_audit,
            "naive_mape_20_to_40pct_up_moves_mean": round(float(np.mean(up_nmapes)), 2) if up_nmapes else None,
            "naive_mape_20_to_40pct_down_moves_mean": round(float(np.mean(dn_nmapes)), 2) if dn_nmapes else None,
        },
        "profit_path_blindness": {
            "kinetopus_b60_winning_episodes": int(np.sum(win_b60_mask)),
            "winners_suffering_gt_10pct_adverse_excursion_pct": round(pct_winners_with_10pct_dd, 2),
            "winners_suffering_gt_20pct_adverse_excursion_pct": round(pct_winners_with_20pct_dd, 2),
            "btc_share_of_total_kinetopus_b30_profit_pct": round(float(kt_b30_sum_btc / kt_b30_sum_all * 100.0), 2),
        },
        "ljung_box_calls_in_src_or_tests": ljung_box_refs_in_src_tests,
        "monte_carlo_cone_calibration": mc_cone_summary,
    }


# =============================================================================
# PILLAR 4: WALK-FORWARD PROTOCOL, DATA LEAKAGE & OPTIMIZATION_LAB AUDIT
# =============================================================================

def audit_pillar4_walkforward_and_optlab(pillar3_data: Dict[str, Any]) -> Dict[str, Any]:
    df_db = pd.read_csv(PROJECT_ROOT / "notebooks_val" / "unified_benchmark_db.csv")

    # 4.1 Overlapping Windows, Autocorrelation, Effective Sample Size (N_eff) & HAC Inference
    # Reconstruct per-row Always-Long hits aligned with Kinetopus valid episodes
    sub_lstm = df_db[df_db["Model"] == "LSTM"].sort_values(["Ticker", "Iteracion (Velas Vistas)"])
    sub_naive = df_db[df_db["Model"] == "Naive"].sort_values(["Ticker", "Iteracion (Velas Vistas)"])
    true_sign_lookup: Dict[Tuple[str, int], np.ndarray] = {}
    p_cols = [f"Profit_B{b}" for b in range(1, 61)]
    nm_cols = [f"Naive_MAPE_B{b}" for b in range(1, 61)]
    ch_cols = [f"CumHit_B{b}" for b in range(1, 61)]
    for ticker in sorted(df_db["Ticker"].unique()):
        s_t = sub_lstm[sub_lstm["Ticker"] == ticker].reset_index(drop=True)
        s_nv = sub_naive[sub_naive["Ticker"] == ticker].reset_index(drop=True)
        ez_mask = (s_nv[ch_cols].values.astype(np.float64) == 1.0) if len(s_nv) == len(s_t) else None
        signs, _, _ = exact_reconstruct_market_signs(
            np.abs(s_t[p_cols].values.astype(np.float64)),
            s_t[nm_cols].values.astype(np.float64),
            exact_zero_mask=ez_mask,
        )
        for idx, row in s_t.iterrows():
            true_sign_lookup[(ticker, int(row["Iteracion (Velas Vistas)"]))] = signs[idx]

    sub_kt = (
        df_db[(df_db["Model"] == "Kinetopus") & (df_db["Validez"] == "OK")]
        .sort_values(["Ticker", "Iteracion (Velas Vistas)"])
        .reset_index(drop=True)
    )

    overlap_hac_audit: Dict[str, Any] = {}
    for b in [1, 10, 30, 60]:
        h_candles = b * 5
        stride = 20
        overlap_pct = max(0.0, (1.0 - stride / float(h_candles)) * 100.0)
        max_lag = max(1, int(np.ceil(h_candles / float(stride))))

        # Compute within-asset lag-1 autocorrelation and Newey-West HAC variance pooled across assets
        hits_all = sub_kt[f"CumHit_B{b}"].values.astype(np.float64)
        n_total = len(hits_all)
        p_hat = float(np.mean(hits_all))

        # Naive i.i.d. z-stat vs H0: p = 0.50 (as reported in preprint Table 5.2)
        se_iid = float(np.sqrt(0.25 / n_total))
        z_iid = (p_hat - 0.50) / se_iid
        pval_iid_1s = float(1.0 - norm.cdf(z_iid))

        # Asset-by-asset HAC variance of sum of (hit - 0.5) to respect panel boundaries
        hac_var_total = 0.0
        iid_var_total = 0.0
        lag1_corrs = []
        diff_vs_al_var_total = 0.0
        diffs_vs_al_all = []

        for ticker, grp in sub_kt.groupby("Ticker"):
            h_vec = grp[f"CumHit_B{b}"].values.astype(np.float64)
            if len(h_vec) > 2 and np.std(h_vec) > 1e-12:
                lag1_corrs.append(float(np.corrcoef(h_vec[1:], h_vec[:-1])[0, 1]))
            se_g, vif_g, _ = newey_west_se_mean(h_vec, max_lag=max_lag)
            hac_var_total += (se_g ** 2) * (len(h_vec) ** 2)
            iid_var_total += float(np.var(h_vec)) * len(h_vec)

            al_vec = np.array(
                [
                    1.0 if true_sign_lookup[(ticker, int(it))][b - 1] > 0 else 0.0
                    for it in grp["Iteracion (Velas Vistas)"].values
                ],
                dtype=np.float64,
            )
            d_vec = h_vec - al_vec
            diffs_vs_al_all.extend(d_vec.tolist())
            se_d, _, _ = newey_west_se_mean(d_vec, max_lag=max_lag)
            diff_vs_al_var_total += (se_d ** 2) * (len(d_vec) ** 2)

        se_hac_pooled = float(np.sqrt(hac_var_total) / n_total)
        vif_pooled = hac_var_total / max(iid_var_total, 1e-12)
        n_eff_pooled = n_total / max(vif_pooled, 1.0)
        z_hac_vs_50 = (p_hat - 0.50) / max(se_hac_pooled, 1e-12)
        pval_hac_1s = float(1.0 - norm.cdf(z_hac_vs_50))

        # Paired Diebold-Mariano HAC test vs Trivial Always-Long Baseline
        mean_diff_al = float(np.mean(diffs_vs_al_all))
        se_diff_al = float(np.sqrt(diff_vs_al_var_total) / n_total)
        dm_vs_always_long = mean_diff_al / max(se_diff_al, 1e-12)

        overlap_hac_audit[f"B{b}"] = {
            "horizon_candles": h_candles,
            "overlap_pct": round(overlap_pct, 2),
            "bartlett_lag_truncation": max_lag,
            "mean_within_asset_lag1_autocorr": round(float(np.mean(lag1_corrs)), 4) if lag1_corrs else 0.0,
            "n_nominal": n_total,
            "hac_vif": round(float(vif_pooled), 2),
            "n_effective": round(float(n_eff_pooled), 1),
            "hr_pct": round(p_hat * 100.0, 2),
            "z_iid_vs_50": round(float(z_iid), 3),
            "p_iid_1sided": round(pval_iid_1s, 6),
            "z_hac_vs_50": round(float(z_hac_vs_50), 3),
            "p_hac_1sided": round(pval_hac_1s, 6),
            "dm_hac_vs_always_long": round(float(dm_vs_always_long), 3),
        }

    # 4.2 Survivorship Bias (`Validez == 'OK'`) & Recycled CSV Provenance Audit
    df_ar_legacy = pd.read_csv(PROJECT_ROOT / "notebooks_val" / "backtest_arima_.csv")
    xlf_ar_db = df_db[(df_db["Ticker"] == "XLF") & (df_db["Model"] == "ARIMA")]
    xlf_nv_db = df_db[(df_db["Ticker"] == "XLF") & (df_db["Model"] == "Naive")]

    # Common intersection where ALL 5 models (or primary 4 + Original) have non-NaN B30 & B60
    valid_sets = {}
    for m in df_db["Model"].unique():
        s = df_db[(df_db["Model"] == m) & (df_db["Validez"] == "OK") & df_db["MAPE_B60"].notna()]
        valid_sets[m] = set(zip(s["Ticker"], s["Iteracion (Velas Vistas)"]))

    common_5_models = set.intersection(*valid_sets.values())
    common_no_xlf_arima = set.intersection(
        valid_sets["Kinetopus"], valid_sets["Kinetopus_Original"], valid_sets["LSTM"], valid_sets["Naive"]
    )

    survivorship_table: Dict[str, Any] = {}
    for m in ["Kinetopus", "Kinetopus_Original", "LSTM", "Naive"]:
        s_own = df_db[(df_db["Model"] == m) & (df_db["Validez"] == "OK")]
        s_com = s_own[
            [
                (t, it) in common_no_xlf_arima
                for t, it in zip(s_own["Ticker"], s_own["Iteracion (Velas Vistas)"])
            ]
        ]
        # Also compute Naive-fallback imputed MAPE_B60 across ALL 715 episodes (if FALLO MATEMATICO -> fallback to Naive_MAPE_B60)
        s_all = df_db[df_db["Model"] == m].sort_values(["Ticker", "Iteracion (Velas Vistas)"]).reset_index(drop=True)
        s_nv = df_db[df_db["Model"] == "Naive"].sort_values(["Ticker", "Iteracion (Velas Vistas)"]).reset_index(drop=True)
        imputed_mape_b60 = np.where(s_all["Validez"] == "OK", s_all["MAPE_B60"].values, s_nv["Naive_MAPE_B60"].values)
        imputed_cumhit_b30 = np.where(s_all["Validez"] == "OK", s_all["CumHit_B30"].values, 0.0)

        survivorship_table[m] = {
            "own_valid_n": int(len(s_own)),
            "own_naive_mape_b1_mean": round(float(s_own["Naive_MAPE_B1"].mean()), 4),
            "own_median_mape_b60": round(float(s_own["MAPE_B60"].median()), 2),
            "common_628_median_mape_b60": round(float(s_com["MAPE_B60"].median()), 2),
            "all_715_imputed_median_mape_b60": round(float(np.median(imputed_mape_b60)), 2),
            "own_cumhit_b30_pct": round(float(s_own["CumHit_B30"].mean() * 100.0), 2),
            "common_628_cumhit_b30_pct": round(float(s_com["CumHit_B30"].mean() * 100.0), 2),
            "all_715_zero_imputed_cumhit_b30_pct": round(float(np.mean(imputed_cumhit_b30) * 100.0), 2),
        }

    provenance_audit = {
        "backtest_arima_csv_shape": [int(df_ar_legacy.shape[0]), int(df_ar_legacy.shape[1])],
        "xlf_arima_rows_in_unified_db": int(len(xlf_ar_db)),
        "xlf_other_models_rows_in_unified_db": int(len(xlf_nv_db)),
        "xlf_arima_b16_to_b60_nan_pct": round(float(xlf_ar_db["MAPE_B16"].isna().mean() * 100.0), 2),
        "xlf_arima_rmse_profit_nan_pct": round(float(xlf_ar_db["Profit_B1"].isna().mean() * 100.0), 2),
        "xlf_arima_naive_mape_b1_mean": round(float(xlf_ar_db["Naive_MAPE_B1"].mean()), 4),
        "xlf_naive_naive_mape_b1_mean": round(float(xlf_nv_db["Naive_MAPE_B1"].mean()), 4),
        "kinetopus_zero_latency_rows_pct": round(
            float((df_db[df_db["Model"] == "Kinetopus"]["Latencia_ms"] == 0.0).mean() * 100.0), 2
        ),
        "arima_zero_latency_rows_pct": round(
            float((df_db[df_db["Model"] == "ARIMA"]["Latencia_ms"] == 0.0).mean() * 100.0), 2
        ),
        "common_valid_episodes_4_models_excl_arima": len(common_no_xlf_arima),
        "common_valid_episodes_all_5_models": len(common_5_models),
        "survivorship_comparison": survivorship_table,
    }

    # 4.3 Look-Ahead, Normalization & Spline Boundary Checks
    df_btc_syn = pd.read_csv(PROJECT_ROOT / "data_sintetica" / "btc_sintetico_2000.csv")
    # Check 1: app.py global volume Z-score before [-context_window:] vs strict post-slice Z-score
    _, vol_global, _, _ = MarketLoader.prepare_quant_input(df_btc_syn.copy())
    vol_app_slice = vol_global[-500:]
    _, vol_strict_slice, _, _ = MarketLoader.prepare_quant_input(df_btc_syn.iloc[-500:].copy())
    vol_z_max_abs_diff = float(np.max(np.abs(vol_app_slice - vol_strict_slice)))

    # Check 2: MarketLoader.prepare_quant_input in-place column mutation & bfill look-ahead on leading NaNs
    df_mut = pd.DataFrame({"close": [100.0, 102.0, 105.0], "volume": [10.0, 20.0, 30.0]})
    _ = MarketLoader.prepare_quant_input(df_mut)
    mutated_caller_columns = list(df_mut.columns) == ["Close", "Volume"]

    df_lead_nan = pd.DataFrame({"Close": [np.nan, np.nan, 150.0, 155.0], "Volume": [100.0, 100.0, 100.0, 100.0]})
    _, _, p_bfilled, _ = MarketLoader.prepare_quant_input(df_lead_nan)
    bfill_leaks_future_to_t0 = bool(p_bfilled[0] == 150.0)

    # Check 3: Spline interior two-sided smoothing (causal vs full-window fit) & right-boundary derivative error
    # Compare spline derivative at t=250 when fit on [0..250] (causal right edge!) vs fit on [0..500] (interior two-sided!)
    t_500 = np.arange(500, dtype=np.float64)
    omega_test = 2.0 * np.pi / 60.0
    rng_b = np.random.default_rng(SEED)
    y_clean_500 = np.sin(omega_test * t_500)
    dy_true_500 = omega_test * np.cos(omega_test * t_500)
    d2y_true_500 = -(omega_test ** 2) * np.sin(omega_test * t_500)
    y_noisy_500 = y_clean_500 + rng_b.normal(0.0, 0.25, size=500)

    bl_full = ContinuousBlender(tolerance=0.002)
    bl_full.fit(t_500, y_noisy_500, np.array([60.0]), 0)
    _, dy_full, d2y_full = bl_full.compute_continuous(0, t_500)

    # Causal rolling right-endpoint derivatives for t_end in 200..499
    dy_causal_edge = []
    d2y_causal_edge = []
    for t_end in range(200, 500):
        bl_c = ContinuousBlender(tolerance=0.002)
        bl_c.fit(t_500[: t_end + 1], y_noisy_500[: t_end + 1], np.array([60.0]), 0)
        _, dy_c, d2y_c = bl_c.compute_continuous(0, t_500[: t_end + 1])
        dy_causal_edge.append(dy_c[-1])
        d2y_causal_edge.append(d2y_c[-1])

    dy_causal_edge_arr = np.array(dy_causal_edge, dtype=np.float64)
    d2y_causal_edge_arr = np.array(d2y_causal_edge, dtype=np.float64)
    interior_dy_mae = float(np.mean(np.abs(dy_full[200:500] - dy_true_500[200:500])))
    causal_edge_dy_mae = float(np.mean(np.abs(dy_causal_edge_arr - dy_true_500[200:500])))
    interior_d2y_mae = float(np.mean(np.abs(d2y_full[200:500] - d2y_true_500[200:500])))
    causal_edge_d2y_mae = float(np.mean(np.abs(d2y_causal_edge_arr - d2y_true_500[200:500])))

    # 4.4 `optimization_lab` Forensic Audit (from disk or git HEAD)
    optlab_audit: Dict[str, Any] = {}
    w_syn_raw, w_syn_src = read_repo_bytes(
        "optimization_lab/fitness_tuner/results/synthetic/fitness_equation_weights.csv"
    )
    w_real_raw, _ = read_repo_bytes(
        "optimization_lab/fitness_tuner/results/real/real_fitness_equation_weights.csv"
    )
    rm_mat_raw, _ = read_repo_bytes("optimization_lab/fitness_tuner/results/real/real_market_matrix.csv")
    syn_mat_raw, _ = read_repo_bytes("optimization_lab/fitness_tuner/results/synthetic/all_universes_matrix.csv")
    ft_val_real_raw, _ = read_repo_bytes("optimization_lab/fitness_tuner/results/real/validation_results.csv")
    ft_val_syn_raw, _ = read_repo_bytes(
        "optimization_lab/fitness_tuner/results/synthetic/synthetic_validation_results.csv"
    )
    pt_val_real_raw, _ = read_repo_bytes("optimization_lab/parameter_tuner/results/real/validation_results.csv")
    rmp_code_raw, _ = read_repo_bytes("optimization_lab/fitness_tuner/training/real_market_pipeline.py")
    vs_code_raw, _ = read_repo_bytes("optimization_lab/fitness_tuner/validation/validation_suite.py")
    tu_code_raw, _ = read_repo_bytes("optimization_lab/parameter_tuner/validation/tuner_utils.py")

    if all(x is not None for x in [w_syn_raw, w_real_raw, rm_mat_raw, syn_mat_raw, ft_val_real_raw, ft_val_syn_raw]):
        w_syn = pd.read_csv(io.BytesIO(w_syn_raw)).iloc[0].to_dict()
        w_real = pd.read_csv(io.BytesIO(w_real_raw)).iloc[0].to_dict()
        df_rm_mat = pd.read_csv(io.BytesIO(rm_mat_raw))
        df_syn_mat = pd.read_csv(io.BytesIO(syn_mat_raw))
        df_ft_real = pd.read_csv(io.BytesIO(ft_val_real_raw))
        df_ft_syn = pd.read_csv(io.BytesIO(ft_val_syn_raw))
        df_pt_real = pd.read_csv(io.BytesIO(pt_val_real_raw)) if pt_val_real_raw else pd.DataFrame()

        # Check 1: Kelly misnomer (`mcc_test` outside [-1, 1])
        mcc_rm = df_rm_mat["mcc_test"].values.astype(np.float64)
        mcc_sy = df_syn_mat["mcc_test"].values.astype(np.float64)

        # Check 2: `tuner_utils.py` unscaled + missing `regimes_sq` distortion vs true `FitnessLearner` scaled score
        from sklearn.preprocessing import StandardScaler

        feats = ["r2_train", "complexity", "regimes", "regimes_sq"]
        df_rm_mat["regimes_sq"] = df_rm_mat["regimes"] ** 2
        X_raw = df_rm_mat[feats].values.astype(np.float64)
        X_std = StandardScaler().fit_transform(X_raw)

        w_syn_vec = np.array([w_syn[f] for f in feats], dtype=np.float64)
        true_scaled_score = X_std @ w_syn_vec + float(w_syn["intercept"])
        # Exact `tuner_utils.compute_fitness_score` formula (unscaled, omits regimes_sq):
        buggy_tuner_utils_score = (
            float(w_syn["intercept"])
            + df_rm_mat["r2_train"].values * float(w_syn["r2_train"])
            + df_rm_mat["complexity"].values * float(w_syn["complexity"])
            + df_rm_mat["regimes"].values * float(w_syn["regimes"])
        )
        rho_scores, _ = spearmanr(true_scaled_score, buggy_tuner_utils_score)

        # Check how often top-1 selected `drift_k` per ticker agrees between buggy unscaled and true scaled score
        df_rm_mat["true_score"] = true_scaled_score
        df_rm_mat["buggy_score"] = buggy_tuner_utils_score
        agree_cnt = 0
        total_t = 0
        for _, grp in df_rm_mat.groupby("ticker"):
            k_true = grp.loc[grp["true_score"].idxmax(), "drift_k"]
            k_bug = grp.loc[grp["buggy_score"].idxmax(), "drift_k"]
            if np.isclose(k_true, k_bug):
                agree_cnt += 1
            total_t += 1

        # Check 3: Verify exact train/val leakage between `real_market_pipeline.py` and `validation_suite.py`
        rmp_txt = rmp_code_raw.decode("utf-8", errors="replace") if rmp_code_raw else ""
        vs_txt = vs_code_raw.decode("utf-8", errors="replace") if vs_code_raw else ""
        tu_txt = tu_code_raw.decode("utf-8", errors="replace") if tu_code_raw else ""
        both_tail_2000_split_1850 = (
            "df_raw.tail(2000)" in rmp_txt
            and "train_len = 1850" in rmp_txt
            and "df_raw.tail(2000)" in vs_txt
            and "train_len = 1850" in vs_txt
        )
        tuner_utils_missing_regimes_sq = "regimes_sq" not in tu_txt

        # Summary of validation CSVs vs docs/STATUS.md claims
        ft_real_summary = (
            df_ft_real.groupby("model")[["hit_ratio", "tda", "mcc_test", "mape_test"]]
            .agg({"hit_ratio": "mean", "tda": "mean", "mcc_test": "mean", "mape_test": ["mean", "median"]})
        )
        ft_syn_summary = (
            df_ft_syn.groupby("model")[["hit_ratio", "tda", "mcc_test", "mape_test"]]
            .agg({"hit_ratio": "mean", "tda": "mean", "mcc_test": "mean", "mape_test": ["mean", "median"]})
        )

        optlab_audit = {
            "artifact_source": w_syn_src,
            "learned_weights_synthetic": {k: round(float(v), 5) for k, v in w_syn.items()},
            "learned_weights_real": {k: round(float(v), 5) for k, v in w_real.items()},
            "kelly_mcc_misnomer": {
                "real_matrix_mcc_min": round(float(np.min(mcc_rm)), 4),
                "real_matrix_mcc_max": round(float(np.max(mcc_rm)), 4),
                "real_matrix_pct_outside_minus1_plus1": round(float((np.abs(mcc_rm) > 1.0).mean() * 100.0), 2),
                "synth_matrix_mcc_min": round(float(np.min(mcc_sy)), 4),
                "synth_matrix_mcc_max": round(float(np.max(mcc_sy)), 4),
                "synth_matrix_pct_outside_minus1_plus1": round(float((np.abs(mcc_sy) > 1.0).mean() * 100.0), 2),
            },
            "tuner_utils_scaling_and_regimes_sq_bug": {
                "regimes_sq_absent_in_tuner_utils_code": bool(tuner_utils_missing_regimes_sq),
                "spearman_corr_buggy_vs_true_score": round(float(rho_scores), 4),
                "top1_drift_k_agreement_across_50_tickers_pct": round(float(agree_cnt / max(total_t, 1) * 100.0), 2),
            },
            "real_meta_optimizer_oos_leakage_confirmed": bool(both_tail_2000_split_1850),
            "fitness_tuner_real_50_assets": {
                m: {
                    "mean_hit_ratio_pct": round(float(ft_real_summary.loc[m, ("hit_ratio", "mean")] * 100.0), 2),
                    "mean_tda_pp": round(float(ft_real_summary.loc[m, ("tda", "mean")] * 100.0), 2),
                    "mean_mape_pct": round(float(ft_real_summary.loc[m, ("mape_test", "mean")]), 2),
                    "median_mape_pct": round(float(ft_real_summary.loc[m, ("mape_test", "median")]), 2),
                }
                for m in ft_real_summary.index
            },
            "fitness_tuner_synthetic_100_universes": {
                m: {
                    "mean_hit_ratio_pct": round(float(ft_syn_summary.loc[m, ("hit_ratio", "mean")] * 100.0), 2),
                    "mean_tda_pp": round(float(ft_syn_summary.loc[m, ("tda", "mean")] * 100.0), 2),
                    "mean_mape_pct": round(float(ft_syn_summary.loc[m, ("mape_test", "mean")]), 2),
                    "median_mape_pct": round(float(ft_syn_summary.loc[m, ("mape_test", "median")]), 2),
                }
                for m in ft_syn_summary.index
            },
            "parameter_tuner_real_static_summary": {
                m: {
                    "mean_hit_ratio_pct": round(float(grp["hit_ratio"].mean() * 100.0), 2),
                    "has_inf_mape": bool(np.isinf(grp["mape_test"].values).any()),
                    "median_mape_pct": round(float(grp["mape_test"].median()), 2),
                }
                for m, grp in df_pt_real.groupby("model")
            } if not df_pt_real.empty else {},
        }

    return {
        "overlap_and_hac_significance": overlap_hac_audit,
        "provenance_and_survivorship": provenance_audit,
        "lookahead_and_boundary_checks": {
            "app_global_vol_z_vs_strict_window_max_diff": round(vol_z_max_abs_diff, 6),
            "market_loader_mutates_input_df_columns_inplace": bool(mutated_caller_columns),
            "market_loader_bfill_leaks_future_on_leading_nan": bool(bfill_leaks_future_to_t0),
            "spline_interior_velocity_mae": round(interior_dy_mae, 5),
            "spline_causal_right_edge_velocity_mae": round(causal_edge_dy_mae, 5),
            "spline_edge_velocity_error_inflation_x": round(causal_edge_dy_mae / max(interior_dy_mae, 1e-12), 2),
            "spline_interior_accel_mae": round(interior_d2y_mae, 5),
            "spline_causal_right_edge_accel_mae": round(causal_edge_d2y_mae, 5),
            "spline_edge_accel_error_inflation_x": round(causal_edge_d2y_mae / max(interior_d2y_mae, 1e-12), 2),
        },
        "optimization_lab_forensics": optlab_audit,
    }


# =============================================================================
# CLI RUNNER & CONSOLE SUMMARY FORMATTER
# =============================================================================

def print_executive_report(report: Dict[str, Any]) -> None:
    print("=" * 88)
    print("  KINETOPUS ENGINE — EVALUATION, TESTING & METRICS AUDIT REPORT")
    print("=" * 88)

    env = report["pillar0_environment_and_git"]
    print(
        f"\n[0] ENVIRONMENT & GIT HYGIENE | Python {env['python_version']} | "
        f"Peak Python Heap: {report['telemetry']['peak_tracemalloc_mb']:.2f} MiB | "
        f"Peak Process RSS: {report['telemetry']['peak_rss_mb']:.1f} MiB"
    )
    gwt = env["git_working_tree"]
    print(
        f"    Git Working Tree: {gwt['tracked_dirty_entries']} pre-existing tracked dirty entries "
        f"({gwt['unstaged_deleted_count']} unstaged D, {gwt['unstaged_modified_count']} M) + "
        f"{gwt['untracked_count']} untracked | "
        f"physics_backup_v1.py on disk={gwt['physics_backup_v1_on_disk']}, git_commits={gwt['physics_backup_v1_git_commits']}"
    )

    p1 = report["pillar1_testing_and_contracts"]
    print("\n[1] TESTING INFRASTRUCTURE & CBE EVALUATOR CONTRACTS")
    print(f"    Untested src/ modules ({len(p1['untested_src_modules'])}): {p1['untested_src_modules']}")
    for name, c in p1["evaluator_contracts"].items():
        print(
            f"    - {name:10s}: cols@60blk={c['cols_at_60_blocks']:3d} | "
            f"context_win={str(c['has_context_window_arg']):5s} | "
            f"short_df={c['short_series_shape']} | "
            f"1-step={c['measured_1_step_latency_ms']:8.2f} ms | "
            f"missing_meta={c['missing_metadata_cols']}"
        )
    bn = p1["bottlenecks"]
    print(
        f"    Bottlenecks: FFT ProcessPool={bn['fft_1000x2_processpool_ms']:.2f}ms vs "
        f"InProcess={bn['fft_1000x2_inprocess_ms']:.4f}ms ({bn['fft_processpool_slowdown_x']}x slower) | "
        f"MC 150x1000={bn['mc_150x1000_extract_equations_ms']:.1f}ms vs PureNumPy={bn['mc_150x1000_pure_numpy_rollout_ms']:.2f}ms"
    )
    print(f"    Bugs reproduced: {p1['reproduced_bugs']}")

    p2 = report["pillar2_insample_coupling"]
    print("\n[2] IN-SAMPLE FUNCTION-TO-PRICE COUPLING AUDIT (WHY SINDy R2 FAILS)")
    print(f"    toy_model_validation.py imports engine classes: {p2['toy_model_validation_script_uses_engine_classes']}")
    for tm in p2["toy_models_audit"]:
        cm = tm["classical_mode"]
        print(
            f"    - {tm['file']:26s} [Classic]: SINDy_R2={cm['sindy_r2_reported']:+7.4f} "
            f"(dr={cm['r2_dr_only']:+7.4f}, dV={cm['r2_dv_only']:+7.4f}) | "
            f"TrajR2_Undamped={cm['traj_r2_undamped']:+8.4f} vs Damped(0.99)={cm['traj_r2_damped']:+9.4f}"
        )
    rw = p2["random_walk_illusion_30_seeds"]
    print(
        f"    Pure Random Walk Illusion (30 seeds): mean SINDy_R2={rw['mean_sindy_r2_reported']:.4f} "
        f"(max={rw['max_sindy_r2_reported']:.4f}, dr={rw['mean_r2_dr_only']:.4f}, dV={rw['mean_r2_dv_only']:.4f}) | "
        f"0-interior-knots={rw['zero_interior_knots_pct']:.1f}% | s/TSS={rw['mean_s_over_tss_ratio']:.1f}x | "
        f"th=0.0001={rw['min_threshold_0001_selected_pct']:.1f}%"
    )
    print("    Candidate Coupling Metrics Discrimination (True ODE vs Random Walk Illusion):")
    for m_name, d_vals in p2["candidate_metrics_discrimination_true_vs_rw"].items():
        corr_info = p2["rolling_78_windows_btc_sintetico"]["correlations_vs_visual_and_oos"].get(m_name, {})
        print(
            f"      * {m_name:26s}: AUROC={d_vals['auroc']:.4f} | Cohen_d={d_vals['cohens_d']:+6.2f} | "
            f"Spearman_vs_Visual={corr_info.get('spearman_vs_insample_price_accuracy', float('nan')):+7.4f} | "
            f"Spearman_vs_OOS_B1={corr_info.get('spearman_vs_oos_b1_accuracy', float('nan')):+7.4f}"
        )

    p3 = report["pillar3_oos_predictive_metrics"]
    print("\n[3] OUT-OF-SAMPLE PREDICTIVE METRICS AUDIT (unified_benchmark_db.csv)")
    print(f"    Sign Reconstructor Self-Test Accuracy: {p3['sign_reconstructor_self_test']}")
    for hz in ["B1", "B10", "B30", "B60"]:
        print(f"    --- Horizon {hz} ---")
        for m_name, md in p3["horizon_directional_audit"][hz].items():
            print(
                f"      {m_name:20s}: CumHit={md['cumhit_pct']:6.2f}% (Aligned={md['aligned_cumhit_pct']:6.2f}%) | "
                f"Skill_vs_MatchedLong={md['skill_vs_matched_long_pp']:+6.2f}pp | "
                f"Long%={md['long_pred_pct']:6.2f}% | True_MCC={md['true_mcc']:+7.4f} | "
                f"BalAcc={md['balanced_acc_pct']:5.2f}% | Profit={str(md['mean_profit_pct']):>6s}%"
            )
    mc_cal = p3["monte_carlo_cone_calibration"]
    print(f"    Monte Carlo Cone Calibration ({mc_cal['total_windows']} OOS windows): {mc_cal['horizons']}")

    p4 = report["pillar4_walkforward_and_optlab"]
    print("\n[4] WALK-FORWARD OVERLAP, PROVENANCE, LOOK-AHEAD & OPTIMIZATION_LAB")
    for hz, ov in p4["overlap_and_hac_significance"].items():
        print(
            f"    {hz}: overlap={ov['overlap_pct']:5.1f}% | N={ov['n_nominal']} -> N_eff={ov['n_effective']:5.1f} "
            f"(VIF={ov['hac_vif']:.2f}x) | z_iid={ov['z_iid_vs_50']:+5.2f} (p={ov['p_iid_1sided']:.4f}) -> "
            f"z_HAC={ov['z_hac_vs_50']:+5.2f} (p={ov['p_hac_1sided']:.4f}) | DM_vs_AlwaysLong={ov['dm_hac_vs_always_long']:+5.2f}"
        )
    la = p4["lookahead_and_boundary_checks"]
    print(
        f"    Boundary Inflation: Spline velocity MAE edge/interior = {la['spline_edge_velocity_error_inflation_x']}x | "
        f"accel MAE edge/interior = {la['spline_edge_accel_error_inflation_x']}x"
    )
    ol = p4["optimization_lab_forensics"]
    if ol:
        print(
            f"    Optimization Lab: Real OOS Leakage={ol['real_meta_optimizer_oos_leakage_confirmed']} | "
            f"tuner_utils Spearman vs True={ol['tuner_utils_scaling_and_regimes_sq_bug']['spearman_corr_buggy_vs_true_score']} | "
            f"Top-1 k agreement={ol['tuner_utils_scaling_and_regimes_sq_bug']['top1_drift_k_agreement_across_50_tickers_pct']}%"
        )
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit KineTopus Evaluation & Testing System")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write full JSON audit report")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    tracemalloc.start()
    t_start = time.perf_counter()

    p0 = audit_environment_and_git()
    p1 = audit_pillar1_testing_and_contracts()
    p2 = audit_pillar2_coupling()
    p3 = audit_pillar3_oos_metrics()
    p4 = audit_pillar4_walkforward_and_optlab(p3)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed_s = time.perf_counter() - t_start

    full_report = {
        "telemetry": {
            "total_runtime_seconds": round(float(elapsed_s), 2),
            "peak_tracemalloc_mb": round(float(peak_bytes) / (1024.0 * 1024.0), 2),
            "peak_rss_mb": round(get_process_rss_mb(), 2),
            "seed": SEED,
        },
        "pillar0_environment_and_git": p0,
        "pillar1_testing_and_contracts": p1,
        "pillar2_insample_coupling": p2,
        "pillar3_oos_predictive_metrics": p3,
        "pillar4_walkforward_and_optlab": p4,
    }

    print_executive_report(full_report)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[OK] Full JSON audit telemetry saved to: {out_path}")


if __name__ == "__main__":
    main()
