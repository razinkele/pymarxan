"""Shared PuLP MIP backend factory.

Extracted from ``mip_solver.py`` (Phase 21) so multiple subpackages — the
core MIP solver, the zone MIP solver, and the river barrier MIP — build their
PuLP solver instance the same way without importing each other's privates.

PuLP supports several solver backends; pymarxan exposes three by name
(cbc, highs, gurobi) plus ``"auto"``. CBC ships with PuLP from PyPI;
conda-forge's pulp relies on the ``coin-or-cbc`` binary instead, which
``_cbc_solver`` locates even when it is off ``PATH``.
HiGHS is opt-in via a pip-installable binary (or system PATH). Gurobi requires
``gurobipy`` (the ``pymarxan[gurobi]`` extra).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pulp

_MIP_BACKEND_NAMES = ("auto", "cbc", "highs", "gurobi")


def _env_cbc_path() -> str | None:
    """Locate a ``cbc`` binary outside PuLP's bundled solverdir.

    conda-forge's noarch ``pulp`` ships without a bundled CBC; the binary
    comes from ``coin-or-cbc`` at ``<sys.prefix>/bin/cbc``. That directory
    is not on ``PATH`` when a server launches the env's python directly
    (e.g. shiny-server), so check ``PATH`` first, then the env prefix.
    """
    found = shutil.which("cbc")
    if found:
        return found
    prefix = Path(sys.prefix)
    for candidate in (prefix / "bin" / "cbc", prefix / "Library" / "bin" / "cbc.exe"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _cbc_solver(**kwargs):
    """PuLP's bundled CBC when present, else ``COIN_CMD`` on the env's cbc.

    Falls back to ``PULP_CBC_CMD`` (which fails at solve time with PuLP's
    own message) when no binary exists anywhere.
    """
    bundled = pulp.PULP_CBC_CMD(**kwargs)
    try:
        if bundled.available():
            return bundled
    except Exception:
        pass
    path = _env_cbc_path()
    if path is not None:
        return pulp.COIN_CMD(path=path, **kwargs)
    return bundled


def _available_backends() -> dict[str, bool]:
    """Detect which MIP backends can actually run a solve right now.

    Returns ``{backend_name: bool}``. CBC is True when PuLP bundles it
    or a ``cbc`` binary is on ``PATH`` or in the env prefix;
    HiGHS / Gurobi True iff the respective binary or Python package is
    discoverable. Callers use this to surface 'why-not' status in the UI
    or pick the best backend under ``"auto"``.
    """
    result: dict[str, bool] = {}
    try:
        result["cbc"] = bool(_cbc_solver(msg=False).available())
    except Exception:
        result["cbc"] = False
    try:
        result["highs"] = bool(pulp.HiGHS_CMD(msg=False).available())
    except Exception:
        result["highs"] = False
    try:
        result["gurobi"] = bool(pulp.GUROBI_CMD(msg=False).available())
    except Exception:
        result["gurobi"] = False
    return result


def _make_pulp_solver(
    backend: str,
    *,
    time_limit: int,
    gap: float,
    verbose: bool,
):
    """Construct the PuLP solver instance for a given backend name.

    Parameters
    ----------
    backend
        One of ``"auto"`` (pick the fastest available — HiGHS > CBC),
        ``"cbc"``, ``"highs"``, ``"gurobi"``.
    time_limit, gap, verbose
        Forwarded as ``timeLimit`` / ``gapRel`` / ``msg`` kwargs.

    Returns
    -------
    pulp.LpSolver_CMD
        A PuLP solver instance ready to be passed to ``model.solve(...)``.

    Raises
    ------
    ValueError
        For unknown backend names. Use ``_available_backends()`` for the
        runtime availability check.
    """
    if backend not in _MIP_BACKEND_NAMES:
        raise ValueError(
            f"mip_backend must be one of {_MIP_BACKEND_NAMES}, got "
            f"{backend!r}."
        )
    if backend == "auto":
        # Prefer HiGHS when available (5-50× faster than CBC on large MIPs
        # per Phase 21 design rationale). Fall back to CBC, which ships
        # with PuLP and is therefore always present. We skip the CBC
        # availability probe to avoid an extra PULP_CBC_CMD construction
        # under "auto" — keeps call patterns clean for tests that mock the
        # CBC backend.
        try:
            highs_ok = bool(pulp.HiGHS_CMD(msg=False).available())
        except Exception:
            highs_ok = False
        backend = "highs" if highs_ok else "cbc"

    kwargs = {"msg": int(verbose), "timeLimit": time_limit, "gapRel": gap}
    if backend == "cbc":
        return _cbc_solver(**kwargs)
    if backend == "highs":
        return pulp.HiGHS_CMD(**kwargs)
    if backend == "gurobi":
        return pulp.GUROBI_CMD(**kwargs)
    # Unreachable: _MIP_BACKEND_NAMES is exhaustive.
    raise AssertionError(f"unreachable backend branch: {backend!r}")
