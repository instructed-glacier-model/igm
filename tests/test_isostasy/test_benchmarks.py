#!/usr/bin/env python3

# Copyright (C) 2021-2026 IGM authors
# Published under the GNU GPL (Version 3), check at the LICENSE file

"""Isostasy under a 1000 m ice disc through igm_run, against the analytical disc solution of
Bueler et al. (2007).

The inputs are generated here, no data file: the disc (`disc`), and for the laterally variable
cases a lithosphere thickness and a viscosity that vary as a Gaussian bump about the disc centre
(`gaussian`, `Field`). Cases:

    elva_256     ELVA on 256 x 256 cells, 6000 km wide, compared with the analytical solution
    elva_200     ELVA on 200 x 200 cells, idem
    lv_uniform   LV-ELVA with uniform fields T = 88 km, eta = 1e21 Pa s at Bueler's constants, idem
    lv_*         LV-ELVA, the cases (a)-(d) of Swierczek-Jereczek et al. (2024): run only (slow)

Each case is igm_run in its own process, launched from this folder (its experiments), on the GPU
the environment gives (CUDA_VISIBLE_DEVICES) or the CPU. The comparison is along the cross-section
through the disc centre, at 1 to 50 kyr: max |u - u_a| / max |u_a| within 3 %."""

import os
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

import igm
import netCDF4 as nc
import numpy as np
import pytest
from omegaconf import OmegaConf

from igm.processes.isostasy.utils import get_flexural_rigidity

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from analytical import viscdisc_finite  # noqa: E402

CONF = OmegaConf.load(Path(igm.__file__).parent / "conf" / "processes" / "isostasy.yaml").isostasy


@dataclass(frozen=True)
class Disc:
    H_0: float = 1000.0  # m
    R_0: float = 1000e3  # m
    sigma: float = 750e3  # m, width of the Gaussian bump of the laterally variable fields
    times_kyr: tuple = (0, 1, 2, 3, 4, 5, 10, 25, 35, 40, 50)
    tolerance: float = 0.03


@dataclass(frozen=True)
class Grid:
    cells: int
    width: float  # m


class Profile(Enum):
    LINEAR = "linear"
    EXPONENTIAL = "exponential"


@dataclass(frozen=True)
class Field:
    """A field going from `background` far away to `centre` at the disc centre along the bump G."""

    background: float
    centre: float
    profile: Profile = Profile.LINEAR

    def on(self, G: np.ndarray) -> np.ndarray:
        if self.profile is Profile.EXPONENTIAL:
            return self.background * (self.centre / self.background) ** G
        return self.background + (self.centre - self.background) * G


@dataclass(frozen=True)
class Case:
    name: str
    label: str
    grid: Grid
    experiment: str
    T: Optional[Field] = None
    eta: Optional[Field] = None
    overrides: tuple = ()


DISC = Disc()
WIDE = Grid(256, 6000e3)
WIDE_200 = Grid(200, 6000e3)
NARROW = Grid(128, 6000e3)
# Bueler's constants in the LV-ELVA block, for the analytical solution (its defaults are FastIsostasy's)
BUELER_CONSTANTS = tuple(f"processes.isostasy.LV-ELVA.{key}" for key in (
    "flexural_rigidity.poisson_ratio=0.5", "flexural_rigidity.density=0", "half_space.density=3300",
    "half_space.effective_viscosity_scaling=false", "mantle.density=3300"))

ELVA_256 = Case("elva_256", "ELVA, 256 x 256", WIDE, "isostasy_elva")
ELVA_200 = Case("elva_200", "ELVA, 200 x 200", WIDE_200, "isostasy_elva")
LV_UNIFORM = Case("lv_uniform", "LV-ELVA, uniform T = 88 km, eta = 1e21 Pa s", WIDE, "isostasy_lv_elva",
                  T=Field(88e3, 88e3), eta=Field(1e21, 1e21), overrides=BUELER_CONSTANTS)
LV_CASES = (
    Case("lv_T50", "(a) T from 150 down to 50 km", NARROW, "isostasy_lv_elva", T=Field(150e3, 50e3), eta=Field(1e21, 1e21)),
    Case("lv_T250", "(b) T from 150 up to 250 km", NARROW, "isostasy_lv_elva", T=Field(150e3, 250e3), eta=Field(1e21, 1e21)),
    Case("lv_eta1e20", "(c) eta from 1e21 down to 1e20 Pa s", NARROW, "isostasy_lv_elva", T=Field(150e3, 150e3),
         eta=Field(1e21, 1e20, Profile.EXPONENTIAL),
         overrides=("processes.time.step_max=2.0", "processes.isostasy.frequency=2")),
    Case("lv_eta1e22", "(d) eta from 1e21 up to 1e22 Pa s", NARROW, "isostasy_lv_elva", T=Field(150e3, 150e3),
         eta=Field(1e21, 1e22, Profile.EXPONENTIAL)),
)


# ─── generated inputs ─────────────────────────────────────────────────────────────────────────────


def disc(grid: Grid, H_0: float = DISC.H_0, R_0: float = DISC.R_0):
    """x, y (from 0) and the thickness of a disc of height H_0 and radius R_0 centred on the middle node."""
    x = grid.width * np.arange(grid.cells) / (grid.cells - 1)
    X, Y = np.meshgrid(x - x[grid.cells // 2], x - x[grid.cells // 2])
    return x, x.copy(), np.where(np.hypot(X, Y) <= R_0, H_0, 0.0)


def gaussian(x: np.ndarray, y: np.ndarray, sigma: float = DISC.sigma) -> np.ndarray:
    """A Gaussian bump of width sigma: 1 at the grid centre, 0 far away."""
    X, Y = np.meshgrid(x - x.mean(), y - y.mean())
    return np.exp(-(X**2 + Y**2) / (2 * sigma**2))


def write_input(path: Path, case: Case) -> None:
    x, y, thk = disc(case.grid)
    fields = {"topg": np.zeros_like(thk), "thk": thk}
    G = gaussian(x, y)
    for name, field in (("lithosphere_thickness", case.T), ("viscosity", case.eta)):
        if field is not None:
            fields[name] = field.on(G)
    with nc.Dataset(path, "w") as out:
        out.createDimension("y", len(y))
        out.createDimension("x", len(x))
        out.createVariable("x", "f8", ("x",))[:] = x
        out.createVariable("y", "f8", ("y",))[:] = y
        for name, value in fields.items():
            out.createVariable(name, "f8", ("y", "x"))[:] = value


# ─── running and comparing ────────────────────────────────────────────────────────────────────────


def run(case: Case, runs: Path) -> Path:
    """igm_run of the case in its own process, launched from this folder into runs/<case>; its output."""
    folder = runs / case.name
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "input.nc"
    write_input(source, case)
    igm_run = Path(sys.executable).parent / "igm_run"  # the installed entry point, as a user runs it
    command = [str(igm_run), f"+experiment={case.experiment}", f"hydra.run.dir={folder}",
               f"inputs.load_ncdf.input_file={source}", *case.overrides]
    result = subprocess.run(command, cwd=HERE, capture_output=True, text=True, env=os.environ)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command[1:])} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    return folder / "isostasy.nc"


def cross_section(path: Path, variable: str = "viscous_displacement"):
    """r and the variable along the row through the disc centre at each of DISC.times_kyr."""
    with nc.Dataset(path) as d:
        x, y, t = np.asarray(d["x"][:]), np.asarray(d["y"][:]), np.asarray(d["time"][:])
        tau = (t - t[0]) / 1e3
        frames = [int(np.argmin(abs(tau - tau_k))) for tau_k in DISC.times_kyr]
        assert np.allclose(tau[frames], DISC.times_kyr), f"{path} has no frame at some of {DISC.times_kyr} kyr"
        H = np.asarray(d["thk"][0], float)
        j = int(np.argmin(abs(y - (H.sum(axis=1) * y).sum() / H.sum())))
        i = int(np.argmin(abs(x - (H.sum(axis=0) * x).sum() / H.sum())))
        u = np.asarray(d[variable][frames, j, :])
    return abs(x - x[i]), dict(zip(DISC.times_kyr, u))


@lru_cache(maxsize=None)
def _analytical(tau_kyr, r, H_0):
    p = CONF.ELVA
    if tau_kyr == 0:
        return np.zeros(len(r))
    D = get_flexural_rigidity(p.flexural_rigidity.lithosphere_thickness, p.flexural_rigidity.poisson_ratio,
                              p.flexural_rigidity.youngs_modulus)
    pts = np.concatenate([10 ** np.arange(-3, -10.05, -0.05), [1e-14]])
    return viscdisc_finite(H_0, DISC.R_0, np.asarray(r), 1e3 * tau_kyr, g=CONF.gravity, ρ_i=CONF.ice_density,
                           ρ_m=p.half_space.density, η=p.half_space.viscosity, D=D, pts=pts)


def analytical(tau_kyr: float, r: np.ndarray, H_0: float = DISC.H_0) -> np.ndarray:
    """Bueler et al. (2007) disc displacement at the ELVA block's uniform T and eta."""
    return _analytical(tau_kyr, tuple(np.round(r, 3)), H_0)


def errors(case: Case, runs: Path) -> dict:
    """max |u - u_a| / max |u_a| along the cross-section, at each time after 0."""
    r, u = cross_section(run(case, runs))
    return {tau: float(np.max(abs(u[tau] - analytical(tau, r))) / np.max(abs(analytical(tau, r))))
            for tau in DISC.times_kyr[1:]}


def report(case: Case, runs: Path) -> float:
    e = errors(case, runs)
    worst = max(e.values())
    print(f"{case.label:<44} worst {worst:.4f}  " + " ".join(f"{tau}:{v:.3f}" for tau, v in e.items()))
    return worst


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("isostasy_benchmarks")


@pytest.mark.parametrize("case", (ELVA_256, ELVA_200), ids=lambda c: c.name)
def test_elva_against_the_analytical_disc(case, runs):
    assert report(case, runs) <= DISC.tolerance


def test_lv_elva_with_uniform_fields_against_the_analytical_disc(runs):
    assert report(LV_UNIFORM, runs) <= DISC.tolerance


@pytest.mark.slow
@pytest.mark.parametrize("case", LV_CASES, ids=lambda c: c.name)
def test_lv_elva_laterally_variable_cases_run(case, runs):
    r, u = cross_section(run(case, runs))
    assert np.isfinite(u[50]).all() and u[50].min() < 0.0
