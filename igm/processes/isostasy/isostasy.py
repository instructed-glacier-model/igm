import math
from typing import Optional, Tuple

import tensorflow as tf
from omegaconf import DictConfig

from .utils import (
    Isostasy,
    get_rigidity,
    get_viscosity,
    get_viscosity_scaling,
    get_wavenumbers,
    apply_boundary_conditions,
    get_distortion_factor,
)
from .viscous.src import ELVA, LV_ELVA
from .elastic.src import get_elastic_green, get_elastic_bed_displacement


def initialize(cfg: DictConfig, state) -> None:
    """IGM's initialisation: builds state.isostasy from the config and the grid, and, unless an input
    module has provided them, zero state.viscous_displacement, state.elastic_displacement and their
    sum state.bed_displacement, all (ny, nx) like state.thk, and the time of the last step. A
    state.lithosphere_thickness (m) or state.viscosity (Pa s) field replaces the config's value. With
    projection.correct_distortion, the distortion factor K is state.distortion_factor when the input
    provides it, otherwise that of a polar stereographic projection of state.x and state.y.

    Parameters
    ----------
    cfg : DictConfig
        IGM's config, with processes.isostasy and processes.time.start.
    state : IGM state
        With thk and dx.
    """

    # Created only when an input module (a restart, a NetCDF file) has not already provided them
    if not hasattr(state, "last_time_isostasy"):
        state.last_time_isostasy = float(cfg.processes.time.start)

    projection = cfg.processes.isostasy.projection
    K = None
    if projection.correct_distortion:
        K = getattr(state, "distortion_factor", None)
        if K is None:
            K = get_distortion_factor(state.x, state.y, projection.true_scale_latitude)

    ny, nx = state.thk.shape
    state.isostasy = get_isostasy(
        cfg.processes.isostasy,
        ny,
        nx,
        float(state.dx),
        lithosphere_thickness=getattr(state, "lithosphere_thickness", None),
        viscosity=getattr(state, "viscosity", None),
        distortion_factor=K,
    )

    for name in ("viscous_displacement", "elastic_displacement", "bed_displacement"):
        if not hasattr(state, name):
            setattr(state, name, tf.zeros_like(state.thk))


def get_isostasy(
    cfg: DictConfig,
    ny: int,
    nx: int,
    dx: float,
    lithosphere_thickness: Optional[tf.Tensor] = None,
    viscosity: Optional[tf.Tensor] = None,
    distortion_factor: Optional[tf.Tensor] = None,
) -> Isostasy:
    """The Isostasy of a grid: the parameters of the method's block of the config and the fields
    precomputed for the grid, the wavenumbers and beta on the FFT grid, the channels' factor, the
    rigidity and viscosity fields, and the FFT of the elastic Green's function kernel.

    Parameters
    ----------
    cfg : DictConfig
        The isostasy section of the config (user/conf/processes/isostasy.yaml): method, gravity,
        ice_density, elastic, and the method's block, ELVA or LV-ELVA.
    ny, nx : int
        The physical grid.
    dx : float
        Grid spacing in m.
    lithosphere_thickness : tf.Tensor, optional
        A laterally variable T in m, (ny, nx), replacing the block's uniform value.
    viscosity : tf.Tensor, optional
        A laterally variable eta in Pa s, (ny, nx), replacing the block's uniform value.
    distortion_factor : tf.Tensor, optional
        K, the projection's distortion factor, (ny, nx); 1 everywhere (a flat domain) by default.

    Returns
    -------
    Isostasy

    Raises
    ------
    ValueError
        For a method other than ELVA or LV-ELVA, or a time stepping other than euler or rk4.
    """

    method = cfg.method.upper()
    if method not in ("ELVA", "LV-ELVA"):
        raise ValueError(f"Unknown isostasy method: {cfg.method}. Use 'ELVA' or 'LV-ELVA'.")
    params = cfg[method]
    time_stepping = params.get("time_stepping", "euler").lower()
    if time_stepping not in ("euler", "rk4"):
        raise ValueError(f"Unknown time stepping: {time_stepping}. Use 'euler' or 'rk4'.")

    # The FFT domain is the doubled one (Z = 2 at least, for numerical accuracy), padded up to the
    # next power of two, where the FFTs are fastest
    N_y = 2 ** math.ceil(math.log2(2 * ny))
    N_x = 2 ** math.ceil(math.log2(2 * nx))
    P, Q = tf.meshgrid(get_wavenumbers(N_x, dx), get_wavenumbers(N_y, dx))  # (N_y, N_x)

    D, D_full = get_rigidity(params, ny, nx, N_y, N_x, lithosphere_thickness)
    η = get_viscosity(params, ny, nx, viscosity)
    κ = (P**2 + Q**2) ** (1 / 2)
    green = get_elastic_green(ny, nx, dx, cfg.elastic.quadrature_points)

    return Isostasy(
        method=method,
        time_stepping=time_stepping,
        gravity=float(cfg.gravity),
        ice_density=float(cfg.ice_density),
        mantle_density=float(params.mantle.density),
        lithosphere_density=float(params.flexural_rigidity.density),
        poisson_ratio=float(params.flexural_rigidity.poisson_ratio),
        viscosity=float(tf.reduce_mean(η)),
        dx=float(dx),
        N_y=N_y,
        N_x=N_x,
        kappa=κ,
        scaling=get_viscosity_scaling(params, κ, η),
        beta=params.half_space.density * cfg.gravity + D_full * (P**2 + Q**2) ** 2,
        D=D,
        eta=η,
        K=tf.ones((ny, nx), tf.float32) if distortion_factor is None else tf.cast(distortion_factor, tf.float32),
        # r = 0 moved to index 0, so that on the kernel's grid (2 ny - 1, 2 nx - 1) the circular
        # convolution is the linear one: every offset between two nodes has its own entry
        elastic_green_fft=tf.signal.fft2d(tf.cast(tf.signal.ifftshift(green), tf.complex128)),
    )


@tf.function(jit_compile=True)
def get_bed_displacements(
    isostasy_dict: Isostasy, thk: tf.Tensor, u: tf.Tensor, dt: tf.Tensor
) -> Tuple[tf.Tensor, tf.Tensor]:
    """One isostasy step: the elastic displacement of the ice (Swierczek-Jereczek et al. 2024, eq. 7),
    then the viscous displacement advanced under both by the configured method, ELVA (Bueler et al.
    2007, eq. 11) or LV-ELVA (Swierczek-Jereczek et al. 2024, eq. 14), after the corner condition of
    their eq. 15. XLA takes the step from 9.6 to 7.4 ms (ELVA) and 11.6 to 6.7 ms (LV-ELVA, Euler)
    on 1024 x 1024 cells on an RTX 4090.

    Parameters
    ----------
    isostasy_dict : Isostasy
    thk : tf.Tensor
        Ice thickness in m, (ny, nx).
    u : tf.Tensor
        Viscous bed displacement in m, (ny, nx), float32.
    dt : tf.Tensor
        The step in years, a float32 scalar.

    Returns
    -------
    u : tf.Tensor
        The viscous displacement after the step, (ny, nx), float32.
    u_e : tf.Tensor
        The elastic displacement, (ny, nx), float32.
    """

    u_e = get_elastic_bed_displacement(isostasy_dict, thk)
    u = apply_boundary_conditions(u)
    if isostasy_dict.method == "ELVA":
        u = ELVA(isostasy_dict, thk, u, u_e, dt)
    else:
        u = LV_ELVA(isostasy_dict, thk, u, u_e, dt)

    return u, u_e


def update(cfg: DictConfig, state) -> None:
    """IGM's update: every processes.isostasy.frequency years, one step of the elapsed time; the bed
    displacement is the sum of the viscous and elastic ones, state.topg moves by its change and
    state.usurf follows it.

    Parameters
    ----------
    cfg : DictConfig
        IGM's config, with processes.isostasy.frequency.
    state : IGM state
        With t, thk, topg, isostasy, viscous_displacement, elastic_displacement, bed_displacement
        and last_time_isostasy.
    """

    Δt = state.t - state.last_time_isostasy

    if Δt >= cfg.processes.isostasy.frequency:  # years

        u, u_e = get_bed_displacements(
            state.isostasy, state.thk, state.viscous_displacement, tf.cast(Δt, tf.float32)
        )

        state.viscous_displacement = u
        state.elastic_displacement = u_e
        # topg may be a tf.Variable or, after another process (erosion, avalanche), a tensor
        state.topg = state.topg + (u + u_e - state.bed_displacement)
        state.bed_displacement = u + u_e
        state.usurf = state.topg + state.thk  # the surface follows the bed, as in glerosion

        state.last_time_isostasy = state.t.numpy()


def finalize(cfg: DictConfig, state) -> None:
    """Nothing to close: the displacements are IGM state variables."""
