from typing import Dict, Optional, Tuple

import tensorflow as tf
from omegaconf import DictConfig

from .grid import reflect_pad


class Isostasy(tf.experimental.ExtensionType):
    """What the isostasy step needs beyond the ice thickness and the displacements, read once from
    IGM's state and config so that the step can be a graph function.

    Attributes
    ----------
    method : str
        "ELVA" (Bueler et al. 2007) or "LV-ELVA" (Swierczek-Jereczek et al. 2024, FastIsostasy),
        the viscous method.
    time_stepping : str
        "euler" or "rk4", the explicit time stepping of LV-ELVA.
    gravity, ice_density, mantle_density, lithosphere_density, poisson_ratio, viscosity : float
        g in m s^-2, rho_i, rho_m and rho_l in kg m^-3, nu of the lithosphere, the mean half-space
        viscosity in Pa s (what ELVA uses).
    dx : float
        Grid spacing in m.
    N_y, N_x : int
        Shape of the zero-padded FFT grid.
    kappa, scaling, beta : tf.Tensor
        On the FFT grid (N_y, N_x), float32: the wavenumber |k| in m^-1, the channels' factor R(k)
        on the viscosity, and beta = rho_m g + D k^4 in Pa m^-1.
    D, eta : tf.Tensor
        On the physical grid (ny, nx), float32: the flexural rigidity in N m and the viscosity in
        Pa s, both laterally variable.
    K : tf.Tensor
        On the physical grid (ny, nx), float32: the projection's distortion factor, the true length
        of a cell side over its projected length (1 on a flat domain).
    elastic_green_fft : tf.Tensor
        The FFT, complex128, of the elastic Green's function kernel on its grid (2 ny - 1, 2 nx - 1),
        r = 0 at index 0.
    """

    method: str
    time_stepping: str
    gravity: float
    ice_density: float
    mantle_density: float
    lithosphere_density: float
    poisson_ratio: float
    viscosity: float
    dx: float
    N_y: int
    N_x: int
    kappa: tf.Tensor
    scaling: tf.Tensor
    beta: tf.Tensor
    D: tf.Tensor
    eta: tf.Tensor
    K: tf.Tensor
    elastic_green_fft: tf.Tensor


def years2seconds(years: float) -> float:
    """Years to seconds, at 365.2422 days.

    Parameters
    ----------
    years : float or tf.Tensor

    Returns
    -------
    float or tf.Tensor
        The same in seconds.
    """
    return years * 3.1556926e7


def get_ice_force_load(ice_thickness: tf.Tensor, ice_density: float, g: float = 9.81) -> tf.Tensor:
    """The ice overburden pressure on the bed, sigma_zz = -rho_i g H, negative downwards.

    Parameters
    ----------
    ice_thickness : tf.Tensor
        H in m, (ny, nx).
    ice_density : float
        rho_i in kg m^-3.
    g : float
        In m s^-2.

    Returns
    -------
    tf.Tensor
        sigma_zz in Pa, (ny, nx).
    """
    return -1 * g * ice_density * ice_thickness


def get_load(isostasy_dict: Isostasy, thk: tf.Tensor, u_e: tf.Tensor) -> tf.Tensor:
    """The load the mantle feels: the ice overburden and, with a lithosphere density, the hydrostatic
    force of the elastically displaced lithosphere, which the 3D models count as displaced mantle
    (Swierczek-Jereczek et al. 2024, eq. 8: sigma_zz - g rho_l u_e). A lithosphere density of 0 is
    Bueler et al. (2007), whose analytical solution has no such term.

    Parameters
    ----------
    isostasy_dict : Isostasy
        For ice_density, gravity and lithosphere_density.
    thk : tf.Tensor
        Ice thickness in m, (ny, nx).
    u_e : tf.Tensor
        Elastic bed displacement in m, (ny, nx), negative under the ice.

    Returns
    -------
    tf.Tensor
        The load in Pa, (ny, nx), negative downwards.
    """
    return get_ice_force_load(thk, isostasy_dict.ice_density, isostasy_dict.gravity) - isostasy_dict.gravity * isostasy_dict.lithosphere_density * u_e


def get_green_function_values() -> Dict[str, tf.Tensor]:
    """Farrell's (1972, Table A3, 10.1029/RG010i003p00761) elastic Green's function for the vertical
    displacement under a point load on a Gutenberg-Bullen A Earth, the values FastIsostasy uses.

    Returns
    -------
    dict of str to tf.Tensor
        "rm", the 42 distances in m, and "G", the function there, such that G(r) / (r 1e12) is the
        displacement in m per kg of load (Swierczek-Jereczek et al. 2024, eq. 7).
    """

    Ge = tf.constant(
        [
            -33.6488,
            -33.64,
            -33.56,
            -32.75,
            -31.86,
            -30.98,
            -30.12,
            -28.44,
            -26.87,
            -25.41,
            -21.8,
            -20.02,
            -18.36,
            -17.18,
            -15.71,
            -14.91,
            -14.41,
            -13.69,
            -13.01,
            -12.31,
            -10.95,
            -9.757,
            -8.519,
            -7.533,
            -6.131,
            -5.237,
            -4.66,
            -4.272,
            -3.999,
            -3.798,
            -3.64,
            -3.392,
            -2.999,
            -2.619,
            -2.103,
            -1.53,
            -0.292,
            0.848,
            1.676,
            2.083,
            2.057,
            1.643,
        ]
    )

    rm = tf.constant(
        [
            0.0000e00,
            1.1000e01,
            1.1100e02,
            1.1120e03,
            2.2240e03,
            3.3360e03,
            4.4480e03,
            6.6720e03,
            8.8960e03,
            1.1120e04,
            1.7790e04,
            2.2240e04,
            2.7800e04,
            3.3360e04,
            4.4480e04,
            5.5600e04,
            6.6720e04,
            8.8960e04,
            1.1120e05,
            1.3340e05,
            1.7790e05,
            2.2240e05,
            2.7800e05,
            3.3360e05,
            4.4480e05,
            5.5600e05,
            6.6720e05,
            7.7840e05,
            8.8960e05,
            1.0010e06,
            1.1120e06,
            1.3340e06,
            1.7790e06,
            2.2240e06,
            2.7800e06,
            3.3360e06,
            4.4480e06,
            5.5600e06,
            6.6720e06,
            7.7840e06,
            8.8960e06,
            1.0008e07,
        ]
    )

    return {"rm": rm, "G": Ge}


def get_flexural_rigidity(thickness, poisson_ratio: float = 0.5, youngs_modulus: float = 6.6e10):
    """The flexural rigidity of the lithosphere as a thin elastic plate, D = E T^3 / (12 (1 - nu^2))
    (Lingle and Clark 1985; Swierczek-Jereczek et al. 2024, below their eq. 12).

    Parameters
    ----------
    thickness : float or tf.Tensor or np.ndarray
        T in m, a scalar or a field.
    poisson_ratio : float
        nu.
    youngs_modulus : float
        E in Pa.

    Returns
    -------
    float or tf.Tensor or np.ndarray
        D in N m, the shape of thickness.
    """

    T = thickness
    v = poisson_ratio
    E = youngs_modulus

    return (E * T**3) / (12 * (1 - v**2))


def get_rigidity(
    cfg: DictConfig, ny: int, nx: int, N_y: int, N_x: int, lithosphere_thickness: Optional[tf.Tensor] = None
) -> Tuple[tf.Tensor, tf.Tensor]:
    """The flexural rigidity on the physical grid and, reflected, on the padded FFT grid, the latter
    for the Beuler method's beta = rho_m g + D kappa^4.

    Parameters
    ----------
    cfg : DictConfig
        The method's block of the config: flexural_rigidity.poisson_ratio, youngs_modulus and
        lithosphere_thickness.
    ny, nx : int
        The physical grid.
    N_y, N_x : int
        The FFT grid.
    lithosphere_thickness : tf.Tensor, optional
        A laterally variable T in m, (ny, nx), replacing the block's uniform value.

    Returns
    -------
    D : tf.Tensor
        In N m, (ny, nx), float32.
    D_full : tf.Tensor
        In N m, (N_y, N_x), float32.
    """

    ν, E = cfg.flexural_rigidity.poisson_ratio, cfg.flexural_rigidity.youngs_modulus
    if lithosphere_thickness is None:
        D = get_flexural_rigidity(cfg.flexural_rigidity.lithosphere_thickness, ν, E)
        D = tf.fill([ny, nx], tf.cast(D, tf.float32))
        return D, tf.fill([N_y, N_x], D[0, 0])

    print("Using laterally-variable lithosphere thickness from state")
    D = tf.cast(get_flexural_rigidity(lithosphere_thickness, ν, E), tf.float32)
    return D, reflect_pad(D, N_y, N_x)


def get_viscosity(cfg: DictConfig, ny: int, nx: int, viscosity: Optional[tf.Tensor] = None) -> tf.Tensor:
    """The half-space viscosity on the physical grid, scaled as FastIsostasy does when the config asks.

    Parameters
    ----------
    cfg : DictConfig
        The method's block of the config: half_space.viscosity and
        half_space.effective_viscosity_scaling.
    ny, nx : int
        The physical grid.
    viscosity : tf.Tensor, optional
        A laterally variable eta in Pa s, (ny, nx), replacing the block's uniform value.

    Returns
    -------
    tf.Tensor
        eta in Pa s, (ny, nx), float32.
    """

    if viscosity is None:
        return scale_viscosity(cfg, tf.fill([ny, nx], tf.cast(cfg.half_space.viscosity, tf.float32)))

    print("Using laterally-variable viscosity from state")
    return scale_viscosity(cfg, tf.cast(viscosity, tf.float32))


def scale_viscosity(cfg: DictConfig, eta: tf.Tensor) -> tf.Tensor:
    """FastIsostasy's correction of the viscosity before use (Swierczek-Jereczek et al. 2024, Appendix C,
    eq. C4): eta = alpha_G alpha_c eta_c, with alpha_c = 1.5 / (1 + nu) for the compressible mantle's
    longer Maxwell time and alpha_G = exp(log10(1e21 Pa s / (alpha_c eta_c))), their calibration to a
    3D model, which pulls the viscosities towards 1e21 (1e20 becomes 2.9e20, 1e22 becomes 4.0e21).

    Parameters
    ----------
    cfg : DictConfig
        The method's block of the config: half_space.effective_viscosity_scaling switches it on,
        and flexural_rigidity.poisson_ratio is nu.
    eta : tf.Tensor
        eta_c in Pa s, any shape.

    Returns
    -------
    tf.Tensor
        The scaled viscosity, or eta itself when the scaling is off, as the analytical solution of
        Bueler et al. (2007) wants.
    """

    if not cfg.half_space.effective_viscosity_scaling:
        return eta

    η_i = 1.5 / (1 + cfg.flexural_rigidity.poisson_ratio) * eta
    return η_i * tf.exp(tf.math.log(1e21 / η_i) / tf.math.log(10.0))


def get_channel_scaling(kappa: tf.Tensor, thickness: float, viscosity_ratio: float) -> tf.Tensor:
    """Cathles (1975), Swierczek-Jereczek et al. (2024) eq. 4: the factor R on the half-space viscosity
    felt at a wavenumber through a viscous channel above the half-space, 1 at long wavelengths and
    the viscosity ratio at short ones, in FastIsostasy's overflow-safe form (the hyperbolic functions
    scaled by exp(-2 x)).

    Parameters
    ----------
    kappa : tf.Tensor
        Wavenumbers in m^-1, any shape.
    thickness : float
        T of the channel in m.
    viscosity_ratio : float
        The channel's viscosity over the half-space's.

    Returns
    -------
    tf.Tensor
        R, the shape and dtype of kappa.
    """

    ν = viscosity_ratio
    x = tf.cast(thickness * kappa, tf.float64)
    a = tf.exp(-2 * x)
    cosh_2x, sinh_2x = (1 + a**2) / 2, (1 - a**2) / 2
    numerator = ν * sinh_2x + (1 - ν**2) * x**2 * a + (ν**2 + 1) / 2 * cosh_2x + (1 - ν**2) / 2 * a
    denominator = (ν + 1 / ν) / 2 * sinh_2x + (ν - 1 / ν) * x * a + cosh_2x
    return tf.cast(numerator / denominator, kappa.dtype)


def get_viscosity_scaling(cfg: DictConfig, kappa: tf.Tensor, eta: tf.Tensor) -> tf.Tensor:
    """R(kappa), the factor on the half-space viscosity for the channels between the lithosphere and
    the half-space: the induction of Swierczek-Jereczek et al. (2024) eq. 5 as FastIsostasy's
    frequency-domain lumping does it, the product of the channels' factors, each relative to the
    mean half-space viscosity.

    Parameters
    ----------
    cfg : DictConfig
        The method's block of the config: flexural_rigidity.lithosphere_thickness (the top of the
        first channel), mantle.channel_boundaries (the depth of each channel's base in m) and
        mantle.channel_viscosities (in Pa s, one per channel); a block without them, as ELVA's, has
        no channels.
    kappa : tf.Tensor
        Wavenumbers in m^-1, (N_y, N_x).
    eta : tf.Tensor
        The half-space viscosity in Pa s, (ny, nx).

    Returns
    -------
    tf.Tensor
        R, the shape and dtype of kappa; ones without channels.

    Raises
    ------
    ValueError
        When the two channel lists do not have one entry per channel.
    """

    depths = [cfg.flexural_rigidity.lithosphere_thickness, *cfg.mantle.get("channel_boundaries", [])]
    viscosities = cfg.mantle.get("channel_viscosities", [])
    if len(viscosities) != len(depths) - 1:
        raise ValueError("mantle.channel_boundaries and mantle.channel_viscosities need one entry per channel")

    scaling = tf.ones_like(kappa)
    for top, base, viscosity in zip(depths, depths[1:], viscosities):
        scaling *= get_channel_scaling(kappa, base - top, viscosity / float(tf.reduce_mean(eta)))
    return scaling
