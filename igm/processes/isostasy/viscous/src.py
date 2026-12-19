import tensorflow as tf
from ..utils import (
    Isostasy,
    get_load,
    years2seconds,
    second_derivative,
    pad_to_target,
)


@tf.function
def ELVA(isostasy_dict: Isostasy, thk: tf.Tensor, u: tf.Tensor, u_e: tf.Tensor, dt: tf.Tensor) -> tf.Tensor:
    """The viscous bed displacement advanced by one step with the Fourier method of Bueler, Lingle and
    Brown (2007, eq. 11, the algorithm of their p. 100): the uniform-parameter equation
    2 eta |grad| du/dt = sigma - beta u solved mode by mode with the trapezoidal rule, the FFTs on
    the zero-padded grid (N_y, N_x).

    Parameters
    ----------
    isostasy_dict : Isostasy
        For N_y, N_x, viscosity, kappa, scaling, beta and the load's parameters.
    thk : tf.Tensor
        Ice thickness in m, (ny, nx).
    u : tf.Tensor
        Viscous bed displacement in m, (ny, nx), float32.
    u_e : tf.Tensor
        Elastic bed displacement in m, (ny, nx).
    dt : tf.Tensor
        The step in years, a scalar.

    Returns
    -------
    tf.Tensor
        u after the step, (ny, nx), float32.
    """

    N_y = isostasy_dict.N_y
    N_x = isostasy_dict.N_x

    u_padded, pad_top, pad_left = pad_to_target(u, N_y, N_x)
    sigma_padded, _, _ = pad_to_target(get_load(isostasy_dict, thk, u_e), N_y, N_x)

    Δt = tf.cast(dt, tf.float64)
    fft_sigma = tf.signal.fft2d(
        tf.cast(sigma_padded, tf.complex128)
    ) * tf.cast(Δt * years2seconds(1), tf.complex128)

    fft_u = tf.signal.fft2d(tf.cast(u_padded, tf.complex128))

    fft_u_next = get_fourier_bed_displacement(
        fft_bed_displacement=fft_u,
        fft_σ=fft_sigma,
        Δt=Δt,
        η=isostasy_dict.viscosity,
        κ=isostasy_dict.kappa * isostasy_dict.scaling,
        β=isostasy_dict.beta,
    )

    u_next_padded = tf.math.real(tf.signal.ifft2d(fft_u_next))

    ny, nx = u.shape
    bed_displacement_next = u_next_padded[pad_top:pad_top + ny, pad_left:pad_left + nx]

    return tf.cast(bed_displacement_next, tf.float32)


def get_LV_rate(isostasy_dict: Isostasy, thk: tf.Tensor, u: tf.Tensor, u_e: tf.Tensor) -> tf.Tensor:
    """du/dt of the viscous bed displacement, Swierczek-Jereczek et al. (2024) eq. 14: the right-hand
    side F of their eq. 9 (the pressure of eq. 8 plus the flexural moments of eqs. 10 to 13 by finite
    differences, with laterally variable D and eta) divided by 2 eta, then |grad|^-1 by Fourier
    collocation on the zero-padded grid (N_y, N_x). The right-hand side of LV_ELVA.

    Parameters
    ----------
    isostasy_dict : Isostasy
        For N_y, N_x, dx, D, eta, kappa, scaling and the load's parameters.
    thk : tf.Tensor
        Ice thickness in m, (ny, nx).
    u : tf.Tensor
        Viscous bed displacement in m, (ny, nx), float32.
    u_e : tf.Tensor
        Elastic bed displacement in m, (ny, nx).

    Returns
    -------
    tf.Tensor
        du/dt in m s^-1, (ny, nx), float32.
    """

    N_y = isostasy_dict.N_y
    N_x = isostasy_dict.N_x

    sigma = get_load(isostasy_dict, thk, u_e)

    g = isostasy_dict.gravity
    ρ_m = isostasy_dict.mantle_density
    D = isostasy_dict.D
    dx = isostasy_dict.dx
    ν = isostasy_dict.poisson_ratio

    # The true cell side is K dx (eq. 2): every second derivative is divided by K^2
    K = isostasy_dict.K
    u_xx = second_derivative(u, dx, dx, axis=1) / K**2
    u_xy = second_derivative(u, dx, dx, axis=-1, mixed=True) / K**2
    u_yy = second_derivative(u, dx, dx, axis=0) / K**2

    M_xx = -D * (u_xx + ν * u_yy)
    M_yy = -D * (u_yy + ν * u_xx)
    M_xy = -D * (1 - ν) * u_xy

    D_xx_M_xx = second_derivative(M_xx, dx, dx, axis=1) / K**2
    D_xy_M_xy = second_derivative(M_xy, dx, dx, axis=-1, mixed=True) / K**2
    D_yy_M_yy = second_derivative(M_yy, dx, dx, axis=0) / K**2

    p = sigma - g * (ρ_m * u)
    F = p + D_xx_M_xx + 2 * D_xy_M_xy + D_yy_M_yy

    Γ = F * K / (2 * isostasy_dict.eta)  # |grad|^-1 on the true scale is K times the projected one (eq. 14)

    Γ_padded, pad_top, pad_left = pad_to_target(Γ, N_y, N_x)
    fft_Γ = tf.signal.fft2d(tf.cast(Γ_padded, tf.complex128))

    # The zero wavenumber (the mean, infinitely fast in the half-space) is dropped: the constant is set
    # by the corner boundary condition, as in Bueler et al. (2007). A floor on κ instead (1e-7) is a
    # fifth of the longest mode on a 12 000 km FFT grid and slowed it by 9 % of the response at 1 kyr.
    κ = isostasy_dict.kappa * isostasy_dict.scaling
    inverse_κ = tf.cast(tf.where(κ > 0, 1 / κ, 0.0), tf.complex128)
    du_dt_padded = tf.cast(tf.math.real(tf.signal.ifft2d(fft_Γ * inverse_κ)), tf.float32)

    ny, nx = u.shape
    return du_dt_padded[pad_top:pad_top + ny, pad_left:pad_left + nx]


@tf.function
def LV_ELVA(isostasy_dict: Isostasy, thk: tf.Tensor, u: tf.Tensor, u_e: tf.Tensor, dt: tf.Tensor) -> tf.Tensor:
    """The viscous bed displacement advanced by one step of the explicit rate get_LV_rate, the LV-ELVA
    of Swierczek-Jereczek et al. (2024): forward Euler, or the classical Runge-Kutta 4 with four rate
    evaluations and the load held over the step (time_stepping).

    Parameters
    ----------
    isostasy_dict : Isostasy
        As get_LV_rate, plus time_stepping.
    thk : tf.Tensor
        Ice thickness in m, (ny, nx).
    u : tf.Tensor
        Viscous bed displacement in m, (ny, nx), float32.
    u_e : tf.Tensor
        Elastic bed displacement in m, (ny, nx).
    dt : tf.Tensor
        The step in years, a scalar.

    Returns
    -------
    tf.Tensor
        u after the step, (ny, nx), float32.
    """

    Δt = tf.cast(dt * years2seconds(1), tf.float32)
    k_1 = get_LV_rate(isostasy_dict, thk, u, u_e)
    if isostasy_dict.time_stepping == "euler":
        return u + Δt * k_1

    k_2 = get_LV_rate(isostasy_dict, thk, u + Δt / 2 * k_1, u_e)
    k_3 = get_LV_rate(isostasy_dict, thk, u + Δt / 2 * k_2, u_e)
    k_4 = get_LV_rate(isostasy_dict, thk, u + Δt * k_3, u_e)
    return u + Δt / 6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)


def get_fourier_bed_displacement(
    fft_bed_displacement: tf.Tensor, fft_σ: tf.Tensor, Δt: tf.Tensor, η: float, κ: tf.Tensor, β: tf.Tensor
) -> tf.Tensor:
    """One trapezoidal step of 2 eta kappa dU/dt = sigma_hat - beta U for every Fourier mode, Bueler,
    Lingle and Brown (2007) eq. 11: U_next = ((2 eta kappa - dt beta / 2) U + dt sigma_hat)
    / (2 eta kappa + dt beta / 2).

    Parameters
    ----------
    fft_bed_displacement : tf.Tensor
        U, the FFT of the viscous displacement, (N_y, N_x), complex128.
    fft_σ : tf.Tensor
        The FFT of the load already multiplied by the step in seconds, (N_y, N_x), complex128.
    Δt : tf.Tensor
        The step in years, a scalar.
    η : float
        The uniform viscosity in Pa s.
    κ : tf.Tensor
        Wavenumbers in m^-1, (N_y, N_x).
    β : tf.Tensor
        rho_m g + D kappa^4, (N_y, N_x).

    Returns
    -------
    tf.Tensor
        U after the step, (N_y, N_x), complex128.
    """

    U = fft_bed_displacement
    Δt = tf.cast(Δt, tf.float64) * years2seconds(1)
    κ, β = tf.cast(κ, tf.float64), tf.cast(β, tf.float64)

    temp = tf.cast(2 * η * κ - (Δt / 2) * β, tf.complex128)
    numerator = temp * U + fft_σ
    denominator = tf.cast(2 * η * κ + (Δt / 2) * β, tf.complex128)

    return numerator / denominator
