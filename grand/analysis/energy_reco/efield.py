import numpy as np

# Reference air density of the calibration [g/cm³] (≈ median density at the SWF emission point)
RHO_REF = 3e-4


def recons_energy_from_Efield(S, sin_alpha, rho_swf, rho_ref=RHO_REF,
                              c=7.8251, gamma=1.0097, kappa=-0.3758, p=0.4173):
    """
    Reconstructs the electromagnetic energy from the ADF scaling factor fitted on E-field amplitudes.

    Model (calibrated on GP65 AN sims, E-field mode, validated on DC2):
        log10 S = c + gamma * log10(E / 1 EeV) + kappa * log10(rho_swf / rho_ref) + p * log10(sin_alpha)
    inverted as
        E = 1 EeV * [ S / (10**c * (rho_swf / rho_ref)**kappa * sin_alpha**p) ]**(1 / gamma)

    Parameters
    ----------
    S : float or array-like
        ADF scaling factor fitted on peak E-field amplitudes [µV/m · m]. Must not be the ADC scaling
        factor (use recons_energy_from_voltage for that).
    sin_alpha : float or array-like
        Sine of the geomagnetic angle (ADF direction).
    rho_swf : float or array-like
        Air density [g/cm³] at the SWF emission point (Xsource), with the atmosphere model of the
        reconstruction. Not the density at the true Xmax: the fitted kappa also compensates the
        SWF distance error propagated into S.
    rho_ref : float
        Reference density of the calibration [g/cm³].
    c, gamma, kappa, p : float
        Calibration parameters. Default: AN fit, shower-clustered errors
        c = 7.825 ± 0.003, gamma = 1.010 ± 0.008, kappa = -0.376 ± 0.022, p = 0.417 ± 0.058.
        Out of sample on DC2: median E_reco/E_true 0.994, resolution 0.050 dex (11 %).
        Systematics: zenith (+4 % at 72°, -11 % at 85°), composition (p +4 %, Fe -5 %).

    Returns
    -------
    energy : float or array-like
        Reconstructed electromagnetic energy in eV (NaN if S, sin_alpha or rho_swf is not > 0).
    """
    S = np.asarray(S, dtype=float)
    sin_alpha = np.asarray(sin_alpha, dtype=float)
    rho_swf = np.asarray(rho_swf, dtype=float)

    valid = (S > 0) & (sin_alpha > 0) & (rho_swf > 0)
    S_valid = np.where(valid, S, 1.0)
    sin_valid = np.where(valid, sin_alpha, 1.0)
    rho_valid = np.where(valid, rho_swf, rho_ref)

    S_expected_1EeV = 10**c * (rho_valid / rho_ref)**kappa * sin_valid**p   # S of a 1 EeV shower [µV/m · m]
    energy_EeV = (S_valid / S_expected_1EeV)**(1.0 / gamma)
    energy = np.where(valid, energy_EeV * 1e18, np.nan)    # eV, as recons_energy_from_voltage

    if energy.ndim == 0:
        return float(energy)
    return energy
