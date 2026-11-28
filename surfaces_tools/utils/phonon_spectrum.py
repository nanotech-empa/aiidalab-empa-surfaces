"""IR spectrum and frequency axis for a CP2K Molden result."""

import numpy as np


def ir_spectrum(frequencies, intensities, fwhm=5.0):
    """Return the wavenumber axis and the legacy squared-weight Lorentzian sum."""
    frequencies = np.asarray(frequencies, dtype=float)
    intensities = np.asarray(intensities, dtype=float)
    if (
        frequencies.ndim != 1
        or not frequencies.size
        or intensities.shape != frequencies.shape
    ):
        raise ValueError("Expected one IR intensity for each vibrational mode.")
    if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(intensities)):
        raise ValueError("The frequencies and IR intensities must be finite.")
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("The broadening width must be positive.")

    margin = max(3 * fwhm, 0.025 * np.ptp(frequencies))
    lower = frequencies.min() - margin
    upper = frequencies.max() + margin
    count = int(np.clip(np.ceil((upper - lower) / (fwhm / 12)), 501, 20001))
    axis = np.linspace(lower, upper, count)
    spectrum = np.zeros_like(axis)
    halfwidth = fwhm / 2
    for frequency, weight in zip(frequencies, intensities**2):
        spectrum += (
            weight * halfwidth / (np.pi * ((axis - frequency) ** 2 + halfwidth**2))
        )
    return axis, spectrum
