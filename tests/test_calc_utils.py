"""Tests for the numeric core in utils.calc_utils (fast, deterministic)."""

import numpy as np

from utils.calc_utils import (
    kramers_law,
    relative_attenuation_mass_coeff,
    calculate_effective_energy_and_hvl,
    calculate_mean_energy,
    calculate_median_energy,
)


# ---------------------------------------------------------------------------
# kramers_law: basic shape / behaviour
# ---------------------------------------------------------------------------

def test_kramers_law_truncates_at_tube_voltage():
    energy = np.linspace(0, 150, 151)
    energy_valid, flux = kramers_law(
        "W (Z=74)", energy, 100.0, 150.0, 40.0,
        current_time_product=1.0, current_time_product_max=1.0,
    )
    # Energies are sliced to <= tube_voltage
    assert energy_valid.max() <= 100.0
    assert energy_valid.shape == flux.shape


def test_kramers_law_flux_is_finite_nonnegative_and_triangular():
    energy = np.linspace(0, 150, 151)
    energy_valid, flux = kramers_law(
        "W (Z=74)", energy, 100.0, 150.0, 40.0,
        current_time_product=1.0, current_time_product_max=1.0,
    )
    assert np.all(np.isfinite(flux))
    assert np.all(flux >= 0.0)
    # Kramers' law is linear in (E_max - E): highest flux at the lowest energy,
    # zero at the endpoint E == tube_voltage.
    assert flux[0] >= flux[-1]
    assert np.isclose(flux[-1], 0.0)


def test_kramers_law_scales_with_atomic_number():
    energy = np.linspace(0, 60, 61)
    _, flux_w = kramers_law(
        "W (Z=74)", energy, 50.0, 60.0, 20.0,
        current_time_product=1.0, current_time_product_max=1.0,
    )
    _, flux_mo = kramers_law(
        "Mo (Z=42)", energy, 50.0, 60.0, 20.0,
        current_time_product=1.0, current_time_product_max=1.0,
    )
    # Tungsten scaling (Z/74) keeps W >= Mo for the same technique.
    assert flux_w.max() >= flux_mo.max()


# ---------------------------------------------------------------------------
# relative_attenuation_mass_coeff: attenuation / transmission sanity
# ---------------------------------------------------------------------------

def test_zero_thickness_gives_full_transmission():
    energy = np.linspace(0, 100, 101)
    mass_atten = np.full_like(energy, 0.5)
    _, transmission = relative_attenuation_mass_coeff(energy, 2.7, 0.0, mass_atten, 100.0)
    assert np.allclose(transmission, 1.0)


def test_transmission_decreases_with_thickness_and_stays_in_range():
    energy = np.linspace(0, 100, 101)
    mass_atten = np.full_like(energy, 0.5)
    _, transmission_thin = relative_attenuation_mass_coeff(energy, 2.7, 1.0, mass_atten, 100.0)
    _, transmission_thick = relative_attenuation_mass_coeff(energy, 2.7, 5.0, mass_atten, 100.0)
    # Physical bounds: 0 < T <= 1, and more material transmits less.
    assert np.all(transmission_thin > 0.0)
    assert np.all(transmission_thin <= 1.0)
    assert np.all(transmission_thick <= transmission_thin)


# ---------------------------------------------------------------------------
# REGRESSION: crash guards must return NaN sentinels, not crash
# ---------------------------------------------------------------------------

def test_all_zero_spectrum_mean_energy_returns_nan():
    energy = np.linspace(1, 100, 100)
    zero_flux = np.zeros_like(energy)
    # Previously divided by a zero total flux; must now return NaN, not inf/raise.
    assert np.isnan(calculate_mean_energy(energy, zero_flux))


def test_all_zero_spectrum_median_energy_returns_nan():
    energy = np.linspace(1, 100, 100)
    zero_flux = np.zeros_like(energy)
    assert np.isnan(calculate_median_energy(energy, zero_flux))


def test_effective_energy_hvl_no_half_value_crossing_returns_nan():
    energy = np.linspace(1, 100, 100)
    spectrum = np.ones_like(energy)
    # mu = 0 => transmission stays at 1.0 for all thicknesses, so brentq never
    # finds the 0.5 crossing and previously raised ValueError. Guard -> (nan, nan).
    zero_mu = np.zeros_like(energy)
    eff_energy, hvl = calculate_effective_energy_and_hvl(energy, spectrum, zero_mu, 2.7)
    assert np.isnan(eff_energy)
    assert np.isnan(hvl)
