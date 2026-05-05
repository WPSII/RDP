from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

from .geometry import GeometrySummary, build_geometry, generate_fuel_element_centers_cm
from .inputs import DesignInputs
from .xs_data import FISSION_SPECTRUM, GROUPS, LOWER_ENERGY_LABELS, MICRO_XS


@dataclass(frozen=True)
class HomogenizedXS:
    enrichment_atom_fraction: float
    enrichment_mass_fraction: float
    depleted_enrichment_atom_fraction: float
    depleted_enrichment_mass_fraction: float
    burnup_state: "BurnupState"
    sigma_tr_cm_inv: np.ndarray
    sigma_abs_cm_inv: np.ndarray
    sigma_f_cm_inv: np.ndarray
    nu_sigma_f_cm_inv: np.ndarray
    removal_cm_inv: np.ndarray
    scatter_cm_inv: np.ndarray
    diffusion_coefficient_cm: np.ndarray
    leakage_cm_inv: np.ndarray


@dataclass(frozen=True)
class KeffResult:
    keff: float
    flux_shape: np.ndarray


@dataclass(frozen=True)
class EnrichmentSweep:
    atom_fractions: np.ndarray
    mass_fractions: np.ndarray
    keff: np.ndarray


@dataclass(frozen=True)
class BurnupState:
    operating_years: float
    capacity_factor: float
    energy_generated_j: float
    effective_full_power_days: float
    burnup_mwd_per_kg_hm: float
    fima_percent: float
    estimated_fission_gas_porosity_fraction: float
    initial_u235_atom_fraction: float
    depleted_u235_atom_fraction: float
    depleted_u238_atom_fraction: float
    u235_fission_fraction: float
    u238_fission_fraction: float
    u235_atoms_consumed: float
    u238_atoms_consumed: float
    initial_uranium_atoms: float
    remaining_uranium_atoms: float


@dataclass(frozen=True)
class DimensionSensitivity:
    deltas_percent: np.ndarray
    radius_keff: np.ndarray
    height_keff: np.ndarray
    radius_delta_k_over_k: np.ndarray
    height_delta_k_over_k: np.ndarray


def atomic_to_mass_fraction(enrichment_atom_fraction: float, inputs: DesignInputs) -> float:
    numerator = enrichment_atom_fraction * inputs.metallic_uranium_atomic_mass_u235
    denominator = numerator + (1.0 - enrichment_atom_fraction) * inputs.metallic_uranium_atomic_mass_u238
    return numerator / denominator


def _element_number_density_cm3(density_g_cm3: float, atomic_mass: float, inputs: DesignInputs) -> float:
    return density_g_cm3 / atomic_mass * inputs.avogadro


def _fresh_fuel_number_densities_cm3(
    inputs: DesignInputs,
    enrichment_atom_fraction: float,
) -> tuple[float, float, float, float]:
    mix_atomic_mass = (
        enrichment_atom_fraction * inputs.metallic_uranium_atomic_mass_u235
        + (1.0 - enrichment_atom_fraction) * inputs.metallic_uranium_atomic_mass_u238
    )
    uranium_number_density = _element_number_density_cm3(inputs.fuel_density_g_cm3, mix_atomic_mass, inputs)
    n_u235 = enrichment_atom_fraction * uranium_number_density
    n_u238 = (1.0 - enrichment_atom_fraction) * uranium_number_density
    return mix_atomic_mass, uranium_number_density, n_u235, n_u238


def _zero_burnup_state(inputs: DesignInputs, enrichment_atom_fraction: float) -> BurnupState:
    return BurnupState(
        operating_years=inputs.operating_years,
        capacity_factor=inputs.capacity_factor,
        energy_generated_j=0.0,
        effective_full_power_days=0.0,
        burnup_mwd_per_kg_hm=0.0,
        fima_percent=0.0,
        estimated_fission_gas_porosity_fraction=inputs.base_fission_gas_porosity_fraction,
        initial_u235_atom_fraction=enrichment_atom_fraction,
        depleted_u235_atom_fraction=enrichment_atom_fraction,
        depleted_u238_atom_fraction=1.0 - enrichment_atom_fraction,
        u235_fission_fraction=0.0,
        u238_fission_fraction=0.0,
        u235_atoms_consumed=0.0,
        u238_atoms_consumed=0.0,
        initial_uranium_atoms=0.0,
        remaining_uranium_atoms=0.0,
    )


def _build_homogenized_cross_sections(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    enrichment_atom_fraction: float,
    depleted_enrichment_atom_fraction: float,
    n_u235: float,
    n_u238: float,
    burnup_state: BurnupState,
) -> HomogenizedXS:
    n_fe = _element_number_density_cm3(inputs.iron_density_g_cm3, inputs.iron_atomic_mass, inputs)
    n_na = _element_number_density_cm3(
        inputs.representative_neutronics_sodium_density_g_cm3,
        inputs.sodium_atomic_mass,
        inputs,
    )
    barn_to_cm2 = 1.0e-24

    u235 = MICRO_XS["u235"]
    u238 = MICRO_XS["u238"]
    fe = MICRO_XS["iron"]
    na = MICRO_XS["sodium"]

    fuel_weight = geometry.core_fuel_volume_fraction * barn_to_cm2
    clad_weight = geometry.core_clad_volume_fraction * barn_to_cm2
    coolant_weight = geometry.core_coolant_volume_fraction * barn_to_cm2

    sigma_tr_cm_inv = fuel_weight * (n_u235 * u235.sigma_tr_b + n_u238 * u238.sigma_tr_b)
    sigma_tr_cm_inv += clad_weight * (n_fe * fe.sigma_tr_b)
    sigma_tr_cm_inv += coolant_weight * (n_na * na.sigma_tr_b)

    sigma_abs_cm_inv = fuel_weight * (n_u235 * u235.sigma_absorption_b + n_u238 * u238.sigma_absorption_b)
    sigma_abs_cm_inv += clad_weight * (n_fe * fe.sigma_absorption_b)
    sigma_abs_cm_inv += coolant_weight * (n_na * na.sigma_absorption_b)

    sigma_f_cm_inv = fuel_weight * (n_u235 * u235.sigma_fission_b + n_u238 * u238.sigma_fission_b)
    nu_sigma_f_cm_inv = fuel_weight * (n_u235 * u235.nu_sigma_fission_b + n_u238 * u238.nu_sigma_fission_b)

    removal_cm_inv = fuel_weight * (n_u235 * u235.removal_b + n_u238 * u238.removal_b)
    removal_cm_inv += clad_weight * (n_fe * fe.removal_b)
    removal_cm_inv += coolant_weight * (n_na * na.removal_b)

    scatter_cm_inv = fuel_weight * (n_u235 * u235.scatter_b + n_u238 * u238.scatter_b)
    scatter_cm_inv += clad_weight * (n_fe * fe.scatter_b)
    scatter_cm_inv += coolant_weight * (n_na * na.scatter_b)

    diffusion_coefficient_cm = 1.0 / (3.0 * sigma_tr_cm_inv)
    leakage_cm_inv = diffusion_coefficient_cm * geometry.buckling_cm2

    return HomogenizedXS(
        enrichment_atom_fraction=enrichment_atom_fraction,
        enrichment_mass_fraction=atomic_to_mass_fraction(enrichment_atom_fraction, inputs),
        depleted_enrichment_atom_fraction=depleted_enrichment_atom_fraction,
        depleted_enrichment_mass_fraction=atomic_to_mass_fraction(depleted_enrichment_atom_fraction, inputs),
        burnup_state=burnup_state,
        sigma_tr_cm_inv=sigma_tr_cm_inv,
        sigma_abs_cm_inv=sigma_abs_cm_inv,
        sigma_f_cm_inv=sigma_f_cm_inv,
        nu_sigma_f_cm_inv=nu_sigma_f_cm_inv,
        removal_cm_inv=removal_cm_inv,
        scatter_cm_inv=scatter_cm_inv,
        diffusion_coefficient_cm=diffusion_coefficient_cm,
        leakage_cm_inv=leakage_cm_inv,
    )


def _estimate_fission_fractions(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    enrichment_atom_fraction: float,
    n_u235: float,
    n_u238: float,
) -> tuple[float, float]:
    fresh_burnup_state = _zero_burnup_state(inputs, enrichment_atom_fraction)
    xs_fresh = _build_homogenized_cross_sections(
        inputs,
        geometry,
        enrichment_atom_fraction,
        enrichment_atom_fraction,
        n_u235,
        n_u238,
        fresh_burnup_state,
    )
    result_fresh = solve_keff(xs_fresh)
    fuel_weight = geometry.core_fuel_volume_fraction * 1.0e-24
    u235_fission_rate = float(np.dot(fuel_weight * n_u235 * MICRO_XS["u235"].sigma_fission_b, result_fresh.flux_shape))
    u238_fission_rate = float(np.dot(fuel_weight * n_u238 * MICRO_XS["u238"].sigma_fission_b, result_fresh.flux_shape))
    total_fission_rate = u235_fission_rate + u238_fission_rate
    if total_fission_rate <= 0.0:
        return 1.0, 0.0
    return u235_fission_rate / total_fission_rate, u238_fission_rate / total_fission_rate


def estimate_burnup_state(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    enrichment_atom_fraction: float,
) -> BurnupState:
    if inputs.operating_years <= 0.0 or inputs.capacity_factor <= 0.0:
        return _zero_burnup_state(inputs, enrichment_atom_fraction)

    mix_atomic_mass, _, n_u235, n_u238 = _fresh_fuel_number_densities_cm3(inputs, enrichment_atom_fraction)
    initial_uranium_atoms = geometry.total_fuel_mass_kg * 1000.0 / mix_atomic_mass * inputs.avogadro
    if initial_uranium_atoms <= 0.0:
        return _zero_burnup_state(inputs, enrichment_atom_fraction)

    seconds_per_year = 365.25 * 24.0 * 3600.0
    energy_generated_j = inputs.thermal_power_w * inputs.operating_years * inputs.capacity_factor * seconds_per_year
    total_fissions = energy_generated_j / inputs.fission_energy_j
    total_fissions = min(total_fissions, 0.999999 * initial_uranium_atoms)
    u235_fission_fraction, u238_fission_fraction = _estimate_fission_fractions(
        inputs,
        geometry,
        enrichment_atom_fraction,
        n_u235,
        n_u238,
    )

    initial_u235_atoms = enrichment_atom_fraction * initial_uranium_atoms
    initial_u238_atoms = (1.0 - enrichment_atom_fraction) * initial_uranium_atoms
    u235_atoms_consumed = min(initial_u235_atoms, total_fissions * u235_fission_fraction)
    u238_atoms_consumed = min(initial_u238_atoms, total_fissions * u238_fission_fraction)
    remaining_u235_atoms = max(initial_u235_atoms - u235_atoms_consumed, 1.0)
    remaining_u238_atoms = max(initial_u238_atoms - u238_atoms_consumed, 1.0)
    remaining_uranium_atoms = remaining_u235_atoms + remaining_u238_atoms
    depleted_u235_atom_fraction = remaining_u235_atoms / remaining_uranium_atoms
    fima_percent = 100.0 * total_fissions / initial_uranium_atoms
    burnup_mwd_per_kg_hm = (
        inputs.thermal_power_w / 1.0e6 * inputs.operating_years * 365.25 * inputs.capacity_factor / geometry.total_fuel_mass_kg
    )

    return BurnupState(
        operating_years=inputs.operating_years,
        capacity_factor=inputs.capacity_factor,
        energy_generated_j=energy_generated_j,
        effective_full_power_days=inputs.operating_years * 365.25 * inputs.capacity_factor,
        burnup_mwd_per_kg_hm=burnup_mwd_per_kg_hm,
        fima_percent=fima_percent,
        estimated_fission_gas_porosity_fraction=inputs.estimate_fission_gas_porosity_fraction(fima_percent),
        initial_u235_atom_fraction=enrichment_atom_fraction,
        depleted_u235_atom_fraction=depleted_u235_atom_fraction,
        depleted_u238_atom_fraction=remaining_u238_atoms / remaining_uranium_atoms,
        u235_fission_fraction=u235_fission_fraction,
        u238_fission_fraction=u238_fission_fraction,
        u235_atoms_consumed=u235_atoms_consumed,
        u238_atoms_consumed=u238_atoms_consumed,
        initial_uranium_atoms=initial_uranium_atoms,
        remaining_uranium_atoms=remaining_uranium_atoms,
    )


def homogenize_cross_sections(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    enrichment_atom_fraction: float,
) -> HomogenizedXS:
    _, uranium_number_density, _, _ = _fresh_fuel_number_densities_cm3(inputs, enrichment_atom_fraction)
    burnup_state = estimate_burnup_state(inputs, geometry, enrichment_atom_fraction)
    remaining_atom_fraction = 1.0
    if burnup_state.initial_uranium_atoms > 0.0:
        remaining_atom_fraction = burnup_state.remaining_uranium_atoms / burnup_state.initial_uranium_atoms
    depleted_uranium_number_density = uranium_number_density * remaining_atom_fraction
    n_u235 = burnup_state.depleted_u235_atom_fraction * depleted_uranium_number_density
    n_u238 = burnup_state.depleted_u238_atom_fraction * depleted_uranium_number_density
    return _build_homogenized_cross_sections(
        inputs,
        geometry,
        enrichment_atom_fraction,
        burnup_state.depleted_u235_atom_fraction,
        n_u235,
        n_u238,
        burnup_state,
    )


def solve_keff(xs: HomogenizedXS) -> KeffResult:
    loss_diagonal = xs.sigma_abs_cm_inv + xs.removal_cm_inv + xs.leakage_cm_inv
    loss_matrix = np.diag(loss_diagonal)
    loss_matrix -= xs.scatter_cm_inv.T
    np.fill_diagonal(loss_matrix, loss_diagonal)

    production_matrix = np.outer(FISSION_SPECTRUM, xs.nu_sigma_f_cm_inv)
    next_generation_matrix = np.linalg.solve(loss_matrix, production_matrix)
    eigenvalues, eigenvectors = np.linalg.eig(next_generation_matrix)

    dominant_index = int(np.argmax(eigenvalues.real))
    dominant_value = float(eigenvalues[dominant_index].real)
    dominant_flux = np.abs(eigenvectors[:, dominant_index].real)
    dominant_flux /= np.sum(dominant_flux)

    return KeffResult(
        keff=dominant_value,
        flux_shape=dominant_flux,
    )


def build_enrichment_sweep(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    minimum_atom_fraction: float = 0.05,
    maximum_atom_fraction: float = 0.95,
    points: int = 181,
) -> EnrichmentSweep:
    atom_fractions = np.linspace(minimum_atom_fraction, maximum_atom_fraction, points)
    mass_fractions = np.array([atomic_to_mass_fraction(value, inputs) for value in atom_fractions])
    keff = np.empty_like(atom_fractions)

    for index, enrichment in enumerate(atom_fractions):
        xs = homogenize_cross_sections(inputs, geometry, enrichment)
        keff[index] = solve_keff(xs).keff

    return EnrichmentSweep(atom_fractions=atom_fractions, mass_fractions=mass_fractions, keff=keff)


def find_target_enrichment(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    sweep: EnrichmentSweep,
) -> tuple[HomogenizedXS, KeffResult]:
    offsets = sweep.keff - inputs.target_keff
    crossings = np.where(np.sign(offsets[:-1]) != np.sign(offsets[1:]))[0]

    if crossings.size == 0:
        closest_index = int(np.argmin(np.abs(offsets)))
        enrichment = float(sweep.atom_fractions[closest_index])
        xs = homogenize_cross_sections(inputs, geometry, enrichment)
        return xs, solve_keff(xs)

    left = float(sweep.atom_fractions[crossings[0]])
    right = float(sweep.atom_fractions[crossings[0] + 1])

    xs_solution = None
    result_solution = None
    for _ in range(60):
        midpoint = 0.5 * (left + right)
        xs_mid = homogenize_cross_sections(inputs, geometry, midpoint)
        result_mid = solve_keff(xs_mid)
        if abs(result_mid.keff - inputs.target_keff) <= inputs.target_keff_tolerance / 10.0:
            xs_solution = xs_mid
            result_solution = result_mid
            break
        if result_mid.keff < inputs.target_keff:
            left = midpoint
        else:
            right = midpoint
        xs_solution = xs_mid
        result_solution = result_mid

    return xs_solution, result_solution


def power_normalize_flux(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    xs: HomogenizedXS,
    result: KeffResult,
) -> np.ndarray:
    fission_rate_density = float(np.dot(xs.sigma_f_cm_inv, result.flux_shape))
    scaling = inputs.thermal_power_w / (geometry.core_volume_cm3 * fission_rate_density * inputs.fission_energy_j)
    return result.flux_shape * scaling


def build_dimension_sensitivities(
    inputs: DesignInputs,
    reference_geometry: GeometrySummary,
    xs_reference: HomogenizedXS,
) -> DimensionSensitivity:
    baseline_keff = solve_keff(xs_reference).keff
    if inputs.dimension_sensitivity_points < 2:
        raise ValueError("dimension_sensitivity_points must be at least 2")

    deltas_percent = np.linspace(
        inputs.dimension_sensitivity_min_percent,
        inputs.dimension_sensitivity_max_percent,
        inputs.dimension_sensitivity_points,
    )
    deltas_percent = deltas_percent[deltas_percent != 0.0]
    radius_keff = np.empty_like(deltas_percent)
    height_keff = np.empty_like(deltas_percent)

    for index, delta in enumerate(deltas_percent):
        factor = 1.0 + delta / 100.0
        radius_geometry = build_geometry(inputs, core_radius_cm=reference_geometry.core_radius_cm * factor)
        radius_xs = homogenize_cross_sections(inputs, radius_geometry, xs_reference.enrichment_atom_fraction)
        radius_keff[index] = solve_keff(radius_xs).keff

        height_geometry = build_geometry(inputs, active_height_cm=reference_geometry.active_height_cm * factor)
        height_xs = homogenize_cross_sections(inputs, height_geometry, xs_reference.enrichment_atom_fraction)
        height_keff[index] = solve_keff(height_xs).keff

    return DimensionSensitivity(
        deltas_percent=deltas_percent,
        radius_keff=radius_keff,
        height_keff=height_keff,
        radius_delta_k_over_k=(radius_keff - baseline_keff) / baseline_keff,
        height_delta_k_over_k=(height_keff - baseline_keff) / baseline_keff,
    )


def summarize_group_flux(actual_flux: np.ndarray) -> list[tuple[int, str, float]]:
    return [(int(group), label, float(flux)) for group, label, flux in zip(GROUPS, LOWER_ENERGY_LABELS, actual_flux)]


def save_multigroup_flux_heatmap(
    output_dir: Path,
    inputs: DesignInputs,
    geometry: GeometrySummary,
    actual_flux: np.ndarray,
) -> None:
    axial_position_m = np.linspace(0.0, geometry.active_height_cm / 100.0, 200)
    axial_position_cm = 100.0 * axial_position_m
    delta_extrapolation_m = inputs.extrapolation_distance_cm / 100.0
    extrapolated_height_m = geometry.extrapolated_height_cm / 100.0
    axial_shape = np.sin(np.pi * (axial_position_m + delta_extrapolation_m) / extrapolated_height_m)
    axial_shape /= np.trapezoid(axial_shape, axial_position_m) / (geometry.active_height_cm / 100.0)

    radial_position_cm = np.linspace(0.0, geometry.core_radius_cm, 160)
    pin_centers_cm = generate_fuel_element_centers_cm(geometry)
    pin_radii_cm = np.sqrt(pin_centers_cm[:, 0] ** 2 + pin_centers_cm[:, 1] ** 2)
    radial_normalization = float(np.mean(j0(2.405 * pin_radii_cm / geometry.extrapolated_radius_cm)))
    radial_shape = j0(2.405 * radial_position_cm / geometry.extrapolated_radius_cm) / radial_normalization

    figure, axes = plt.subplots(2, 4, figsize=(15, 8.5), sharex=True, sharey=True)
    footnotes: list[str] = []

    for axis, group, label, group_flux in zip(axes.flat, GROUPS, LOWER_ENERGY_LABELS, actual_flux):
        flux_map = np.outer(radial_shape, axial_shape) * group_flux
        max_index = np.unravel_index(np.argmax(flux_map), flux_map.shape)
        max_radius_cm = radial_position_cm[max_index[0]]
        max_height_cm = axial_position_cm[max_index[1]]
        max_flux = float(flux_map[max_index])
        mesh = axis.pcolormesh(
            radial_position_cm,
            axial_position_cm,
            flux_map.T,
            shading="auto",
            cmap="viridis",
        )
        axis.plot(
            max_radius_cm,
            max_height_cm,
            marker="*",
            markersize=11,
            markerfacecolor="#ffbe0b",
            markeredgecolor="white",
            markeredgewidth=0.9,
        )
        axis.set_title(f"G{group} ({label})")
        colorbar = figure.colorbar(mesh, ax=axis)
        colorbar.set_label("Flux (n/cm^2-s)")
        footnotes.append(f"G{group}: max = {max_flux:.2e} at r = {max_radius_cm:.2f} cm, z = {max_height_cm:.2f} cm")

    for axis in axes[-1, :]:
        axis.set_xlabel("Radius (cm)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Height (cm)")

    figure.suptitle("Radius-height multigroup flux maps")
    figure.text(0.5, 0.035, " | ".join(footnotes[:4]), ha="center", va="bottom", fontsize=8.5, color="#4a4a4a")
    figure.text(0.5, 0.012, " | ".join(footnotes[4:]), ha="center", va="bottom", fontsize=8.5, color="#4a4a4a")
    figure.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    figure.savefig(output_dir / "multigroup_flux_heatmap.png", dpi=220)
    plt.close(figure)
