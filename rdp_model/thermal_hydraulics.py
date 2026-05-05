from dataclasses import dataclass

import numpy as np
from scipy.special import j0

from .geometry import GeometrySummary, generate_fuel_element_centers_cm
from .inputs import DesignInputs
from .neutronics import HomogenizedXS


class ThermalConstraintError(RuntimeError):
    pass


def _calculate_minimum_achievable_hottest_fuel_centerline_c(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    xs: HomogenizedXS,
    actual_flux: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    axial_position_m = np.linspace(0.0, geometry.active_height_cm / 100.0, 200)
    axial_power_shape = _build_axial_power_shape(inputs, geometry, axial_position_m)
    _, radial_peaking_factors = _build_radial_peaking_factors(geometry)
    hottest_radial_peaking_factor = float(np.max(radial_peaking_factors))

    average_core_fission_rate_density_cm3_s = float(np.dot(xs.sigma_f_cm_inv, actual_flux))
    average_core_power_density_w_cm3 = average_core_fission_rate_density_cm3_s * inputs.fission_energy_j
    average_linear_power_w_m = _average_channel_linear_power_w_m(inputs, geometry)
    hottest_linear_power_profile_w_m = average_linear_power_w_m * hottest_radial_peaking_factor * axial_power_shape

    rod_outer_radius_m = geometry.rod_outer_radius_cm / 100.0
    fuel_radius_m = geometry.fuel_radius_cm / 100.0
    hottest_fuel_centerline_temperature_c = inputs.inlet_temperature_c + hottest_linear_power_profile_w_m * np.log(
        rod_outer_radius_m / fuel_radius_m
    ) / (2.0 * np.pi * inputs.clad_thermal_conductivity_w_mk)
    hottest_fuel_centerline_temperature_c = _solve_fuel_centerline_temperature_c(
        inputs,
        hottest_fuel_centerline_temperature_c,
        hottest_linear_power_profile_w_m,
    )

    return (
        axial_position_m,
        axial_power_shape,
        average_linear_power_w_m,
        rod_outer_radius_m,
        fuel_radius_m,
        float(np.max(hottest_fuel_centerline_temperature_c)),
    )


@dataclass(frozen=True)
class ChannelSummary:
    linear_power_w_m: float
    peak_linear_power_w_m: float
    bulk_average_temperature_c: float
    outlet_temperature_c: float
    representative_fuel_heat_capacity_j_kgk: float
    heat_transfer_coefficient_w_m2k: float
    reynolds_number: float
    peclet_number: float
    hydraulic_diameter_m: float
    velocity_m_s: float
    radial_peaking_factor: float
    max_clad_outer_temperature_c: float
    max_clad_inner_temperature_c: float
    max_fuel_centerline_temperature_c: float


@dataclass(frozen=True)
class ThermalResults:
    total_mass_flow_kg_s: float
    mass_flow_per_channel_kg_s: float
    average_core_power_density_w_cm3: float
    coolant_heat_removal_w: float
    coolant_heat_balance_error_fraction: float
    thermal_sizing_mode: str
    coolant_velocity_target_m_s: float | None
    coolant_velocity_margin_m_s: float | None
    average_channel: ChannelSummary
    hottest_channel: ChannelSummary
    hottest_channel_radius_cm: float
    average_channel_outlet_target_c: float
    average_channel_outlet_margin_c: float
    hottest_channel_outlet_limit_c: float
    hottest_channel_outlet_margin_c: float
    hottest_channel_outlet_within_limit: bool
    hottest_fuel_centerline_limit_c: float
    hottest_fuel_centerline_margin_c: float
    hottest_fuel_centerline_within_limit: bool
    minimum_achievable_hottest_fuel_centerline_c: float | None
    minimum_achievable_hottest_fuel_centerline_margin_c: float | None
    limiting_constraint: str
    radial_position_cm: np.ndarray
    axial_position_m: np.ndarray
    axial_power_shape: np.ndarray
    average_bulk_temperature_c: np.ndarray
    hottest_bulk_temperature_c: np.ndarray
    hottest_clad_outer_temperature_c: np.ndarray
    hottest_clad_inner_temperature_c: np.ndarray
    hottest_fuel_centerline_temperature_c: np.ndarray
    bulk_temperature_map_c: np.ndarray
    clad_outer_temperature_map_c: np.ndarray
    clad_inner_temperature_map_c: np.ndarray
    fuel_centerline_temperature_map_c: np.ndarray


@dataclass(frozen=True)
class _ChannelState:
    bulk_temperature_c: np.ndarray
    clad_outer_temperature_c: np.ndarray
    clad_inner_temperature_c: np.ndarray
    fuel_centerline_temperature_c: np.ndarray
    outlet_temperature_c: float
    bulk_average_temperature_c: float
    peak_linear_power_w_m: float
    max_clad_outer_temperature_c: float
    max_clad_inner_temperature_c: float
    max_fuel_centerline_temperature_c: float
    representative_fuel_heat_capacity_j_kgk: float
    heat_transfer_coefficient_w_m2k: float
    reynolds_number: float
    peclet_number: float
    velocity_m_s: float


def _effective_sodium_properties(inputs: DesignInputs, temperature_c: float) -> tuple[float, float, float, float]:
    return (
        inputs.sodium_density_kg_m3_at(temperature_c),
        inputs.sodium_cp_j_kgk_at(temperature_c),
        inputs.sodium_thermal_conductivity_w_mk_at(temperature_c),
        inputs.sodium_viscosity_pa_s_at(temperature_c),
    )


def _modified_schad_nusselt_number(inputs: DesignInputs, peclet_number: float) -> float:
    pitch_to_diameter = inputs.pitch_to_diameter
    if pitch_to_diameter <= 0.0:
        raise ThermalConstraintError("Pitch-to-diameter ratio must be positive.")
    if peclet_number <= 0.0:
        raise ThermalConstraintError("Peclet number must be positive.")

    geometry_factor = -16.15 + 24.96 * pitch_to_diameter - 8.55 * pitch_to_diameter**2
    if geometry_factor <= 0.0:
        raise ThermalConstraintError(
            "Modified Schad Nusselt correlation produced a nonpositive geometry factor. "
            "Check the pitch-to-diameter ratio."
        )
    if peclet_number <= 150.0:
        return 4.496 * geometry_factor
    return geometry_factor * peclet_number**0.3


def _average_channel_linear_power_w_m(inputs: DesignInputs, geometry: GeometrySummary) -> float:
    core_height_m = geometry.active_height_cm / 100.0
    return inputs.thermal_power_w / (geometry.packed_element_count * core_height_m)


def _sodium_temperature_from_enthalpy_j_kg(inputs: DesignInputs, target_enthalpy_j_kg: float) -> float:
    lower_temperature_c = 371.0 - 273.15
    upper_temperature_c = 1200.0 - 273.15
    lower_enthalpy_j_kg = inputs.sodium_enthalpy_j_kg_at(lower_temperature_c)
    upper_enthalpy_j_kg = inputs.sodium_enthalpy_j_kg_at(upper_temperature_c)
    if target_enthalpy_j_kg <= lower_enthalpy_j_kg:
        return lower_temperature_c
    if target_enthalpy_j_kg >= upper_enthalpy_j_kg:
        return upper_temperature_c

    lower_bound = lower_temperature_c
    upper_bound = upper_temperature_c
    for _ in range(60):
        midpoint = 0.5 * (lower_bound + upper_bound)
        midpoint_enthalpy_j_kg = inputs.sodium_enthalpy_j_kg_at(midpoint)
        if midpoint_enthalpy_j_kg < target_enthalpy_j_kg:
            lower_bound = midpoint
        else:
            upper_bound = midpoint
    return 0.5 * (lower_bound + upper_bound)


def _solve_fuel_centerline_temperature_c(
    inputs: DesignInputs,
    clad_inner_temperature_c: np.ndarray | float,
    linear_power_w_m: np.ndarray | float,
) -> np.ndarray:
    clad_inner_temperature_c = np.asarray(clad_inner_temperature_c, dtype=float)
    linear_power_w_m = np.asarray(linear_power_w_m, dtype=float)
    initial_fuel_thermal_conductivity_w_mk = np.vectorize(inputs.fuel_thermal_conductivity_w_mk_at)(
        clad_inner_temperature_c
    )
    fuel_centerline_temperature_c = clad_inner_temperature_c + linear_power_w_m / (
        4.0 * np.pi * initial_fuel_thermal_conductivity_w_mk
    )

    for _ in range(12):
        representative_fuel_temperature_c = 0.5 * (clad_inner_temperature_c + fuel_centerline_temperature_c)
        fuel_thermal_conductivity_w_mk = np.vectorize(inputs.fuel_thermal_conductivity_w_mk_at)(
            representative_fuel_temperature_c
        )
        updated_temperature_c = clad_inner_temperature_c + linear_power_w_m / (
            4.0 * np.pi * fuel_thermal_conductivity_w_mk
        )
        if np.max(np.abs(updated_temperature_c - fuel_centerline_temperature_c)) < 1.0e-6:
            fuel_centerline_temperature_c = updated_temperature_c
            break
        fuel_centerline_temperature_c = updated_temperature_c

    return fuel_centerline_temperature_c


def _representative_fuel_heat_capacity_j_kgk(
    inputs: DesignInputs,
    clad_inner_temperature_c: np.ndarray | float,
    fuel_centerline_temperature_c: np.ndarray | float,
) -> float:
    representative_fuel_temperature_c = 0.5 * (
        np.asarray(clad_inner_temperature_c, dtype=float) + np.asarray(fuel_centerline_temperature_c, dtype=float)
    )
    fuel_heat_capacity_j_kgk = np.vectorize(inputs.fuel_cp_j_kgk_at)(representative_fuel_temperature_c)
    return float(np.mean(fuel_heat_capacity_j_kgk))


def _build_axial_power_shape(inputs: DesignInputs, geometry: GeometrySummary, axial_position_m: np.ndarray) -> np.ndarray:
    delta_extrapolation_m = inputs.extrapolation_distance_cm / 100.0
    extrapolated_height_m = geometry.extrapolated_height_cm / 100.0
    axial_shape = np.sin(np.pi * (axial_position_m + delta_extrapolation_m) / extrapolated_height_m)
    average_value = np.trapezoid(axial_shape, axial_position_m) / (geometry.active_height_cm / 100.0)
    return axial_shape / average_value


def _build_radial_peaking_factors(geometry: GeometrySummary) -> tuple[np.ndarray, np.ndarray]:
    centers_cm = generate_fuel_element_centers_cm(geometry)
    radial_distance_cm = np.sqrt(centers_cm[:, 0] ** 2 + centers_cm[:, 1] ** 2)
    radial_shape = j0(2.405 * radial_distance_cm / geometry.extrapolated_radius_cm)
    radial_peaking_factors = radial_shape / np.mean(radial_shape)
    return centers_cm, radial_peaking_factors


def _build_radial_peaking_map(geometry: GeometrySummary, radial_position_cm: np.ndarray) -> np.ndarray:
    radial_shape_map = j0(2.405 * radial_position_cm / geometry.extrapolated_radius_cm)
    channel_centers_cm, _ = _build_radial_peaking_factors(geometry)
    center_radial_distance_cm = np.sqrt(channel_centers_cm[:, 0] ** 2 + channel_centers_cm[:, 1] ** 2)
    normalization = float(np.mean(j0(2.405 * center_radial_distance_cm / geometry.extrapolated_radius_cm)))
    return radial_shape_map / normalization


def _build_temperature_maps(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    axial_position_m: np.ndarray,
    average_linear_power_profile_w_m: np.ndarray,
    mass_flow_per_channel_kg_s: float,
    rod_outer_radius_m: float,
    fuel_radius_m: float,
    hydraulic_diameter_m: float,
    flow_area_channel_m2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    radial_position_cm = np.linspace(0.0, geometry.core_radius_cm, 160)
    radial_peaking_map = _build_radial_peaking_map(geometry, radial_position_cm)

    average_bulk_temperature_c = _integrate_bulk_temperature(
        inputs.inlet_temperature_c,
        average_linear_power_profile_w_m,
        axial_position_m,
        mass_flow_per_channel_kg_s,
        inputs,
    )
    representative_temperature_c = float(np.mean(average_bulk_temperature_c))
    density, sodium_cp, thermal_conductivity, viscosity = _effective_sodium_properties(
        inputs,
        representative_temperature_c,
    )
    velocity_m_s = mass_flow_per_channel_kg_s / (density * flow_area_channel_m2)
    reynolds_number = density * velocity_m_s * hydraulic_diameter_m / viscosity
    prandtl_number = sodium_cp * viscosity / thermal_conductivity
    peclet_number = reynolds_number * prandtl_number
    nusselt_number = _modified_schad_nusselt_number(inputs, peclet_number)
    heat_transfer_coefficient_w_m2k = nusselt_number * thermal_conductivity / hydraulic_diameter_m

    linear_power_map_w_m = np.outer(radial_peaking_map, average_linear_power_profile_w_m)
    bulk_temperature_map_c = np.vstack(
        [
            _integrate_bulk_temperature(
                inputs.inlet_temperature_c,
                linear_power_profile_row_w_m,
                axial_position_m,
                mass_flow_per_channel_kg_s,
                inputs,
            )
            for linear_power_profile_row_w_m in linear_power_map_w_m
        ]
    )
    clad_outer_temperature_map_c = bulk_temperature_map_c + linear_power_map_w_m / (
        2.0 * np.pi * rod_outer_radius_m * heat_transfer_coefficient_w_m2k
    )
    clad_inner_temperature_map_c = clad_outer_temperature_map_c + linear_power_map_w_m * np.log(
        rod_outer_radius_m / fuel_radius_m
    ) / (2.0 * np.pi * inputs.clad_thermal_conductivity_w_mk)
    fuel_centerline_temperature_map_c = _solve_fuel_centerline_temperature_c(
        inputs,
        clad_inner_temperature_map_c,
        linear_power_map_w_m,
    )
    return (
        radial_position_cm,
        bulk_temperature_map_c,
        clad_outer_temperature_map_c,
        clad_inner_temperature_map_c,
        fuel_centerline_temperature_map_c,
    )


def _integrate_bulk_temperature(
    inlet_temperature_c: float,
    linear_power_profile_w_m: np.ndarray,
    axial_position_m: np.ndarray,
    mass_flow_per_channel_kg_s: float,
    inputs: DesignInputs,
) -> np.ndarray:
    bulk_temperature_c = np.zeros_like(axial_position_m)
    bulk_temperature_c[0] = inlet_temperature_c
    bulk_enthalpy_j_kg = inputs.sodium_enthalpy_j_kg_at(inlet_temperature_c)
    dz_m = np.diff(axial_position_m)
    segment_heat_w = 0.5 * (linear_power_profile_w_m[:-1] + linear_power_profile_w_m[1:]) * dz_m
    for index, heat_added_w in enumerate(segment_heat_w, start=1):
        bulk_enthalpy_j_kg += heat_added_w / mass_flow_per_channel_kg_s
        bulk_temperature_c[index] = _sodium_temperature_from_enthalpy_j_kg(inputs, bulk_enthalpy_j_kg)
    return bulk_temperature_c


def calculate_coolant_velocity_m_s(
    mass_flow_per_channel_kg_s: float,
    sodium_density_kg_m3: float,
    flow_area_channel_m2: float,
) -> float:
    return mass_flow_per_channel_kg_s / (sodium_density_kg_m3 * flow_area_channel_m2)


def _solve_mass_flow_for_target_velocity(
    inputs: DesignInputs,
    axial_position_m: np.ndarray,
    average_linear_power_profile_w_m: np.ndarray,
    rod_outer_radius_m: float,
    fuel_radius_m: float,
    hydraulic_diameter_m: float,
    flow_area_channel_m2: float,
) -> float:
    if inputs.coolant_velocity_m_s is None:
        raise ValueError("coolant_velocity_m_s must be set before solving for target velocity")
    if inputs.coolant_velocity_m_s <= 0.0:
        raise ThermalConstraintError("Coolant velocity must be positive.")

    representative_density_kg_m3 = inputs.sodium_density_kg_m3_at(inputs.representative_neutronics_sodium_temperature_c)
    mass_flow_per_channel_kg_s = inputs.coolant_velocity_m_s * representative_density_kg_m3 * flow_area_channel_m2
    for _ in range(30):
        average_state = _build_channel_state(
            inputs,
            axial_position_m,
            average_linear_power_profile_w_m,
            mass_flow_per_channel_kg_s,
            rod_outer_radius_m,
            fuel_radius_m,
            hydraulic_diameter_m,
            flow_area_channel_m2,
        )
        if abs(average_state.velocity_m_s - inputs.coolant_velocity_m_s) <= 1.0e-5:
            break
        mass_flow_per_channel_kg_s *= inputs.coolant_velocity_m_s / average_state.velocity_m_s

    return mass_flow_per_channel_kg_s


def _build_channel_state(
    inputs: DesignInputs,
    axial_position_m: np.ndarray,
    linear_power_profile_w_m: np.ndarray,
    mass_flow_per_channel_kg_s: float,
    rod_outer_radius_m: float,
    fuel_radius_m: float,
    hydraulic_diameter_m: float,
    flow_area_channel_m2: float,
) -> _ChannelState:
    bulk_temperature_c = _integrate_bulk_temperature(
        inputs.inlet_temperature_c,
        linear_power_profile_w_m,
        axial_position_m,
        mass_flow_per_channel_kg_s,
        inputs,
    )
    representative_temperature_c = float(np.mean(bulk_temperature_c))
    density, sodium_cp, thermal_conductivity, viscosity = _effective_sodium_properties(
        inputs,
        representative_temperature_c,
    )
    velocity_m_s = calculate_coolant_velocity_m_s(
        mass_flow_per_channel_kg_s,
        density,
        flow_area_channel_m2,
    )
    reynolds_number = density * velocity_m_s * hydraulic_diameter_m / viscosity
    prandtl_number = sodium_cp * viscosity / thermal_conductivity
    peclet_number = reynolds_number * prandtl_number
    nusselt_number = _modified_schad_nusselt_number(inputs, peclet_number)
    heat_transfer_coefficient_w_m2k = nusselt_number * thermal_conductivity / hydraulic_diameter_m
    clad_outer_temperature_c = bulk_temperature_c + linear_power_profile_w_m / (
        2.0 * np.pi * rod_outer_radius_m * heat_transfer_coefficient_w_m2k
    )
    clad_inner_temperature_c = clad_outer_temperature_c + linear_power_profile_w_m * np.log(
        rod_outer_radius_m / fuel_radius_m
    ) / (2.0 * np.pi * inputs.clad_thermal_conductivity_w_mk)
    fuel_centerline_temperature_c = _solve_fuel_centerline_temperature_c(
        inputs,
        clad_inner_temperature_c,
        linear_power_profile_w_m,
    )
    representative_fuel_heat_capacity_j_kgk = _representative_fuel_heat_capacity_j_kgk(
        inputs,
        clad_inner_temperature_c,
        fuel_centerline_temperature_c,
    )

    return _ChannelState(
        bulk_temperature_c=bulk_temperature_c,
        clad_outer_temperature_c=clad_outer_temperature_c,
        clad_inner_temperature_c=clad_inner_temperature_c,
        fuel_centerline_temperature_c=fuel_centerline_temperature_c,
        outlet_temperature_c=float(bulk_temperature_c[-1]),
        bulk_average_temperature_c=float(np.mean(bulk_temperature_c)),
        peak_linear_power_w_m=float(np.max(linear_power_profile_w_m)),
        max_clad_outer_temperature_c=float(np.max(clad_outer_temperature_c)),
        max_clad_inner_temperature_c=float(np.max(clad_inner_temperature_c)),
        max_fuel_centerline_temperature_c=float(np.max(fuel_centerline_temperature_c)),
        representative_fuel_heat_capacity_j_kgk=representative_fuel_heat_capacity_j_kgk,
        heat_transfer_coefficient_w_m2k=float(heat_transfer_coefficient_w_m2k),
        reynolds_number=float(reynolds_number),
        peclet_number=float(peclet_number),
        velocity_m_s=float(velocity_m_s),
    )


def _solve_mass_flow_per_channel(
    inputs: DesignInputs,
    axial_position_m: np.ndarray,
    hottest_linear_power_profile_w_m: np.ndarray,
    rod_outer_radius_m: float,
    fuel_radius_m: float,
    hydraulic_diameter_m: float,
    flow_area_channel_m2: float,
    minimum_achievable_hottest_fuel_centerline_c: float | None,
) -> float:
    hottest_channel_power_w = float(np.trapezoid(hottest_linear_power_profile_w_m, axial_position_m))
    delta_t_limit_c = inputs.maximum_hot_channel_outlet_temperature_c - inputs.inlet_temperature_c
    if delta_t_limit_c <= 0.0:
        raise ThermalConstraintError(
            "Maximum hottest-channel outlet temperature must be above the inlet temperature."
        )
    if inputs.maximum_fuel_centerline_temperature_c <= inputs.inlet_temperature_c:
        raise ThermalConstraintError(
            "Maximum fuel centerline temperature must be above the inlet temperature."
        )
    if (
        minimum_achievable_hottest_fuel_centerline_c is not None
        and minimum_achievable_hottest_fuel_centerline_c > inputs.maximum_fuel_centerline_temperature_c
    ):
        raise ThermalConstraintError(
            "Unable to satisfy the fuel centerline temperature limit with the current geometry, power density, and material properties. "
            f"The minimum achievable hottest fuel centerline temperature is {minimum_achievable_hottest_fuel_centerline_c:.1f} C."
        )

    outlet_limit_enthalpy_j_kg = inputs.sodium_enthalpy_j_kg_at(inputs.maximum_hot_channel_outlet_temperature_c)
    inlet_enthalpy_j_kg = inputs.sodium_enthalpy_j_kg_at(inputs.inlet_temperature_c)
    delta_h_limit_j_kg = outlet_limit_enthalpy_j_kg - inlet_enthalpy_j_kg
    if delta_h_limit_j_kg <= 0.0:
        raise ThermalConstraintError(
            "Maximum hottest-channel outlet temperature must imply a positive sodium enthalpy rise."
        )
    lower_bound = hottest_channel_power_w / delta_h_limit_j_kg
    upper_bound = lower_bound
    max_bracketing_iterations = 80
    max_mass_flow_per_channel_kg_s = 10.0

    hottest_state = _build_channel_state(
        inputs,
        axial_position_m,
        hottest_linear_power_profile_w_m,
        upper_bound,
        rod_outer_radius_m,
        fuel_radius_m,
        hydraulic_diameter_m,
        flow_area_channel_m2,
    )
    bracket_iterations = 0
    while hottest_state.max_fuel_centerline_temperature_c > inputs.maximum_fuel_centerline_temperature_c:
        if bracket_iterations >= max_bracketing_iterations or upper_bound >= max_mass_flow_per_channel_kg_s:
            raise ThermalConstraintError(
                "Unable to satisfy the fuel centerline temperature limit with the current geometry, power density, and material properties."
            )
        upper_bound *= 1.2
        hottest_state = _build_channel_state(
            inputs,
            axial_position_m,
            hottest_linear_power_profile_w_m,
            upper_bound,
            rod_outer_radius_m,
            fuel_radius_m,
            hydraulic_diameter_m,
            flow_area_channel_m2,
        )
        bracket_iterations += 1

    for _ in range(60):
        midpoint = 0.5 * (lower_bound + upper_bound)
        hottest_state = _build_channel_state(
            inputs,
            axial_position_m,
            hottest_linear_power_profile_w_m,
            midpoint,
            rod_outer_radius_m,
            fuel_radius_m,
            hydraulic_diameter_m,
            flow_area_channel_m2,
        )
        if hottest_state.max_fuel_centerline_temperature_c > inputs.maximum_fuel_centerline_temperature_c:
            lower_bound = midpoint
        else:
            upper_bound = midpoint

    return upper_bound


def evaluate_thermal_design(
    inputs: DesignInputs,
    geometry: GeometrySummary,
    xs: HomogenizedXS,
    actual_flux: np.ndarray,
) -> ThermalResults:
    core_height_m = geometry.active_height_cm / 100.0
    rod_outer_radius_m = geometry.rod_outer_radius_cm / 100.0
    fuel_radius_m = geometry.fuel_radius_cm / 100.0
    flow_area_channel_m2 = geometry.unit_cell_coolant_area_cm2 / 10000.0
    wetted_perimeter_m = 2.0 * np.pi * rod_outer_radius_m
    hydraulic_diameter_m = 4.0 * flow_area_channel_m2 / wetted_perimeter_m

    axial_position_m = np.linspace(0.0, core_height_m, 200)
    axial_power_shape = _build_axial_power_shape(inputs, geometry, axial_position_m)
    channel_centers_cm, radial_peaking_factors = _build_radial_peaking_factors(geometry)
    hottest_channel_index = int(np.argmax(radial_peaking_factors))
    hottest_channel_radius_cm = float(np.sqrt(np.sum(channel_centers_cm[hottest_channel_index] ** 2)))
    hottest_radial_peaking_factor = float(radial_peaking_factors[hottest_channel_index])

    average_core_fission_rate_density_cm3_s = float(np.dot(xs.sigma_f_cm_inv, actual_flux))
    average_core_power_density_w_cm3 = average_core_fission_rate_density_cm3_s * inputs.fission_energy_j
    average_linear_power_w_m = _average_channel_linear_power_w_m(inputs, geometry)

    average_linear_power_profile_w_m = average_linear_power_w_m * axial_power_shape
    hottest_linear_power_profile_w_m = average_linear_power_w_m * hottest_radial_peaking_factor * axial_power_shape
    (
        _minimum_axial_position_m,
        _minimum_axial_power_shape,
        _minimum_average_linear_power_w_m,
        _minimum_rod_outer_radius_m,
        _minimum_fuel_radius_m,
        minimum_achievable_hottest_fuel_centerline_c,
    ) = _calculate_minimum_achievable_hottest_fuel_centerline_c(inputs, geometry, xs, actual_flux)

    thermal_sizing_mode = "fixed_velocity" if inputs.coolant_velocity_m_s is not None else "constraint_sized"
    if inputs.coolant_velocity_m_s is None:
        mass_flow_per_channel_kg_s = _solve_mass_flow_per_channel(
            inputs,
            axial_position_m,
            hottest_linear_power_profile_w_m,
            rod_outer_radius_m,
            fuel_radius_m,
            hydraulic_diameter_m,
            flow_area_channel_m2,
            minimum_achievable_hottest_fuel_centerline_c,
        )
    else:
        mass_flow_per_channel_kg_s = _solve_mass_flow_for_target_velocity(
            inputs,
            axial_position_m,
            average_linear_power_profile_w_m,
            rod_outer_radius_m,
            fuel_radius_m,
            hydraulic_diameter_m,
            flow_area_channel_m2,
        )
    total_mass_flow_kg_s = mass_flow_per_channel_kg_s * geometry.packed_element_count
    average_state = _build_channel_state(
        inputs,
        axial_position_m,
        average_linear_power_profile_w_m,
        mass_flow_per_channel_kg_s,
        rod_outer_radius_m,
        fuel_radius_m,
        hydraulic_diameter_m,
        flow_area_channel_m2,
    )
    hottest_state = _build_channel_state(
        inputs,
        axial_position_m,
        hottest_linear_power_profile_w_m,
        mass_flow_per_channel_kg_s,
        rod_outer_radius_m,
        fuel_radius_m,
        hydraulic_diameter_m,
        flow_area_channel_m2,
    )

    average_channel = ChannelSummary(
        linear_power_w_m=average_linear_power_w_m,
        peak_linear_power_w_m=average_state.peak_linear_power_w_m,
        bulk_average_temperature_c=average_state.bulk_average_temperature_c,
        outlet_temperature_c=average_state.outlet_temperature_c,
        representative_fuel_heat_capacity_j_kgk=average_state.representative_fuel_heat_capacity_j_kgk,
        heat_transfer_coefficient_w_m2k=average_state.heat_transfer_coefficient_w_m2k,
        reynolds_number=average_state.reynolds_number,
        peclet_number=average_state.peclet_number,
        hydraulic_diameter_m=float(hydraulic_diameter_m),
        velocity_m_s=average_state.velocity_m_s,
        radial_peaking_factor=1.0,
        max_clad_outer_temperature_c=average_state.max_clad_outer_temperature_c,
        max_clad_inner_temperature_c=average_state.max_clad_inner_temperature_c,
        max_fuel_centerline_temperature_c=average_state.max_fuel_centerline_temperature_c,
    )
    hottest_channel = ChannelSummary(
        linear_power_w_m=average_linear_power_w_m * hottest_radial_peaking_factor,
        peak_linear_power_w_m=hottest_state.peak_linear_power_w_m,
        bulk_average_temperature_c=hottest_state.bulk_average_temperature_c,
        outlet_temperature_c=hottest_state.outlet_temperature_c,
        representative_fuel_heat_capacity_j_kgk=hottest_state.representative_fuel_heat_capacity_j_kgk,
        heat_transfer_coefficient_w_m2k=hottest_state.heat_transfer_coefficient_w_m2k,
        reynolds_number=hottest_state.reynolds_number,
        peclet_number=hottest_state.peclet_number,
        hydraulic_diameter_m=float(hydraulic_diameter_m),
        velocity_m_s=hottest_state.velocity_m_s,
        radial_peaking_factor=hottest_radial_peaking_factor,
        max_clad_outer_temperature_c=hottest_state.max_clad_outer_temperature_c,
        max_clad_inner_temperature_c=hottest_state.max_clad_inner_temperature_c,
        max_fuel_centerline_temperature_c=hottest_state.max_fuel_centerline_temperature_c,
    )
    average_channel_outlet_margin_c = inputs.average_outlet_temperature_c - average_channel.outlet_temperature_c
    hottest_channel_outlet_margin_c = (
        inputs.maximum_hot_channel_outlet_temperature_c - hottest_channel.outlet_temperature_c
    )
    hottest_fuel_centerline_margin_c = (
        inputs.maximum_fuel_centerline_temperature_c - hottest_channel.max_fuel_centerline_temperature_c
    )
    minimum_achievable_hottest_fuel_centerline_margin_c = (
        inputs.maximum_fuel_centerline_temperature_c - minimum_achievable_hottest_fuel_centerline_c
    )
    outlet_constraint_gap_c = abs(hottest_channel_outlet_margin_c)
    fuel_constraint_gap_c = abs(hottest_fuel_centerline_margin_c)
    limiting_constraint = "fuel_centerline" if fuel_constraint_gap_c <= outlet_constraint_gap_c else "outlet_temperature"
    coolant_velocity_margin_m_s = None
    if inputs.coolant_velocity_m_s is not None:
        coolant_velocity_margin_m_s = inputs.coolant_velocity_m_s - average_channel.velocity_m_s
    coolant_heat_removal_w = total_mass_flow_kg_s * (
        inputs.sodium_enthalpy_j_kg_at(average_channel.outlet_temperature_c)
        - inputs.sodium_enthalpy_j_kg_at(inputs.inlet_temperature_c)
    )
    coolant_heat_balance_error_fraction = (coolant_heat_removal_w - inputs.thermal_power_w) / inputs.thermal_power_w
    (
        radial_position_cm,
        bulk_temperature_map_c,
        clad_outer_temperature_map_c,
        clad_inner_temperature_map_c,
        fuel_centerline_temperature_map_c,
    ) = _build_temperature_maps(
        inputs,
        geometry,
        axial_position_m,
        average_linear_power_profile_w_m,
        mass_flow_per_channel_kg_s,
        rod_outer_radius_m,
        fuel_radius_m,
        hydraulic_diameter_m,
        flow_area_channel_m2,
    )

    return ThermalResults(
        total_mass_flow_kg_s=float(total_mass_flow_kg_s),
        mass_flow_per_channel_kg_s=float(mass_flow_per_channel_kg_s),
        average_core_power_density_w_cm3=float(average_core_power_density_w_cm3),
        coolant_heat_removal_w=float(coolant_heat_removal_w),
        coolant_heat_balance_error_fraction=float(coolant_heat_balance_error_fraction),
        thermal_sizing_mode=thermal_sizing_mode,
        coolant_velocity_target_m_s=inputs.coolant_velocity_m_s,
        coolant_velocity_margin_m_s=coolant_velocity_margin_m_s,
        average_channel=average_channel,
        hottest_channel=hottest_channel,
        hottest_channel_radius_cm=hottest_channel_radius_cm,
        average_channel_outlet_target_c=float(inputs.average_outlet_temperature_c),
        average_channel_outlet_margin_c=float(average_channel_outlet_margin_c),
        hottest_channel_outlet_limit_c=float(inputs.maximum_hot_channel_outlet_temperature_c),
        hottest_channel_outlet_margin_c=float(hottest_channel_outlet_margin_c),
        hottest_channel_outlet_within_limit=bool(hottest_channel_outlet_margin_c >= 0.0),
        hottest_fuel_centerline_limit_c=float(inputs.maximum_fuel_centerline_temperature_c),
        hottest_fuel_centerline_margin_c=float(hottest_fuel_centerline_margin_c),
        hottest_fuel_centerline_within_limit=bool(hottest_fuel_centerline_margin_c >= 0.0),
        minimum_achievable_hottest_fuel_centerline_c=minimum_achievable_hottest_fuel_centerline_c,
        minimum_achievable_hottest_fuel_centerline_margin_c=minimum_achievable_hottest_fuel_centerline_margin_c,
        limiting_constraint=limiting_constraint,
        radial_position_cm=radial_position_cm,
        axial_position_m=axial_position_m,
        axial_power_shape=axial_power_shape,
        average_bulk_temperature_c=average_state.bulk_temperature_c,
        hottest_bulk_temperature_c=hottest_state.bulk_temperature_c,
        hottest_clad_outer_temperature_c=hottest_state.clad_outer_temperature_c,
        hottest_clad_inner_temperature_c=hottest_state.clad_inner_temperature_c,
        hottest_fuel_centerline_temperature_c=hottest_state.fuel_centerline_temperature_c,
        bulk_temperature_map_c=bulk_temperature_map_c,
        clad_outer_temperature_map_c=clad_outer_temperature_map_c,
        clad_inner_temperature_map_c=clad_inner_temperature_map_c,
        fuel_centerline_temperature_map_c=fuel_centerline_temperature_map_c,
    )
