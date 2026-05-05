import csv
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon

from rdp_model.geometry import build_geometry, generate_fuel_element_centers_cm
from rdp_model.inputs import DesignInputs
from rdp_model.neutronics import (
    build_dimension_sensitivities,
    build_enrichment_sweep,
    find_target_enrichment,
    homogenize_cross_sections,
    power_normalize_flux,
    save_multigroup_flux_heatmap,
    solve_keff,
    summarize_group_flux,
)
from rdp_model.thermal_hydraulics import evaluate_thermal_design
from rdp_model.thermal_hydraulics import ThermalConstraintError
from rdp_model.xs_data import GROUPS, LOWER_ENERGY_LABELS


@dataclass(frozen=True)
class BurnupHistory:
    years: np.ndarray
    burnup_mwd_per_kg_hm: np.ndarray
    fima_percent: np.ndarray
    depleted_u235_atom_fraction: np.ndarray
    estimated_porosity_fraction: np.ndarray
    keff: np.ndarray
    total_mass_flow_kg_s: np.ndarray
    hottest_channel_outlet_temperature_c: np.ndarray
    hottest_fuel_centerline_temperature_c: np.ndarray
    heat_transfer_coefficient_w_m2k: np.ndarray
    thermal_feasible: np.ndarray

    @property
    def first_infeasible_year(self) -> float | None:
        infeasible_indices = np.where(~self.thermal_feasible)[0]
        if infeasible_indices.size == 0:
            return None
        return float(self.years[int(infeasible_indices[0])])


def _solve_coupled_state_for_enrichment(
    inputs: DesignInputs,
    geometry,
    enrichment_atom_fraction: float,
    max_iterations: int = 8,
    temperature_tolerance_c: float = 0.5,
):
    coupled_inputs = inputs
    for _ in range(max_iterations):
        xs = homogenize_cross_sections(coupled_inputs, geometry, enrichment_atom_fraction)
        result = solve_keff(xs)
        actual_flux = power_normalize_flux(coupled_inputs, geometry, xs, result)
        state_inputs = replace(
            coupled_inputs,
            base_fission_gas_porosity_fraction=xs.burnup_state.estimated_fission_gas_porosity_fraction,
        )
        thermal_results = evaluate_thermal_design(state_inputs, geometry, xs, actual_flux)
        solved_average_coolant_temperature_c = thermal_results.average_channel.bulk_average_temperature_c
        if (
            abs(
                solved_average_coolant_temperature_c
                - coupled_inputs.representative_neutronics_sodium_temperature_c
            )
            <= temperature_tolerance_c
        ):
            return state_inputs, xs, result, actual_flux, thermal_results
        coupled_inputs = replace(
            coupled_inputs,
            neutronics_sodium_temperature_c_override=solved_average_coolant_temperature_c,
        )

    xs = homogenize_cross_sections(coupled_inputs, geometry, enrichment_atom_fraction)
    result = solve_keff(xs)
    actual_flux = power_normalize_flux(coupled_inputs, geometry, xs, result)
    state_inputs = replace(
        coupled_inputs,
        base_fission_gas_porosity_fraction=xs.burnup_state.estimated_fission_gas_porosity_fraction,
    )
    thermal_results = evaluate_thermal_design(state_inputs, geometry, xs, actual_flux)
    return state_inputs, xs, result, actual_flux, thermal_results


def _solve_coupled_design(inputs: DesignInputs, geometry, max_iterations: int = 8, temperature_tolerance_c: float = 0.5):
    coupled_inputs = inputs
    print(f"Solving coupled neutronics and thermal-hydraulics design (max {max_iterations} iterations)...")
    for iteration in range(max_iterations):
        print(f"  Iteration {iteration + 1}: sweeping enrichment and solving k_eff...")
        sweep = build_enrichment_sweep(coupled_inputs, geometry)
        xs, result = find_target_enrichment(coupled_inputs, geometry, sweep)
        actual_flux = power_normalize_flux(coupled_inputs, geometry, xs, result)
        state_inputs = replace(
            coupled_inputs,
            base_fission_gas_porosity_fraction=xs.burnup_state.estimated_fission_gas_porosity_fraction,
        )
        print(f"  Iteration {iteration + 1}: evaluating thermal feedback...")
        thermal_results = evaluate_thermal_design(state_inputs, geometry, xs, actual_flux)
        solved_average_coolant_temperature_c = thermal_results.average_channel.bulk_average_temperature_c
        
        diff = abs(solved_average_coolant_temperature_c - coupled_inputs.representative_neutronics_sodium_temperature_c)
        print(f"  Iteration {iteration + 1}: temperature difference = {diff:.2f} C")

        if diff <= temperature_tolerance_c:
            print("  Design converged.")
            return state_inputs, xs, result, actual_flux, thermal_results, sweep
        coupled_inputs = replace(
            coupled_inputs,
            neutronics_sodium_temperature_c_override=solved_average_coolant_temperature_c,
        )

    print("  Design failed to reach tolerance but maximum iterations reached.")
    sweep = build_enrichment_sweep(coupled_inputs, geometry)
    xs, result = find_target_enrichment(coupled_inputs, geometry, sweep)
    actual_flux = power_normalize_flux(coupled_inputs, geometry, xs, result)
    state_inputs = replace(
        coupled_inputs,
        base_fission_gas_porosity_fraction=xs.burnup_state.estimated_fission_gas_porosity_fraction,
    )
    thermal_results = evaluate_thermal_design(state_inputs, geometry, xs, actual_flux)
    return state_inputs, xs, result, actual_flux, thermal_results, sweep


def build_burnup_history(inputs: DesignInputs, geometry, fresh_enrichment_atom_fraction: float) -> BurnupHistory:
    point_count = max(int(inputs.burnup_plot_points), 2)
    end_year = max(float(inputs.burnup_plot_max_years), float(inputs.operating_years))
    years = np.linspace(0.0, end_year, point_count)

    burnup_mwd_per_kg_hm = np.empty_like(years)
    fima_percent = np.empty_like(years)
    depleted_u235_atom_fraction = np.empty_like(years)
    estimated_porosity_fraction = np.empty_like(years)
    keff = np.empty_like(years)
    total_mass_flow_kg_s = np.full_like(years, np.nan)
    hottest_channel_outlet_temperature_c = np.full_like(years, np.nan)
    hottest_fuel_centerline_temperature_c = np.full_like(years, np.nan)
    heat_transfer_coefficient_w_m2k = np.full_like(years, np.nan)
    thermal_feasible = np.zeros(years.shape, dtype=bool)

    print(f"Building burnup history across {point_count} points...")
    for index, operating_years in enumerate(years):
        print(f"  Burnup point {index + 1}/{point_count}: time = {operating_years:.2f} y", end="\r")
        interval_inputs = replace(inputs, operating_years=float(operating_years))
        try:
            state_inputs_interval, xs_interval, result_interval, actual_flux_interval, thermal_results_interval = (
                _solve_coupled_state_for_enrichment(interval_inputs, geometry, fresh_enrichment_atom_fraction)
            )
        except ThermalConstraintError:
            xs_interval = homogenize_cross_sections(interval_inputs, geometry, fresh_enrichment_atom_fraction)
            result_interval = solve_keff(xs_interval)
            actual_flux_interval = power_normalize_flux(interval_inputs, geometry, xs_interval, result_interval)
            state_inputs_interval = replace(
                interval_inputs,
                base_fission_gas_porosity_fraction=xs_interval.burnup_state.estimated_fission_gas_porosity_fraction,
            )
            thermal_results_interval = None

        burnup_mwd_per_kg_hm[index] = xs_interval.burnup_state.burnup_mwd_per_kg_hm
        fima_percent[index] = xs_interval.burnup_state.fima_percent
        depleted_u235_atom_fraction[index] = xs_interval.depleted_enrichment_atom_fraction
        estimated_porosity_fraction[index] = xs_interval.burnup_state.estimated_fission_gas_porosity_fraction
        keff[index] = result_interval.keff

        if thermal_results_interval is None:
            continue

        thermal_feasible[index] = (
            thermal_results_interval.hottest_channel_outlet_within_limit
            and thermal_results_interval.hottest_fuel_centerline_within_limit
        )
        total_mass_flow_kg_s[index] = thermal_results_interval.total_mass_flow_kg_s
        hottest_channel_outlet_temperature_c[index] = thermal_results_interval.hottest_channel.outlet_temperature_c
        hottest_fuel_centerline_temperature_c[index] = (
            thermal_results_interval.hottest_channel.max_fuel_centerline_temperature_c
        )
        heat_transfer_coefficient_w_m2k[index] = (
            thermal_results_interval.hottest_channel.heat_transfer_coefficient_w_m2k
        )
    print("")

    return BurnupHistory(
        years=years,
        burnup_mwd_per_kg_hm=burnup_mwd_per_kg_hm,
        fima_percent=fima_percent,
        depleted_u235_atom_fraction=depleted_u235_atom_fraction,
        estimated_porosity_fraction=estimated_porosity_fraction,
        keff=keff,
        total_mass_flow_kg_s=total_mass_flow_kg_s,
        hottest_channel_outlet_temperature_c=hottest_channel_outlet_temperature_c,
        hottest_fuel_centerline_temperature_c=hottest_fuel_centerline_temperature_c,
        heat_transfer_coefficient_w_m2k=heat_transfer_coefficient_w_m2k,
        thermal_feasible=thermal_feasible,
    )


def _add_burnup_reference_markers(axis, inputs: DesignInputs, burnup_history: BurnupHistory) -> None:
    if burnup_history.years[-1] > 0.0:
        axis.axvline(inputs.operating_years, color="#6c757d", linestyle=":", linewidth=1.2)
    first_infeasible_year = burnup_history.first_infeasible_year
    if first_infeasible_year is not None:
        axis.axvline(first_infeasible_year, color="#bc4749", linestyle="--", linewidth=1.2)


def save_burnup_state_plot(output_dir: Path, inputs: DesignInputs, burnup_history: BurnupHistory) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    axes[0, 0].plot(burnup_history.years, burnup_history.keff, color="#0f4c5c", linewidth=2)
    axes[0, 0].axhline(inputs.target_keff, color="#9a031e", linestyle="--", linewidth=1.2)
    axes[0, 0].set_ylabel("k_eff")
    axes[0, 0].set_title("Reactivity")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(
        burnup_history.years,
        100.0 * burnup_history.depleted_u235_atom_fraction,
        color="#fb8b24",
        linewidth=2,
    )
    axes[0, 1].set_ylabel("U-235 atom fraction (%)")
    axes[0, 1].set_title("Fuel Depletion")
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(burnup_history.years, burnup_history.burnup_mwd_per_kg_hm, color="#2a9d8f", linewidth=2)
    axes[1, 0].set_xlabel("Operating years")
    axes[1, 0].set_ylabel("Burnup (MWd/kgHM)")
    axes[1, 0].set_title("Burnup Accumulation")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(burnup_history.years, burnup_history.fima_percent, color="#6a4c93", linewidth=2, label="FIMA")
    axes[1, 1].plot(
        burnup_history.years,
        100.0 * burnup_history.estimated_porosity_fraction,
        color="#bc4749",
        linewidth=2,
        label="Estimated porosity",
    )
    axes[1, 1].set_xlabel("Operating years")
    axes[1, 1].set_ylabel("Percent (%)")
    axes[1, 1].set_title("Fuel State")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()

    for axis in axes.flat:
        _add_burnup_reference_markers(axis, inputs, burnup_history)

    figure.suptitle("Burnup state history")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    figure.savefig(output_dir / "burnup_state_history.png", dpi=220)
    plt.close(figure)


def save_burnup_thermal_plot(output_dir: Path, inputs: DesignInputs, burnup_history: BurnupHistory) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    axes[0, 0].plot(burnup_history.years, burnup_history.total_mass_flow_kg_s, color="#1d3557", linewidth=2)
    axes[0, 0].set_ylabel("Mass flow (kg/s)")
    axes[0, 0].set_title("Total Sodium Mass Flow")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(
        burnup_history.years,
        burnup_history.hottest_channel_outlet_temperature_c,
        color="#457b9d",
        linewidth=2,
    )
    axes[0, 1].axhline(inputs.maximum_hot_channel_outlet_temperature_c, color="#9a031e", linestyle="--", linewidth=1.2)
    axes[0, 1].set_ylabel("Temperature (C)")
    axes[0, 1].set_title("Hottest Channel Outlet")
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(
        burnup_history.years,
        burnup_history.hottest_fuel_centerline_temperature_c,
        color="#e76f51",
        linewidth=2,
    )
    axes[1, 0].axhline(inputs.maximum_fuel_centerline_temperature_c, color="#9a031e", linestyle="--", linewidth=1.2)
    axes[1, 0].axhline(inputs.metallic_uranium_melting_point_c, color="#6d597a", linestyle=":", linewidth=1.2)
    axes[1, 0].set_xlabel("Operating years")
    axes[1, 0].set_ylabel("Temperature (C)")
    axes[1, 0].set_title("Hottest Fuel Centerline")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(
        burnup_history.years,
        burnup_history.heat_transfer_coefficient_w_m2k,
        color="#2a9d8f",
        linewidth=2,
    )
    axes[1, 1].set_xlabel("Operating years")
    axes[1, 1].set_ylabel("h (W/m^2-K)")
    axes[1, 1].set_title("Hottest-Channel Heat Transfer")
    axes[1, 1].grid(alpha=0.25)

    for axis in axes.flat:
        _add_burnup_reference_markers(axis, inputs, burnup_history)

    figure.suptitle("Burnup thermal response history")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    figure.savefig(output_dir / "burnup_thermal_history.png", dpi=220)
    plt.close(figure)


def save_enrichment_plot(output_dir: Path, sweep, target_atom_fraction: float, target_keff: float) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(100.0 * sweep.atom_fractions, sweep.keff, color="#0f4c5c", linewidth=2)
    plt.axhline(target_keff, color="#9a031e", linestyle="--", linewidth=1.5)
    plt.axvline(100.0 * target_atom_fraction, color="#fb8b24", linestyle=":", linewidth=1.5)
    plt.xlabel("U-235 atom fraction (%)")
    plt.ylabel("k_eff")
    plt.title("8-group k_eff vs enrichment")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "keff_vs_enrichment.png", dpi=200)
    plt.close()


def save_flux_plot(output_dir: Path, actual_flux: np.ndarray) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(GROUPS, actual_flux, color="#2a9d8f")
    plt.xticks(GROUPS, [f"G{group}\n{label}" for group, label in zip(GROUPS, LOWER_ENERGY_LABELS)])
    plt.ylabel("Flux (n/cm²-s)")
    plt.title("530 MWth normalized multigroup flux")
    plt.tight_layout()
    plt.savefig(output_dir / "normalized_group_flux.png", dpi=200)
    plt.close()


def save_homogenized_xs_csv(output_dir: Path, xs) -> None:
    csv_path = output_dir / "homogenized_cross_sections.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "group",
                "lower_energy",
                "sigma_tr_cm_inv",
                "sigma_abs_cm_inv",
                "sigma_f_cm_inv",
                "nu_sigma_f_cm_inv",
                "removal_cm_inv",
                "diffusion_coefficient_cm",
                "leakage_cm_inv",
            ]
        )
        for index, (group, lower_energy) in enumerate(zip(GROUPS, LOWER_ENERGY_LABELS)):
            writer.writerow(
                [
                    int(group),
                    lower_energy,
                    f"{xs.sigma_tr_cm_inv[index]:.8e}",
                    f"{xs.sigma_abs_cm_inv[index]:.8e}",
                    f"{xs.sigma_f_cm_inv[index]:.8e}",
                    f"{xs.nu_sigma_f_cm_inv[index]:.8e}",
                    f"{xs.removal_cm_inv[index]:.8e}",
                    f"{xs.diffusion_coefficient_cm[index]:.8e}",
                    f"{xs.leakage_cm_inv[index]:.8e}",
                ]
            )


def save_dimension_plot(output_dir: Path, dimension_sensitivity) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(dimension_sensitivity.deltas_percent, dimension_sensitivity.radius_keff, linewidth=2, label="Radius")
    plt.plot(dimension_sensitivity.deltas_percent, dimension_sensitivity.height_keff, linewidth=2, label="Height")
    plt.axvline(0.0, color="#7a7a7a", linestyle=":", linewidth=1.0)
    plt.xlabel("Dimension change (%)")
    plt.ylabel("k_eff")
    plt.title("k_eff sensitivity to core dimensions")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "keff_dimension_sensitivity.png", dpi=200)
    plt.close()


def save_thermal_plot(output_dir: Path, thermal_results) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(thermal_results.axial_position_m, thermal_results.hottest_bulk_temperature_c, label="Coolant bulk")
    plt.plot(thermal_results.axial_position_m, thermal_results.hottest_clad_outer_temperature_c, label="Clad outer")
    plt.plot(thermal_results.axial_position_m, thermal_results.hottest_clad_inner_temperature_c, label="Clad inner")
    plt.plot(
        thermal_results.axial_position_m,
        thermal_results.hottest_fuel_centerline_temperature_c,
        label="Fuel centerline",
    )
    plt.xlabel("Axial position (m)")
    plt.ylabel("Temperature (C)")
    plt.title("Hottest-channel axial temperatures")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "hottest_channel_temperatures.png", dpi=200)
    plt.close()


def save_temperature_heatmap(output_dir: Path, thermal_results) -> None:
    axial_position_cm = 100.0 * thermal_results.axial_position_m
    radial_position_cm = thermal_results.radial_position_cm

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    map_specs = [
        (thermal_results.bulk_temperature_map_c, "Coolant bulk temperature"),
        (thermal_results.clad_outer_temperature_map_c, "Clad outer temperature"),
        (thermal_results.clad_inner_temperature_map_c, "Clad inner temperature"),
        (thermal_results.fuel_centerline_temperature_map_c, "Fuel centerline temperature"),
    ]
    footnotes: list[str] = []

    for axis, (temperature_map_c, title) in zip(axes.flat, map_specs):
        max_index = np.unravel_index(np.argmax(temperature_map_c), temperature_map_c.shape)
        max_radius_cm = radial_position_cm[max_index[0]]
        max_height_cm = axial_position_cm[max_index[1]]
        max_temperature_c = float(temperature_map_c[max_index])
        mesh = axis.pcolormesh(
            radial_position_cm,
            axial_position_cm,
            temperature_map_c.T,
            shading="auto",
            cmap="inferno",
        )
        axis.plot(
            max_radius_cm,
            max_height_cm,
            marker="*",
            markersize=14,
            markerfacecolor="#38b000",
            markeredgecolor="white",
            markeredgewidth=1.0,
        )
        axis.set_xlabel("Radius (cm)")
        axis.set_title(title)
        colorbar = figure.colorbar(mesh, ax=axis)
        colorbar.set_label("Temperature (C)")
        footnotes.append(
            f"{title}: star marks max = {max_temperature_c:.1f} C at r = {max_radius_cm:.2f} cm, z = {max_height_cm:.2f} cm"
        )

    for axis in axes[-1, :]:
        axis.set_xlabel("Radius (cm)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Height (cm)")
    figure.suptitle("Radius-height temperature maps")
    figure.text(0.5, 0.04, " | ".join(footnotes[:2]), ha="center", va="bottom", fontsize=8.5, color="#4a4a4a")
    figure.text(0.5, 0.018, " | ".join(footnotes[2:]), ha="center", va="bottom", fontsize=8.5, color="#4a4a4a")
    figure.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    figure.savefig(output_dir / "temperature_heatmap.png", dpi=220)
    plt.close(figure)


def save_core_layout_plot(output_dir: Path, geometry) -> None:
    centers_cm = generate_fuel_element_centers_cm(geometry)
    figure, axis = plt.subplots(figsize=(8, 8))

    core_boundary = Circle((0.0, 0.0), geometry.core_radius_cm, fill=False, linewidth=2.0, edgecolor="#1d3557")
    axis.add_patch(core_boundary)

    pin_patches = [Circle((x_cm, y_cm), geometry.rod_outer_radius_cm) for x_cm, y_cm in centers_cm]
    patch_collection = PatchCollection(
        pin_patches,
        facecolor="#e76f51",
        edgecolor="#8d3b2f",
        linewidth=0.15,
        alpha=0.9,
    )
    axis.add_collection(patch_collection)

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-1.05 * geometry.core_radius_cm, 1.05 * geometry.core_radius_cm)
    axis.set_ylim(-1.05 * geometry.core_radius_cm, 1.05 * geometry.core_radius_cm)
    axis.set_xlabel("x (cm)")
    axis.set_ylabel("y (cm)")
    axis.set_title(f"Top-down core layout ({geometry.packed_element_count} fuel elements)")
    axis.grid(alpha=0.15)
    figure.tight_layout()
    figure.savefig(output_dir / "core_top_down_layout.png", dpi=250)
    plt.close(figure)


def save_unit_cell_plot(output_dir: Path, geometry) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 7.0))

    hex_side_cm = geometry.pitch_cm / np.sqrt(3.0)
    hex_angles_rad = np.deg2rad([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
    hexagon_vertices = np.column_stack((hex_side_cm * np.cos(hex_angles_rad), hex_side_cm * np.sin(hex_angles_rad)))
    upper_neighbor_center = np.array([0.0, geometry.pitch_cm])
    lower_left_neighbor_center = np.array(
        [-0.5 * np.sqrt(3.0) * geometry.pitch_cm, -0.5 * geometry.pitch_cm]
    )
    lower_right_neighbor_center = np.array(
        [0.5 * np.sqrt(3.0) * geometry.pitch_cm, -0.5 * geometry.pitch_cm]
    )

    coolant_hexagon = Polygon(
        hexagon_vertices,
        closed=True,
        facecolor="#d9edff",
        edgecolor="#457b9d",
        linewidth=2.0,
    )
    clad_circle = Circle(
        (0.0, 0.0),
        geometry.rod_outer_radius_cm,
        facecolor="#adb5bd",
        edgecolor="#495057",
        linewidth=1.75,
    )
    fuel_circle = Circle(
        (0.0, 0.0),
        geometry.fuel_radius_cm,
        facecolor="#e76f51",
        edgecolor="#9a3412",
        linewidth=1.5,
    )

    axis.add_patch(coolant_hexagon)
    axis.add_patch(clad_circle)
    axis.add_patch(fuel_circle)

    for neighbor_center in (upper_neighbor_center, lower_left_neighbor_center, lower_right_neighbor_center):
        axis.add_patch(
            Circle(
                tuple(neighbor_center),
                geometry.rod_outer_radius_cm,
                fill=False,
                linestyle="--",
                linewidth=1.0,
                edgecolor="#bdbdbd",
                alpha=0.8,
            )
        )

    axis.annotate(
        f"Pitch = {geometry.pitch_cm:.2f} cm",
        xy=(0.0, -0.73),
        xytext=(0.0, 0.77),
        ha="center",
        arrowprops={"arrowstyle": "<->", "color": "#1d3557", "linewidth": 1.5},
        color="#1d3557",
        fontsize=11,
    )
    axis.annotate(
        f"Fuel OD = {2 * geometry.fuel_radius_cm:.2f} cm",
        xy=(-geometry.fuel_radius_cm, 0.0),
        xytext=(-1.5, 0.5),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#9a3412", "linewidth": 1.3},
        color="#9a3412",
        fontsize=10,
    )
    axis.annotate(
        f"Clad OD = {2 * geometry.rod_outer_radius_cm:.2f} cm",
        xy=(-geometry.rod_outer_radius_cm, 0.0),
        xytext=(-1.5, 0.125),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#495057", "linewidth": 1.3},
        color="#495057",
        fontsize=10,
    )

    axis.annotate(
        "Coolant / unit cell",
        xy=(0.0, hex_side_cm * np.sin(np.deg2rad(60.0)) * 0.75),
        xytext=(-1.65, 1.05),
        ha="left",
        arrowprops={"arrowstyle": "->", "color": "#457b9d", "linewidth": 1.2},
        color="#457b9d",
        fontsize=10,
    )
    axis.text(0.0, 0.0, "Fuel", ha="center", va="center", fontsize=11, color="white", weight="bold")
    axis.text(0.02, 0.96, "Hexagonal Wigner-Seitz cell for the triangular lattice", transform=axis.transAxes, ha="left", va="top", fontsize=10, color="#4a4a4a")

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-2.1, 2.1)
    axis.set_ylim(-1.9, 2.0)
    axis.set_xlabel("x (cm)")
    axis.set_ylabel("y (cm)")
    axis.set_title("Hexagonal unit cell")
    axis.grid(alpha=0.12)
    figure.tight_layout()
    figure.savefig(output_dir / "unit_cell_zoom.png", dpi=300)
    plt.close(figure)


def _summary_output_reference(output_dir: Path, filename: str) -> str:
    if output_dir.name == "outputs":
        return f"outputs/{filename}"
    return f"outputs/{output_dir.name}/{filename}"


def _carnot_efficiency(inlet_temperature_c: float, outlet_temperature_c: float) -> float:
    inlet_temperature_k = inlet_temperature_c + 273.15
    outlet_temperature_k = outlet_temperature_c + 273.15
    if outlet_temperature_k <= 0.0:
        return 0.0
    return max(0.0, 1.0 - inlet_temperature_k / outlet_temperature_k)


def write_summary(
    output_dir: Path,
    inputs,
    geometry,
    xs,
    result,
    actual_flux,
    dimension_sensitivity,
    thermal_results,
    burnup_history: BurnupHistory | None,
) -> None:
    enrichment_up = min(xs.enrichment_atom_fraction * 1.10, 0.999)
    enrichment_down = max(xs.enrichment_atom_fraction * 0.90, 0.001)
    result_up = find_target_enrichment(
        inputs,
        geometry,
        build_enrichment_sweep(inputs, geometry, enrichment_up, enrichment_up, 1),
    )[1]
    result_down = find_target_enrichment(
        inputs,
        geometry,
        build_enrichment_sweep(inputs, geometry, enrichment_down, enrichment_down, 1),
    )[1]
    sensitivity_ratio = (result_up.keff - result_down.keff) / (2.0 * result.keff)

    solved_carnot_efficiency = _carnot_efficiency(
        inputs.inlet_temperature_c,
        thermal_results.average_channel.outlet_temperature_c,
    )
    target_carnot_efficiency = _carnot_efficiency(
        inputs.inlet_temperature_c,
        inputs.average_outlet_temperature_c,
    )
    electric_power_mwe = inputs.thermal_power_w * inputs.thermal_efficiency / 1.0e6
    carnot_electric_power_mwe = inputs.thermal_power_w * solved_carnot_efficiency / 1.0e6
    minimum_achievable_line = f"{thermal_results.minimum_achievable_hottest_fuel_centerline_c:.1f} C"
    minimum_achievable_margin_line = f"{thermal_results.minimum_achievable_hottest_fuel_centerline_margin_c:.1f} C"
    core_layout_plot_path = _summary_output_reference(output_dir, "core_top_down_layout.png")
    unit_cell_plot_path = _summary_output_reference(output_dir, "unit_cell_zoom.png")
    burnup_state_plot_path = _summary_output_reference(output_dir, "burnup_state_history.png")
    burnup_thermal_plot_path = _summary_output_reference(output_dir, "burnup_thermal_history.png")
    if burnup_history is None:
        burnup_inputs_line = "- Burnup plotting: disabled (set burnup_plot_points to enable)"
        burnup_section = "## Burnup Interval Visualization\n\n- Burnup history generation disabled.\n"
    else:
        burnup_inputs_line = (
            f"- Burnup plotting interval: {burnup_history.years[0]:.2f} to {burnup_history.years[-1]:.2f} y "
            f"across {burnup_history.years.size} points"
        )
        burnup_section = f"""## Burnup Interval Visualization

- Burnup-state history plot: `{burnup_state_plot_path}`
- Burnup-thermal history plot: `{burnup_thermal_plot_path}`
- Thermal-feasible burnup points: {int(np.count_nonzero(burnup_history.thermal_feasible))} / {burnup_history.years.size}
- First thermally infeasible burnup year in plotted interval: {"none" if burnup_history.first_infeasible_year is None else f"{burnup_history.first_infeasible_year:.2f} y"}
- End-of-interval burnup: {burnup_history.burnup_mwd_per_kg_hm[-1]:.2f} MWd/kgHM
- End-of-interval k_eff: {burnup_history.keff[-1]:.5f}
- End-of-interval depleted U-235 atom fraction: {100.0 * burnup_history.depleted_u235_atom_fraction[-1]:.3f}%
- End-of-interval estimated porosity: {100.0 * burnup_history.estimated_porosity_fraction[-1]:.3f}%
"""
    summary = f"""# RDP {inputs.thermal_power_w / 1.0e6:.0f} MWth Preliminary Model

## Inputs and State

- Active height: {inputs.active_height_cm:.1f} cm
- Core diameter: {inputs.core_diameter_cm:.1f} cm
- Extrapolation distance: {inputs.extrapolation_distance_cm:.1f} cm
- Fuel element OD: {inputs.fuel_element_outer_diameter_cm:.2f} cm
- Pitch: {inputs.pitch_cm:.2f} cm
- Cladding thickness: {inputs.clad_thickness_cm:.2f} cm
- Fuel density: {inputs.fuel_density_g_cm3:.1f} g/cm^3
- Thermal power: {inputs.thermal_power_w / 1.0e6:.1f} MWth
- Operating years: {xs.burnup_state.operating_years:.2f} y
- Capacity factor: {xs.burnup_state.capacity_factor:.2%}
- Burnup: {xs.burnup_state.burnup_mwd_per_kg_hm:.2f} MWd/kgHM
- FIMA: {xs.burnup_state.fima_percent:.3f}%
{burnup_inputs_line}
- Representative neutronics sodium temperature: {inputs.representative_neutronics_sodium_temperature_c:.1f} C
- Representative neutronics sodium density: {inputs.representative_neutronics_sodium_density_g_cm3:.3f} g/cm^3 ({1000.0 * inputs.representative_neutronics_sodium_density_g_cm3:.1f} kg/m^3)
- Thermal-hydraulic sodium properties: temperature-dependent rho, cp, k, and mu correlations
- Metallic uranium thermal properties: ThermalU piecewise k(T) and Cp(T) correlations
- Metallic uranium porosity correction inputs: base P = {inputs.base_fission_gas_porosity_fraction:.4f}, b = {inputs.fuel_thermal_conductivity_porosity_b:.2f}, FP = {inputs.fuel_thermal_conductivity_porosity_factor:.4f}
- Average sodium inlet / outlet target: {inputs.inlet_temperature_c:.1f} C / {inputs.average_outlet_temperature_c:.1f} C
- Maximum hottest-channel outlet target: {inputs.maximum_hot_channel_outlet_temperature_c:.1f} C
- Maximum fuel centerline target: {inputs.maximum_fuel_centerline_temperature_c:.1f} C
- Coolant velocity target: {"constraint-sized" if inputs.coolant_velocity_m_s is None else f"{inputs.coolant_velocity_m_s:.2f} m/s"}

## Geometry and Inventory

- Core area: {geometry.core_area_cm2:.1f} cm^2
- Unit-cell area: {geometry.unit_cell_area_cm2:.4f} cm^2
- Packed fuel elements in explicit lattice layout: {geometry.packed_element_count}
- Working layout plot: `{core_layout_plot_path}`
- Unit-cell zoom plot: `{unit_cell_plot_path}`
- Unit-cell coolant area: {geometry.unit_cell_coolant_area_cm2:.4f} cm^2
- Core fuel volume fraction: {geometry.core_fuel_volume_fraction:.4f}
- Core clad volume fraction: {geometry.core_clad_volume_fraction:.4f}
- Core coolant volume fraction: {geometry.core_coolant_volume_fraction:.4f}
- Total fuel volume: {geometry.total_fuel_volume_cm3:.1f} cm^3
- Total fuel mass: {geometry.total_fuel_mass_kg:.1f} kg
- Buckling: {geometry.buckling_cm2:.6f} cm^-2

## Neutronics

- Target k_eff: {inputs.target_keff:.4f}
- Solved k_eff: {result.keff:.5f}
- Required fresh U-235 atom fraction: {100.0 * xs.enrichment_atom_fraction:.3f}%
- Required fresh U-235 mass fraction: {100.0 * xs.enrichment_mass_fraction:.3f}%
- Depleted current U-235 atom fraction: {100.0 * xs.depleted_enrichment_atom_fraction:.3f}%
- Depleted current U-235 mass fraction: {100.0 * xs.depleted_enrichment_mass_fraction:.3f}%
- Estimated fresh U-235 loading: {geometry.total_fuel_mass_kg * xs.enrichment_mass_fraction:.1f} kg
- Estimated U-235 atoms consumed: {xs.burnup_state.u235_atoms_consumed:.4e}
- Estimated U-238 atoms consumed: {xs.burnup_state.u238_atoms_consumed:.4e}
- Enrichment sensitivity estimate, delta k / k for +/-10% atom-fraction perturbation: {sensitivity_ratio:.5f}

## Dimension Sensitivity

- Radius delta k / k at -10%: {dimension_sensitivity.radius_delta_k_over_k[0]:.5f}
- Radius delta k / k at +10%: {dimension_sensitivity.radius_delta_k_over_k[-1]:.5f}
- Height delta k / k at -10%: {dimension_sensitivity.height_delta_k_over_k[0]:.5f}
- Height delta k / k at +10%: {dimension_sensitivity.height_delta_k_over_k[-1]:.5f}

## Flux Normalization

- Thermal power: {inputs.thermal_power_w / 1.0e6:.1f} MWth
- Fission energy: {inputs.fission_energy_j:.3e} J/fission

| Group | Lower energy | Flux (n/cm^2-s) |
| --- | --- | ---: |
{chr(10).join(f'| {group} | {label} | {flux:.4e} |' for group, label, flux in summarize_group_flux(actual_flux))}

## Thermal-Hydraulics

- Thermal sizing mode: {thermal_results.thermal_sizing_mode}
- Total sodium mass flow: {thermal_results.total_mass_flow_kg_s:.1f} kg/s
- Per-channel sodium mass flow: {thermal_results.mass_flow_per_channel_kg_s:.4f} kg/s
- Average core fission power density: {thermal_results.average_core_power_density_w_cm3:.3f} W/cm^3
- Coolant heat removal: {thermal_results.coolant_heat_removal_w / 1.0e6:.3f} MW
- Coolant heat balance error: {100.0 * thermal_results.coolant_heat_balance_error_fraction:.4f}%
- Average channel outlet: {thermal_results.average_channel.outlet_temperature_c:.1f} C
- Average-channel outlet target: {thermal_results.average_channel_outlet_target_c:.1f} C
- Average-channel outlet margin: {thermal_results.average_channel_outlet_margin_c:.1f} C
- Carnot efficiency from solved average outlet: {solved_carnot_efficiency:.2%}
- Carnot efficiency from outlet target: {target_carnot_efficiency:.2%}
- Average channel mean linear power: {thermal_results.average_channel.linear_power_w_m:.1f} W/m
- Average channel peak linear power: {thermal_results.average_channel.peak_linear_power_w_m:.1f} W/m
- Average channel representative metallic uranium heat capacity: {thermal_results.average_channel.representative_fuel_heat_capacity_j_kgk:.1f} J/kg-K
- Hottest channel outlet: {thermal_results.hottest_channel.outlet_temperature_c:.1f} C
- Hottest-channel radius: {thermal_results.hottest_channel_radius_cm:.2f} cm
- Hottest-channel radial peaking factor: {thermal_results.hottest_channel.radial_peaking_factor:.4f}
- Hottest channel mean linear power: {thermal_results.hottest_channel.linear_power_w_m:.1f} W/m
- Hottest channel peak linear power: {thermal_results.hottest_channel.peak_linear_power_w_m:.1f} W/m
- Hottest channel representative metallic uranium heat capacity: {thermal_results.hottest_channel.representative_fuel_heat_capacity_j_kgk:.1f} J/kg-K
- Hottest-channel outlet limit: {thermal_results.hottest_channel_outlet_limit_c:.1f} C
- Hottest-channel outlet margin: {thermal_results.hottest_channel_outlet_margin_c:.1f} C
- Hottest-channel outlet within limit: {thermal_results.hottest_channel_outlet_within_limit}
- Hottest channel max clad outer temperature: {thermal_results.hottest_channel.max_clad_outer_temperature_c:.1f} C
- Hottest channel max clad inner temperature: {thermal_results.hottest_channel.max_clad_inner_temperature_c:.1f} C
- Hottest channel max fuel centerline temperature: {thermal_results.hottest_channel.max_fuel_centerline_temperature_c:.1f} C
- Hottest fuel centerline limit: {thermal_results.hottest_fuel_centerline_limit_c:.1f} C
- Hottest fuel centerline margin: {thermal_results.hottest_fuel_centerline_margin_c:.1f} C
- Hottest fuel centerline within limit: {thermal_results.hottest_fuel_centerline_within_limit}
- Minimum achievable hottest fuel centerline: {minimum_achievable_line}
- Minimum achievable hottest fuel centerline margin: {minimum_achievable_margin_line}
- Active thermal sizing constraint: {thermal_results.limiting_constraint}
- Coolant velocity: {thermal_results.average_channel.velocity_m_s:.2f} m/s
- Coolant velocity target: {"none" if thermal_results.coolant_velocity_target_m_s is None else f"{thermal_results.coolant_velocity_target_m_s:.2f} m/s"}
- Coolant velocity target margin: {"not applicable" if thermal_results.coolant_velocity_margin_m_s is None else f"{thermal_results.coolant_velocity_margin_m_s:.4f} m/s"}
- Heat transfer coefficient h: {thermal_results.hottest_channel.heat_transfer_coefficient_w_m2k:.3e} W/m^2-K
- Hydraulic diameter: {1000.0 * thermal_results.hottest_channel.hydraulic_diameter_m:.2f} mm
- Channel Reynolds number: {thermal_results.hottest_channel.reynolds_number:.2e}
- Channel Peclet number: {thermal_results.hottest_channel.peclet_number:.2e}

{burnup_section}

## Commercial Framing

- Theoretical maximum electric output at solved Carnot efficiency ({solved_carnot_efficiency:.2%}): {carnot_electric_power_mwe:.1f} MWe
- Estimated electric output at {inputs.thermal_efficiency:.0%} efficiency: {electric_power_mwe:.1f} MWe
- Suggested deployment case: compact grid-scale sodium fast reactor module for power production, industrial heat, and repowering fossil sites.

## Assumptions to Revisit

- Neutronics now uses a representative sodium density evaluated at {inputs.representative_neutronics_sodium_temperature_c:.1f} C, while thermal hydraulics still uses a fully varying sodium property model along the channel.
- Metallic uranium fuel thermal conductivity is temperature-dependent in the centerline-temperature calculation.
- Metallic uranium conductivity uses the ThermalU piecewise correlation with the Section 9.1 porosity correction FP = (1 - P) / (1 + bP), using current P = {inputs.base_fission_gas_porosity_fraction:.4f} and b = {inputs.fuel_thermal_conductivity_porosity_b:.2f}.
- Metallic uranium fuel heat capacity uses the ThermalU piecewise correlation and is reported from representative fuel temperatures, but it does not affect this steady-state thermal solve without a transient energy-storage term.
- Burnup depletes only U-235 and U-238 based on generated energy and estimated isotope fission fractions; plutonium breeding, fission-product poisoning, and structural irradiation effects are not yet modeled.
- Stainless steel 316 represented as pure iron for group constants.
- No fuel-cladding gap thermal resistance included.
- Metallic uranium melting point is {inputs.metallic_uranium_melting_point_c:.1f} C, and the current design limit is {inputs.maximum_fuel_centerline_temperature_c:.1f} C.
- Local channel heating is computed from the local fission-rate proxy E_f * sum_g(Sigma_f,g * phi_g(r,z)).
- Spatial flux shaping still uses the fundamental cylindrical radial and axial modes.
"""
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")


def save_case_outputs(
    output_dir: Path,
    inputs: DesignInputs,
    geometry,
    xs,
    result,
    actual_flux: np.ndarray,
    dimension_sensitivity,
    thermal_results,
    burnup_history: BurnupHistory | None,
    sweep,
) -> None:
    output_dir.mkdir(exist_ok=True)
    save_enrichment_plot(output_dir, sweep, xs.enrichment_atom_fraction, inputs.target_keff)
    save_flux_plot(output_dir, actual_flux)
    save_homogenized_xs_csv(output_dir, xs)
    save_multigroup_flux_heatmap(output_dir, inputs, geometry, actual_flux)
    save_dimension_plot(output_dir, dimension_sensitivity)
    save_thermal_plot(output_dir, thermal_results)
    save_temperature_heatmap(output_dir, thermal_results)
    if burnup_history is not None:
        save_burnup_state_plot(output_dir, inputs, burnup_history)
        save_burnup_thermal_plot(output_dir, inputs, burnup_history)
    save_core_layout_plot(output_dir, geometry)
    save_unit_cell_plot(output_dir, geometry)
    write_summary(
        output_dir,
        inputs,
        geometry,
        xs,
        result,
        actual_flux,
        dimension_sensitivity,
        thermal_results,
        burnup_history,
    )


def main() -> None:
    print("Initializing RDP 530 MWth Model...")
    inputs = DesignInputs()
    geometry = build_geometry(inputs)
    output_root_dir = Path("outputs")
    output_root_dir.mkdir(exist_ok=True)

    fresh_inputs = replace(
        inputs,
        operating_years=0.0,
        neutronics_sodium_temperature_c_override=None,
    )
    include_used_core = inputs.operating_years > 0.0
    fresh_output_dir = output_root_dir / "fresh_core"
    used_output_dir = output_root_dir / "used_core"

    print("\n--- Phase 1: Fresh-Core Analysis ---")
    try:
        fresh_state_inputs, fresh_xs, fresh_result, fresh_actual_flux, fresh_thermal_results, fresh_sweep = _solve_coupled_design(
            fresh_inputs,
            geometry,
        )
    except ThermalConstraintError as error:
        raise SystemExit(f"Fresh-core thermal design infeasible: {error}") from error

    if include_used_core:
        print("\n--- Phase 2: Used-Core Analysis (End of Life) ---")
        try:
            used_state_inputs, used_xs, used_result, used_actual_flux, used_thermal_results, used_sweep = _solve_coupled_design(
                inputs,
                geometry,
            )
        except ThermalConstraintError as error:
            raise SystemExit(f"Used-core thermal design infeasible: {error}") from error
    else:
        used_state_inputs = None
        used_xs = None
        used_result = None
        used_actual_flux = None
        used_thermal_results = None
        used_sweep = None
        print("\n--- Phase 2: Used-Core Analysis (End of Life) ---")
        print("Skipping used-core analysis because operating_years is not greater than zero.")

    print("\n--- Phase 3: Sensitivity and Optional Burnup Histories ---")
    print("Calculating fresh-core sensitivities...")
    fresh_dimension_sensitivity = build_dimension_sensitivities(fresh_state_inputs, geometry, fresh_xs)
    if include_used_core:
        print("Calculating used-core sensitivities...")
        used_dimension_sensitivity = build_dimension_sensitivities(used_state_inputs, geometry, used_xs)
    else:
        used_dimension_sensitivity = None

    if inputs.burnup_plot_points is None:
        print("Burnup histories disabled. Set burnup_plot_points to enable them.")
        fresh_burnup_history = None
        used_burnup_history = None
    else:
        print("Building fresh-core burnup history...")
        fresh_burnup_history = build_burnup_history(fresh_state_inputs, geometry, fresh_xs.enrichment_atom_fraction)
        if include_used_core:
            print("Building used-core burnup history...")
            used_burnup_history = build_burnup_history(used_state_inputs, geometry, used_xs.enrichment_atom_fraction)
        else:
            used_burnup_history = None

    print("\n--- Phase 4: Exporting Results ---")
    print(f"Saving outputs to {fresh_output_dir}...")
    save_case_outputs(
        fresh_output_dir,
        fresh_state_inputs,
        geometry,
        fresh_xs,
        fresh_result,
        fresh_actual_flux,
        fresh_dimension_sensitivity,
        fresh_thermal_results,
        fresh_burnup_history,
        fresh_sweep,
    )
    if include_used_core:
        print(f"Saving outputs to {used_output_dir}...")
        save_case_outputs(
            used_output_dir,
            used_state_inputs,
            geometry,
            used_xs,
            used_result,
            used_actual_flux,
            used_dimension_sensitivity,
            used_thermal_results,
            used_burnup_history,
            used_sweep,
        )

    state_inputs = used_state_inputs if include_used_core else fresh_state_inputs
    xs = used_xs if include_used_core else fresh_xs
    result = used_result if include_used_core else fresh_result
    thermal_results = used_thermal_results if include_used_core else fresh_thermal_results
    solved_carnot_efficiency = _carnot_efficiency(
        state_inputs.inlet_temperature_c,
        thermal_results.average_channel.outlet_temperature_c,
    )
    target_carnot_efficiency = _carnot_efficiency(
        state_inputs.inlet_temperature_c,
        state_inputs.average_outlet_temperature_c,
    )

    print("RDP 530 MWth preliminary model complete.")
    print(f"Fuel elements in packed layout: {geometry.packed_element_count}")
    print(f"Required fresh U-235 atom fraction: {100.0 * xs.enrichment_atom_fraction:.3f}%")
    print(f"Current depleted U-235 atom fraction: {100.0 * xs.depleted_enrichment_atom_fraction:.3f}%")
    print(f"Burnup: {xs.burnup_state.burnup_mwd_per_kg_hm:.2f} MWd/kgHM")
    print(f"Solved k_eff: {result.keff:.5f}")
    print(f"Thermal sizing mode: {thermal_results.thermal_sizing_mode}")
    print(f"Total sodium mass flow: {thermal_results.total_mass_flow_kg_s:.1f} kg/s")
    print(f"Per-channel sodium mass flow: {thermal_results.mass_flow_per_channel_kg_s:.4f} kg/s")
    print(f"Coolant heat removal: {thermal_results.coolant_heat_removal_w / 1.0e6:.3f} MW")
    print(f"Coolant heat balance error: {100.0 * thermal_results.coolant_heat_balance_error_fraction:.4f}%")
    print(f"Average channel outlet temperature: {thermal_results.average_channel.outlet_temperature_c:.1f} C")
    print(f"Hottest channel outlet temperature: {thermal_results.hottest_channel.outlet_temperature_c:.1f} C")
    print(f"Hottest channel outlet margin: {thermal_results.hottest_channel_outlet_margin_c:.1f} C")
    print(f"Hottest fuel centerline temperature: {thermal_results.hottest_channel.max_fuel_centerline_temperature_c:.1f} C")
    print(f"Hottest fuel centerline margin: {thermal_results.hottest_fuel_centerline_margin_c:.1f} C")
    print(
        "Minimum achievable hottest fuel centerline temperature: "
        f"{thermal_results.minimum_achievable_hottest_fuel_centerline_c:.1f} C"
    )
    print(f"Active thermal sizing constraint: {thermal_results.limiting_constraint}")
    print(f"Coolant velocity: {thermal_results.average_channel.velocity_m_s:.2f} m/s")
    print(f"Heat transfer coefficient h: {thermal_results.hottest_channel.heat_transfer_coefficient_w_m2k:.3e} W/m^2-K")
    print(f"Carnot efficiency from solved average outlet: {solved_carnot_efficiency:.2%}")
    print(f"Fresh-core outputs written to {fresh_output_dir}")
    if include_used_core:
        print(f"Used-core outputs written to {used_output_dir}")


if __name__ == "__main__":
    main()
