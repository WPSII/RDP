import math
from dataclasses import dataclass

import numpy as np

from .inputs import DesignInputs


@dataclass(frozen=True)
class GeometrySummary:
    core_radius_cm: float
    active_height_cm: float
    core_area_cm2: float
    core_volume_cm3: float
    extrapolated_radius_cm: float
    extrapolated_height_cm: float
    buckling_cm2: float
    pitch_cm: float
    unit_cell_area_cm2: float
    rod_outer_radius_cm: float
    fuel_radius_cm: float
    fuel_area_cm2: float
    clad_area_cm2: float
    unit_cell_coolant_area_cm2: float
    core_fuel_volume_fraction: float
    core_clad_volume_fraction: float
    core_coolant_volume_fraction: float
    packed_element_count: int
    total_fuel_volume_cm3: float
    total_fuel_mass_kg: float


def _generate_fuel_element_centers_cm(
    core_radius_cm: float,
    pitch_cm: float,
    rod_outer_radius_cm: float,
) -> np.ndarray:
    row_spacing_cm = math.sqrt(3.0) * pitch_cm / 2.0
    centers: list[tuple[float, float]] = []
    max_row_index = math.ceil(core_radius_cm / row_spacing_cm)
    radial_limit_cm = core_radius_cm - rod_outer_radius_cm

    for row_index in range(-max_row_index, max_row_index + 1):
        y_cm = row_index * row_spacing_cm
        if abs(y_cm) > radial_limit_cm:
            continue

        x_offset_cm = 0.5 * pitch_cm if row_index % 2 else 0.0
        max_column_index = math.ceil((core_radius_cm + pitch_cm) / pitch_cm)

        for column_index in range(-max_column_index, max_column_index + 1):
            x_cm = column_index * pitch_cm + x_offset_cm
            if x_cm**2 + y_cm**2 <= radial_limit_cm**2:
                centers.append((x_cm, y_cm))

    centers_array = np.array(centers, dtype=float)
    sort_index = np.lexsort((centers_array[:, 0], centers_array[:, 1]))
    return centers_array[sort_index]


def build_geometry(
    inputs: DesignInputs,
    core_radius_cm: float | None = None,
    active_height_cm: float | None = None,
) -> GeometrySummary:
    radius_cm = core_radius_cm if core_radius_cm is not None else inputs.core_radius_cm
    height_cm = active_height_cm if active_height_cm is not None else inputs.active_height_cm
    core_area_cm2 = math.pi * radius_cm**2
    core_volume_cm3 = core_area_cm2 * height_cm

    extrapolated_radius_cm = radius_cm + inputs.extrapolation_distance_cm
    extrapolated_height_cm = height_cm + 2.0 * inputs.extrapolation_distance_cm
    buckling_cm2 = (2.405 / extrapolated_radius_cm) ** 2 + (math.pi / extrapolated_height_cm) ** 2

    pitch_cm = inputs.pitch_cm
    unit_cell_area_cm2 = math.sqrt(3.0) * pitch_cm**2 / 2.0
    rod_outer_radius_cm = inputs.fuel_element_outer_diameter_cm / 2.0
    fuel_radius_cm = rod_outer_radius_cm - inputs.clad_thickness_cm
    fuel_area_cm2 = math.pi * fuel_radius_cm**2
    clad_area_cm2 = math.pi * (rod_outer_radius_cm**2 - fuel_radius_cm**2)
    unit_cell_coolant_area_cm2 = unit_cell_area_cm2 - math.pi * rod_outer_radius_cm**2

    packed_element_count = len(_generate_fuel_element_centers_cm(radius_cm, pitch_cm, rod_outer_radius_cm))
    total_fuel_area_cm2 = packed_element_count * fuel_area_cm2
    total_clad_area_cm2 = packed_element_count * clad_area_cm2
    core_fuel_volume_fraction = total_fuel_area_cm2 / core_area_cm2
    core_clad_volume_fraction = total_clad_area_cm2 / core_area_cm2
    core_coolant_volume_fraction = 1.0 - core_fuel_volume_fraction - core_clad_volume_fraction
    total_fuel_volume_cm3 = packed_element_count * fuel_area_cm2 * height_cm
    total_fuel_mass_kg = total_fuel_volume_cm3 * inputs.fuel_density_g_cm3 / 1000.0

    return GeometrySummary(
        core_radius_cm=radius_cm,
        active_height_cm=height_cm,
        core_area_cm2=core_area_cm2,
        core_volume_cm3=core_volume_cm3,
        extrapolated_radius_cm=extrapolated_radius_cm,
        extrapolated_height_cm=extrapolated_height_cm,
        buckling_cm2=buckling_cm2,
        pitch_cm=pitch_cm,
        unit_cell_area_cm2=unit_cell_area_cm2,
        rod_outer_radius_cm=rod_outer_radius_cm,
        fuel_radius_cm=fuel_radius_cm,
        fuel_area_cm2=fuel_area_cm2,
        clad_area_cm2=clad_area_cm2,
        unit_cell_coolant_area_cm2=unit_cell_coolant_area_cm2,
        core_fuel_volume_fraction=core_fuel_volume_fraction,
        core_clad_volume_fraction=core_clad_volume_fraction,
        core_coolant_volume_fraction=core_coolant_volume_fraction,
        packed_element_count=packed_element_count,
        total_fuel_volume_cm3=total_fuel_volume_cm3,
        total_fuel_mass_kg=total_fuel_mass_kg,
    )


def generate_fuel_element_centers_cm(geometry: GeometrySummary) -> np.ndarray:
    return _generate_fuel_element_centers_cm(
        geometry.core_radius_cm,
        geometry.pitch_cm,
        geometry.rod_outer_radius_cm,
    )
