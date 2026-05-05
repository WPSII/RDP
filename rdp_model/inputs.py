from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DesignInputs:
    # Core geometry
    active_height_cm: float = 120.0
    core_diameter_cm: float = 120.0
    extrapolation_distance_cm: float = 20.0
    fuel_element_outer_diameter_cm: float = 1
    pitch_to_diameter: float = 1.4
    clad_thickness_cm: float = 0.05

    # Material densities and masses
    fuel_density_g_cm3: float = 18.0
    iron_density_g_cm3: float = 7.87
    sodium_density_g_cm3: float = 0.86
    metallic_uranium_atomic_mass_u235: float = 235.0439299
    metallic_uranium_atomic_mass_u238: float = 238.05078826
    sodium_atomic_mass: float = 22.98976928
    iron_atomic_mass: float = 55.845
    avogadro: float = 6.02214076e23

    # Operating state and targets
    thermal_power_w: float = 530.0e6
    operating_years: float = 0
    capacity_factor: float = 0.90
    thermal_efficiency: float = 0.40
    target_keff: float = 1.035
    target_keff_tolerance: float = 0.005
    burnup_plot_max_years: float = 10.0
    burnup_plot_points: int | None = None
    neutronics_sodium_temperature_c_override: float | None = None
    inlet_temperature_c: float = 200
    average_outlet_temperature_c: float = 550.0
    maximum_hot_channel_outlet_temperature_c: float = 800
    maximum_fuel_centerline_temperature_c: float = 1030
    # Set to prescribe channel velocity directly; leave as None to let thermal constraints size flow.
    coolant_velocity_m_s: float | None = 3.0

    # Fuel degradation / burnup controls
    base_fission_gas_porosity_fraction: float = 0.0
    fuel_thermal_conductivity_porosity_b: float = 2.5
    fuel_fission_gas_porosity_per_fima_percent: float = 0.004
    fuel_fission_gas_porosity_max_fraction: float = 0.25

    # Thermal and nuclear constants
    clad_thermal_conductivity_w_mk: float = 16.3     # Stainless steel 316H
    fission_energy_j: float = 3.204e-11
    metallic_uranium_melting_point_c: float = 1132.0
    dimension_sensitivity_min_percent: float = -10.0
    dimension_sensitivity_max_percent: float = 10.0
    dimension_sensitivity_points: int = 81

    @property
    def core_radius_cm(self) -> float:
        return self.core_diameter_cm / 2.0

    @property
    def pitch_cm(self) -> float:
        return self.pitch_to_diameter * self.fuel_element_outer_diameter_cm

    @property
    def sodium_density_kg_m3(self) -> float:
        return 1000.0 * self.sodium_density_g_cm3

    @property
    def representative_neutronics_sodium_temperature_c(self) -> float:
        if self.neutronics_sodium_temperature_c_override is not None:
            return self.neutronics_sodium_temperature_c_override
        return 0.5 * (self.inlet_temperature_c + self.average_outlet_temperature_c)

    @property
    def representative_neutronics_sodium_density_g_cm3(self) -> float:
        return self.sodium_density_kg_m3_at(self.representative_neutronics_sodium_temperature_c) / 1000.0

    @staticmethod
    def _clip_sodium_temperature_k(temperature_c: float) -> float:
        return min(max(temperature_c + 273.15, 371.0), 1200.0)

    def sodium_density_kg_m3_at(self, temperature_c: float) -> float:
        temperature_k = self._clip_sodium_temperature_k(temperature_c)
        return 1014.0 - 0.235 * temperature_k

    def sodium_cp_j_kgk_at(self, temperature_c: float) -> float:
        temperature_k = self._clip_sodium_temperature_k(temperature_c)
        return 1658.2 - 0.8479 * temperature_k + 4.4541e-4 * temperature_k**2 - 2.9926e6 / temperature_k**2

    def sodium_enthalpy_j_kg_at(self, temperature_c: float) -> float:
        temperature_k = self._clip_sodium_temperature_k(temperature_c)
        return (
            365770.0
            + 1658.2 * temperature_k
            - 0.42395 * temperature_k**2
            + 1.4847e-4 * temperature_k**3
            + 2.9926e6 / temperature_k
        )

    def sodium_thermal_conductivity_w_mk_at(self, temperature_c: float) -> float:
        temperature_k = self._clip_sodium_temperature_k(temperature_c)
        return (
            124.67
            - 0.11381 * temperature_k
            + 5.5226e-5 * temperature_k**2
            - 1.1842e-8 * temperature_k**3
        )

    def sodium_viscosity_pa_s_at(self, temperature_c: float) -> float:
        temperature_k = self._clip_sodium_temperature_k(temperature_c)
        return math.exp(-6.4406 - 0.3958 * math.log(temperature_k) + 556.835 / temperature_k)

    @staticmethod
    def _clip_fuel_temperature_k(temperature_c: float) -> float:
        return max(temperature_c + 273.15, 0.0)

    @property
    def fuel_thermal_conductivity_porosity_factor(self) -> float:
        porosity_fraction = min(max(self.base_fission_gas_porosity_fraction, 0.0), 0.999999)
        return (1.0 - porosity_fraction) / (1.0 + self.fuel_thermal_conductivity_porosity_b * porosity_fraction)

    def fuel_thermal_conductivity_w_mk_at(self, temperature_c: float) -> float:
        temperature_k = self._clip_fuel_temperature_k(temperature_c)
        if temperature_k <= 255.4:
            conductivity_w_mk = 16.170
        elif temperature_k <= 1173.2:
            conductivity_w_mk = 5.907e-6 * temperature_k**2 + 1.591e-2 * temperature_k + 11.712
        else:
            conductivity_w_mk = 38.508
        return conductivity_w_mk * self.fuel_thermal_conductivity_porosity_factor

    def fuel_cp_j_kgk_at(self, temperature_c: float) -> float:
        temperature_k = self._clip_fuel_temperature_k(temperature_c)
        if temperature_k <= 298.0:
            fuel_cp_j_molk = 27.699
        elif temperature_k <= 942.0:
            fuel_cp_j_molk = 2.370e-5 * temperature_k**2 + 2.132e-3 * temperature_k + 24.959
        elif temperature_k <= 1049.0:
            fuel_cp_j_molk = 42.928
        elif temperature_k <= 1408.0:
            fuel_cp_j_molk = 38.284
        else:
            fuel_cp_j_molk = 48.668
        return fuel_cp_j_molk / 0.238

    def estimate_fission_gas_porosity_fraction(self, fima_percent: float) -> float:
        porosity_fraction = self.base_fission_gas_porosity_fraction
        porosity_fraction += self.fuel_fission_gas_porosity_per_fima_percent * max(fima_percent, 0.0)
        return min(max(porosity_fraction, 0.0), self.fuel_fission_gas_porosity_max_fraction)
