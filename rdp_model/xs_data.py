from dataclasses import dataclass

import numpy as np


NUM_GROUPS = 8
GROUPS = np.arange(1, NUM_GROUPS + 1)
LOWER_ENERGY_LABELS = [
    "2.2 MeV",
    "820 keV",
    "300 keV",
    "110 keV",
    "40 keV",
    "15 keV",
    "750 eV",
    "0",
]
FISSION_SPECTRUM = np.array([0.365, 0.396, 0.173, 0.050, 0.012, 0.003, 0.001, 0.0])


@dataclass(frozen=True)
class MaterialXS:
    name: str
    sigma_tr_b: np.ndarray
    sigma_capture_b: np.ndarray
    sigma_fission_b: np.ndarray
    removal_b: np.ndarray
    nu: np.ndarray
    scatter_b: np.ndarray

    @property
    def sigma_absorption_b(self) -> np.ndarray:
        return self.sigma_capture_b + self.sigma_fission_b

    @property
    def nu_sigma_fission_b(self) -> np.ndarray:
        return self.nu * self.sigma_fission_b


def _scatter(entries: dict[tuple[int, int], float]) -> np.ndarray:
    matrix = np.zeros((NUM_GROUPS, NUM_GROUPS))
    for (h, g), value in entries.items():
        matrix[h - 1, g - 1] = value
    return matrix


MICRO_XS = {
    "sodium": MaterialXS(
        name="Sodium",
        sigma_tr_b=np.array([1.5, 2.2, 3.6, 3.5, 4.0, 3.9, 7.3, 3.2]),
        sigma_capture_b=np.array([0.0050, 0.0002, 0.0004, 0.0010, 0.0010, 0.0010, 0.0090, 0.0080]),
        sigma_fission_b=np.zeros(NUM_GROUPS),
        removal_b=np.array([0.6230, 0.6908, 0.4458, 0.2900, 0.3500, 0.3000, 0.0400, 0.0000]),
        nu=np.zeros(NUM_GROUPS),
        scatter_b=_scatter(
            {
                (1, 2): 0.5200,
                (1, 3): 0.0900,
                (1, 4): 0.0030,
                (1, 5): 0.0090,
                (1, 6): 0.0010,
                (2, 3): 0.6900,
                (2, 5): 0.0004,
                (2, 6): 0.0004,
                (3, 4): 0.4400,
                (3, 5): 0.0050,
                (3, 6): 0.0008,
                (4, 5): 0.2900,
                (5, 6): 0.3500,
                (6, 7): 0.3000,
                (7, 8): 0.0400,
            }
        ),
    ),
    "iron": MaterialXS(
        name="Iron",
        sigma_tr_b=np.array([2.2, 2.1, 2.4, 3.1, 4.5, 6.1, 6.9, 10.4]),
        sigma_capture_b=np.array([0.0200, 0.0030, 0.0050, 0.0060, 0.0080, 0.0120, 0.0320, 0.0200]),
        sigma_fission_b=np.zeros(NUM_GROUPS),
        removal_b=np.array([1.0108, 0.4600, 0.1200, 0.1400, 0.2800, 0.0700, 0.0400, 0.0]),
        nu=np.zeros(NUM_GROUPS),
        scatter_b=_scatter(
            {
                (1, 2): 0.7500,
                (1, 3): 0.2000,
                (1, 4): 0.0500,
                (1, 5): 0.0100,
                (1, 6): 0.0008,
                (2, 3): 0.3300,
                (2, 4): 0.1000,
                (2, 5): 0.0200,
                (2, 6): 0.0100,
                (3, 4): 0.1200,
                (4, 5): 0.1400,
                (5, 6): 0.2800,
                (6, 7): 0.0700,
                (7, 8): 0.0400,
            }
        ),
    ),
    "u238": MaterialXS(
        name="U-238",
        sigma_tr_b=np.array([4.3, 4.8, 6.3, 9.4, 11.7, 12.7, 13.1, 11.0]),
        sigma_capture_b=np.array([0.0100, 0.0900, 0.1100, 0.1500, 0.2600, 0.4700, 0.8400, 1.4700]),
        sigma_fission_b=np.array([0.58, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        removal_b=np.array([2.2930, 1.4900, 0.3759, 0.2935, 0.2000, 0.0900, 0.0100, 0.0]),
        nu=np.array([2.91, 2.58, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        scatter_b=_scatter(
            {
                (1, 2): 1.2800,
                (1, 3): 0.7800,
                (1, 4): 0.2000,
                (1, 5): 0.0300,
                (1, 6): 0.0030,
                (2, 3): 1.0500,
                (2, 4): 0.4200,
                (2, 5): 0.0100,
                (2, 6): 0.0100,
                (3, 4): 0.3300,
                (3, 5): 0.0400,
                (3, 6): 0.0050,
                (3, 7): 0.0009,
                (4, 5): 0.2900,
                (4, 6): 0.0030,
                (4, 7): 0.0005,
                (5, 6): 0.1800,
                (5, 7): 0.0200,
                (6, 7): 0.0900,
                (7, 8): 0.0100,
            }
        ),
    ),
    "u235": MaterialXS(
        name="U-235",
        sigma_tr_b=np.array([4.2, 4.8, 6.2, 8.7, 11.7, 13.9, 17.7, 33.0]),
        sigma_capture_b=np.array([0.0400, 0.0900, 0.18, 0.32, 0.53, 0.79, 1.71, 5.76]),
        sigma_fission_b=np.array([1.23, 1.24, 1.18, 1.40, 1.74, 2.16, 4.36, 15.06]),
        removal_b=np.array([1.3940, 0.8530, 0.4746, 0.3120, 0.1500, 0.0800, 0.0100, 0.0]),
        nu=np.array([2.90, 2.59, 2.48, 2.44, 2.43, 2.42, 2.42, 2.42]),
        scatter_b=_scatter(
            {
                (1, 2): 0.7200,
                (1, 3): 0.4800,
                (1, 4): 0.1600,
                (1, 5): 0.0300,
                (1, 6): 0.0040,
                (2, 3): 0.7200,
                (2, 4): 0.1200,
                (2, 5): 0.0100,
                (2, 6): 0.0030,
                (3, 4): 0.4300,
                (3, 5): 0.0400,
                (3, 6): 0.0040,
                (3, 7): 0.0006,
                (4, 5): 0.2900,
                (4, 6): 0.0200,
                (4, 7): 0.0020,
                (5, 6): 0.1400,
                (5, 7): 0.0100,
                (6, 7): 0.0800,
                (7, 8): 0.0100,
            }
        ),
    ),
}
