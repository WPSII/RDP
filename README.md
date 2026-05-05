# RDP 530 MWth Preliminary Model

This workspace now contains a first-pass Python model for the NUEN 601 reactor design project. The implementation is organized around the early work packages that drive the rest of the assignment:

- geometry and fuel-element inventory
- zero-dimensional 8-group neutronics with leakage
- flux normalization at 530 MWth
- first-pass thermal-hydraulic sizing for average and hottest channels

## Run

Prepare or check the workspace virtual environment:

```powershell
.\build.ps1
```

Then run the model:

```powershell
& ".\.venv\Scripts\python.exe" .\rdp_530MWth_model.py
```

## Outputs

Running the script creates fresh-core and used-core result folders under `outputs/`. Each case folder contains:

- `summary.md`
- `keff_vs_enrichment.png`
- `normalized_group_flux.png`
- `homogenized_cross_sections.csv`
- `multigroup_flux_heatmap.png`
- `keff_dimension_sensitivity.png`
- `hottest_channel_temperatures.png`
- `temperature_heatmap.png`
- `core_top_down_layout.png`
- `unit_cell_zoom.png`

## Data Sources and Assumptions

- 8-group cross sections and scattering matrices are transcribed from pages 4 and 5 of `RDP Instructions.pdf`.
- Stainless steel 316 is approximated as iron for neutronics, per the assignment statement.
- Sodium and iron densities are treated as design assumptions because the assignment excerpt provides only the uranium metal density.
- The thermal model uses a simple single-channel resistance network and a liquid-metal heat transfer correlation for a first pass.

## Next Extensions

- refine sodium and cladding properties versus temperature
- add alternate BOL targets such as `k_eff = 1.020`
- calibrate hot-channel factors against a more explicit pin-power distribution
- fold the generated figures into the final report package
