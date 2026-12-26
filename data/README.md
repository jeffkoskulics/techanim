# GDSII / OASIS Layout Data Directory

Place openly licensed `.gds`, `.gds.gz`, or `.oas` semiconductor layout files here.
All `*.gds`, `*.gds.gz`, `*.gds2`, `*.oas`, and `*.oasis` files are ignored by `.gitignore`
and are never committed to this public repository.

## Synthetic & Openly Licensed Layout Sources

All built-in layouts in `gds_sem/scribe_generator.py` are **100% synthetic original geometry**
released under this repository's **MIT License**.

When rendering real semiconductor layouts, use openly licensed open-source PDK and chip repositories:

| Feature Target | Open-Source Repository | License |
| --- | --- | --- |
| Digital logic & standard cells | [SkyWater 130nm PDK (`google/skywater-pdk`)](https://github.com/google/skywater-pdk) / [OpenLane (`The-OpenROAD-Project/OpenLane`)](https://github.com/The-OpenROAD-Project/OpenLane) | Apache-2.0 |
| Digital logic (180nm) | [GlobalFoundries 180nm MCU PDK (`google/gf180mcu-pdk`)](https://github.com/google/gf180mcu-pdk) | Apache-2.0 |
| Dense repeating SRAM arrays (proxy for on-chip DRAM cache) | [OpenRAM Sky130 SRAM Macros (`VLSIDA/sky130_sram_macros`)](https://github.com/VLSIDA/sky130_sram_macros) | Apache-2.0 |
| IO / padframe / power grid | [Efabless Caravel Harness (`efabless/caravel`)](https://github.com/efabless/caravel) | Apache-2.0 |
| Scribe-line features (seal rings, Box-in-Box & AIM overlay targets, CD gratings, dummy fill) | Programmatically generated via `gds_sem.scribe_generator` | MIT (this repo) |
