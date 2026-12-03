# ePCP-SAFT Parameters

This directory contains files with parameters for the ePCP-SAFT equation of state: PCP-SAFT with the ion-ion contributions (Debye-Hückel, mean spherical approximation, and both with ion pairing: BiDH, BiMSA), the Born contribution and the permittivity model of [Rueben et al. (2024b)](https://doi.org/10.1021/acs.jced.4c00347).
The publications are provided in the [`literature.bib`](literature.bib) file.

All PCP-SAFT parameters are identical to the files in [`../pcsaft`](../pcsaft). Only parameters that do not exist in PCP-SAFT are added.

## Pure Substance Parameters

| file | description | publication(s) |
| - | - | :-: |
| [`esper2023_w_permittivity_added.json`](esper2023_w_permittivity_added.json) | copy of [`../pcsaft/esper2023.json`](../pcsaft/esper2023.json); permittivity parameters added for 753 substances (not published) | [&#128279;](https://doi.org/10.1021/acs.iecr.3c02255) |

## Binary Parameters

The binary parameters of PCP-SAFT, e.g. [`../pcsaft/rehner2023_binary.json`](../pcsaft/rehner2023_binary.json), are read
unchanged.

## Permittivity Parameters

`permittivity_record` with `PerturbationTheory` parameters ([Rueben et al. 2022](https://doi.org/10.1016/j.fluid.2021.113346), [Rueben et al. 2024a](https://doi.org/10.1021/acs.jced.3c00323)) for 753 substances
(not published),
fitted with the liquid density of the PCP-SAFT parameters of the respective substance (the fitting scripts are not part
of this repository): DDB data (filter of Rueben et al. 2024a without the pressure limit; experimental data only, duplicates and identical values removed), Huber loss,
scheme selection of Rueben et al. (2024a); water: scheme P prescribed (`dipole_scaling` 5.2607 D², `correlation_integral_parameter` 0.1320).

## Ions

This folder contains no ion parameters. All ion parameters (`m = 1`, `sigma`, `epsilon_k`, `z`, `permittivity_record` and ion-solvent `k_ij`) are fitted for ePCP-SAFT.
