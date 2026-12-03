use super::PyEquationOfState;
use crate::error::PyFeosError;
use crate::ideal_gas::IdealGasModel;
use crate::parameter::PyParametersOrGcParameters;
use crate::residual::ResidualModel;
use crate::state::PyState;
use feos::epcpsaft::{
    BornDiameter, DQVariants, ElectrolytePcpSaft, ElectrolytePcpSaftOptions,
    ElectrolytePcpSaftVariants, MsaPacking, PairingConstant,
};
use feos_core::{EquationOfState, ReferenceSystem, ResidualDyn, StateHD};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

fn epcpsaft_variant(epcpsaft_variant: &str) -> PyResult<ElectrolytePcpSaftVariants> {
    match epcpsaft_variant {
        "dh" => Ok(ElectrolytePcpSaftVariants::DebyeHueckel),
        "msa" => Ok(ElectrolytePcpSaftVariants::MeanSphericalApproximation),
        "bidh" => Ok(ElectrolytePcpSaftVariants::BiDH),
        "bimsa" => Ok(ElectrolytePcpSaftVariants::BiMSA),
        _ => Err(PyErr::new::<PyValueError, _>(
            r#"epcpsaft_variant must be "dh", "msa", "bidh" or "bimsa""#,
        )),
    }
}

/// ePCP-SAFT options from the keyword arguments shared by all Python constructors.
#[expect(clippy::too_many_arguments)]
pub(crate) fn epcpsaft_options(
    max_eta: f64,
    max_iter_cross_assoc: usize,
    tol_cross_assoc: f64,
    dq_variant: &str,
    epcpsaft_variant: &str,
    msa_packing: &str,
    born_delta_cation: f64,
    born_delta_anion: f64,
    born_diameter: &str,
    dh_delta_cation: f64,
    dh_delta_anion: f64,
    dh_delta_charge_scaling: bool,
    ion_pairing_constant: &str,
    ion_pairing_shell: f64,
    bidh_dipole_factor: f64,
    permittivity_offset: Vec<f64>,
    permittivity_offset_density: Vec<f64>,
    permittivity_offset_component: usize,
) -> PyResult<ElectrolytePcpSaftOptions> {
    let born_diameter = match born_diameter {
        "hs" => BornDiameter::HardSphere,
        "sigma" => BornDiameter::Sigma,
        _ => {
            return Err(PyErr::new::<PyValueError, _>(
                r#"born_diameter must be "hs" or "sigma""#,
            ));
        }
    };
    let ion_pairing_constant = match ion_pairing_constant {
        "bjerrum" => PairingConstant::Bjerrum,
        "ebeling" => PairingConstant::Ebeling,
        "shell" => PairingConstant::Shell(ion_pairing_shell),
        _ => {
            return Err(PyErr::new::<PyValueError, _>(
                r#"ion_pairing_constant must be "bjerrum", "ebeling" or "shell""#,
            ));
        }
    };
    if permittivity_offset.len() > 12 {
        return Err(PyErr::new::<PyValueError, _>(
            "permittivity_offset: at most 12 coefficients",
        ));
    }
    let mut offset = [0.0; 12];
    offset[..permittivity_offset.len()].copy_from_slice(&permittivity_offset);
    if permittivity_offset_density.len() > 12 {
        return Err(PyErr::new::<PyValueError, _>(
            "permittivity_offset_density: at most 12 coefficients",
        ));
    }
    let mut offset_density = [0.0; 12];
    offset_density[..permittivity_offset_density.len()]
        .copy_from_slice(&permittivity_offset_density);
    let msa_packing = match msa_packing {
        "ions" => MsaPacking::Ions,
        "total" => MsaPacking::Total,
        _ => {
            return Err(PyErr::new::<PyValueError, _>(
                r#"msa_packing must be "ions" or "total""#,
            ));
        }
    };
    Ok(ElectrolytePcpSaftOptions {
        max_eta,
        max_iter_cross_assoc,
        tol_cross_assoc,
        dq_variant: self::dq_variant(dq_variant)?,
        epcpsaft_variant: self::epcpsaft_variant(epcpsaft_variant)?,
        msa_packing,
        born_delta_cation,
        born_delta_anion,
        born_diameter,
        dh_delta_cation,
        dh_delta_anion,
        dh_delta_charge_scaling,
        ion_pairing_constant,
        bidh_dipole_factor,
        permittivity_offset: offset,
        permittivity_offset_density: offset_density,
        permittivity_offset_component,
    })
}

fn dq_variant(dq_variant: &str) -> PyResult<DQVariants> {
    match dq_variant {
        "dq35" => Ok(DQVariants::DQ35),
        "dq44" => Ok(DQVariants::DQ44),
        _ => Err(PyErr::new::<PyValueError, _>(
            r#"dq_variant must be "dq35" or "dq44""#,
        )),
    }
}

#[pymethods]
impl PyEquationOfState {
    /// ePCP-SAFT equation of state: PCP-SAFT with ion-ion contributions (Debye-Hückel, mean
    /// spherical approximation, or either with ion pairing), a Born contribution and the
    /// permittivity model of Rueben et al. (2024).
    ///
    /// Parameters
    /// ----------
    /// parameters : Parameters
    ///     The parameters of the ePCP-SAFT equation of state to use.
    /// max_eta : float, optional
    ///     Maximum packing fraction. Defaults to 0.5.
    /// max_iter_cross_assoc : unsigned integer, optional
    ///     Maximum number of iterations for cross association. Defaults to 50.
    /// tol_cross_assoc : float, optional
    ///     Tolerance for convergence of cross association. Defaults to 1e-10.
    /// dq_variant : "dq35" | "dq44", optional
    ///     Combination rule used in the dipole/quadrupole term. Defaults to "dq35"
    /// epcpsaft_variant : "dh" | "msa" | "bidh" | "bimsa", optional
    ///     Term for the electrostatic interactions between ions: Debye-Hückel ("dh"), mean
    ///     spherical approximation of the primitive model ("msa"), Debye-Hückel with ion pairing
    ///     ("bidh") or binding mean spherical approximation ("bimsa"). The ion pairing of a cation
    ///     and an anion uses the association constant of `ion_pairing_constant` times
    ///     exp(`ion_pairing`) of the binary record. Defaults to "dh".
    /// msa_packing : "ions" | "total", optional
    ///     Species in the packing term of the MSA and BiMSA: ions only (primitive model) or all
    ///     species (excluded volume of the solvent included). Defaults to "ions".
    /// born_delta_cation : float, optional
    ///     Correction added to the diameter of all cations in the Born term (in Angstrom). Defaults to 0.
    /// born_delta_anion : float, optional
    ///     Correction added to the diameter of all anions in the Born term (in Angstrom). Defaults to 0.
    /// born_diameter : "hs" | "sigma", optional
    ///     Base of the ion diameters in the Born term: hard-sphere diameter 0.88 σ_i ("hs"; Held et
    ///     al. 2014) or σ_i ("sigma"; Bülow et al. 2021). Defaults to "hs".
    /// dh_delta_cation : float, optional
    ///     Correction added to the diameter of all cations in the Debye-Hückel term of the variants "dh"
    ///     and "bidh" (in Angstrom; in "bidh" not in the contact distance of the ion pairs). Defaults to 0.
    /// dh_delta_anion : float, optional
    ///     Correction added to the diameter of all anions in the Debye-Hückel term of the variants "dh"
    ///     and "bidh" (in Angstrom; in "bidh" not in the contact distance of the ion pairs). Defaults to 0.
    /// dh_delta_charge_scaling : bool, optional
    ///     Multiply `dh_delta_cation` and `dh_delta_anion` by the charge number |z_i| of each ion.
    ///     Defaults to False.
    /// ion_pairing_constant : "bjerrum" | "ebeling" | "shell", optional
    ///     Association constant of the ion pairs of the variants "bidh" and "bimsa": Bjerrum
    ///     (zero below l_B |z_i z_j| / d_ij = 2), Ebeling (analytic), or the Bjerrum integral over the
    ///     shell from d_ij to `ion_pairing_shell` times d_ij (contact pairs). Defaults to "shell".
    /// ion_pairing_shell : float, optional
    ///     Binding distance relative to the distance of closest approach for
    ///     `ion_pairing_constant="shell"` (adjustable parameter "ion_pairing_shell"). Defaults to 1.034
    ///     (Naseri Boroujeni et al. 2024).
    /// bidh_dipole_factor : float, optional
    ///     Factor of the interaction of the dipole of the ion pairs with the ionic atmosphere in the
    ///     variant "bidh" (0: without; 0.25: inner permittivity of the pair 0, Naseri Boroujeni et al.
    ///     2023). Defaults to 0.25.
    /// permittivity_offset : list[float], optional
    ///     Coefficients c_k (at most 12) of the offset sum_k c_k tau^k, tau = (T/K - 298.15)/100, added to
    ///     the relative permittivity. Defaults to no offset.
    /// permittivity_offset_density : list[float], optional
    ///     Coefficients d_k (at most 12) of the reference density rho_ref(T) = sum_k d_k tau^k in 1/A^3 of the
    ///     component `permittivity_offset_component`; the offset is multiplied by rho_c / rho_ref(T).
    ///     Defaults to no scaling.
    /// permittivity_offset_component : int, optional
    ///     Index of the (neutral) component whose density rho_c scales the offset. Defaults to 0.
    ///
    /// Returns
    /// -------
    /// EquationOfState
    ///     The ePCP-SAFT equation of state that can be used to compute thermodynamic
    ///     states.
    #[staticmethod]
    #[pyo3(
        signature = (parameters, max_eta=0.5, max_iter_cross_assoc=50, tol_cross_assoc=1e-10, dq_variant="dq35", epcpsaft_variant="dh", msa_packing="ions", born_delta_cation=0.0, born_delta_anion=0.0, born_diameter="hs", dh_delta_cation=0.0, dh_delta_anion=0.0, dh_delta_charge_scaling=false, ion_pairing_constant="shell", ion_pairing_shell=1.034, bidh_dipole_factor=0.25, permittivity_offset=vec![], permittivity_offset_density=vec![], permittivity_offset_component=0)
    )]
    #[expect(clippy::too_many_arguments)]
    pub fn epcpsaft(
        parameters: PyParametersOrGcParameters,
        max_eta: f64,
        max_iter_cross_assoc: usize,
        tol_cross_assoc: f64,
        dq_variant: &str,
        epcpsaft_variant: &str,
        msa_packing: &str,
        born_delta_cation: f64,
        born_delta_anion: f64,
        born_diameter: &str,
        dh_delta_cation: f64,
        dh_delta_anion: f64,
        dh_delta_charge_scaling: bool,
        ion_pairing_constant: &str,
        ion_pairing_shell: f64,
        bidh_dipole_factor: f64,
        permittivity_offset: Vec<f64>,
        permittivity_offset_density: Vec<f64>,
        permittivity_offset_component: usize,
    ) -> PyResult<Self> {
        let options = epcpsaft_options(
            max_eta,
            max_iter_cross_assoc,
            tol_cross_assoc,
            dq_variant,
            epcpsaft_variant,
            msa_packing,
            born_delta_cation,
            born_delta_anion,
            born_diameter,
            dh_delta_cation,
            dh_delta_anion,
            dh_delta_charge_scaling,
            ion_pairing_constant,
            ion_pairing_shell,
            bidh_dipole_factor,
            permittivity_offset,
            permittivity_offset_density,
            permittivity_offset_component,
        )?;
        let parameters = match parameters {
            PyParametersOrGcParameters::Parameters(parameters) => parameters.try_convert(),
            PyParametersOrGcParameters::GcParameters(parameters) => {
                parameters.try_convert_homosegmented()
            }
        }?;
        let residual = ResidualModel::ElectrolytePcpSaft(
            ElectrolytePcpSaft::with_options(parameters, options).map_err(PyFeosError::from)?,
        );
        let ideal_gas = vec![IdealGasModel::NoModel; residual.components()];
        Ok(Self(Arc::new(EquationOfState::new(ideal_gas, residual))))
    }
}

#[pymethods]
impl PyState {
    /// Relative permittivity of the state (ePCP-SAFT only).
    ///
    /// Returns
    /// -------
    /// float
    fn permittivity(&self) -> PyResult<f64> {
        let s = &self.0;
        let eos = match &s.eos.residual {
            ResidualModel::ElectrolytePcpSaft(eos) => eos,
            _ => {
                return Err(PyErr::new::<PyValueError, _>(
                    "The permittivity is only available for ePCP-SAFT.",
                ));
            }
        };
        let partial_density = &s.molefracs * s.density.into_reduced();
        let state = StateHD::new_density(s.temperature.into_reduced(), partial_density);
        eos.permittivity(&state)
            .ok_or_else(|| PyErr::new::<PyValueError, _>("A component has no permittivity record."))
    }
}
