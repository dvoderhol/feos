use super::PyPropertyAD;
use crate::eos::epcpsaft::epcpsaft_options;
use crate::error::PyFeosError;
use crate::parameter::PyParameters;
use feos::epcpsaft::{
    ElectrolyteDerivatives, ElectrolytePcpSaft, ElectrolytePcpSaftAD, ElectrolytePcpSaftParameter,
    electrolyte_properties_derivatives,
};
use feos_core::ad::ReactionEquilibrium;
use nalgebra::DVector;
use ndarray::{Array1, Array2, Array3};
use numpy::{PyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use quantity::{KELVIN, MOL, PASCAL};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use std::sync::Arc;

fn parse_parameter(name: &str, index: &[usize]) -> PyResult<ElectrolytePcpSaftParameter> {
    use ElectrolytePcpSaftParameter::*;
    let one = |f: fn(usize) -> ElectrolytePcpSaftParameter| match index {
        [i] => Ok(f(*i)),
        _ => Err(PyValueError::new_err(format!(
            "parameter `{name}` needs one component index"
        ))),
    };
    match name {
        "m" => one(M),
        "sigma" => one(Sigma),
        "epsilon_k" => one(EpsilonK),
        "mu" => one(Mu),
        "q" => one(Q),
        "dipole_scaling" => one(DipoleScaling),
        "polarizability_scaling" => one(PolarizabilityScaling),
        "correlation_integral_parameter" => one(CorrelationIntegralParameter),
        "k_ij" => match index {
            [i, j] => Ok(KIJ(*i, *j)),
            _ => Err(PyValueError::new_err(
                "parameter `k_ij` needs two component indices",
            )),
        },
        "ion_pairing" => match index {
            [i, j] => Ok(IonPairing(*i, *j)),
            _ => Err(PyValueError::new_err(
                "parameter `ion_pairing` needs two component indices",
            )),
        },
        "born_delta_cation" if index.is_empty() => Ok(BornDeltaCation),
        "born_delta_anion" if index.is_empty() => Ok(BornDeltaAnion),
        "dh_delta_cation" if index.is_empty() => Ok(DhDeltaCation),
        "dh_delta_anion" if index.is_empty() => Ok(DhDeltaAnion),
        "ion_pairing_shell" if index.is_empty() => Ok(IonPairingShell),
        _ => Err(PyValueError::new_err(format!(
            "unknown parameter `{name}` with indices {index:?}"
        ))),
    }
}

type ElectrolyteResult<'py> = (
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Bound<'py, PyArray1<bool>>,
);

/// names of the scalar results of [ElectrolyteDerivatives]
const SCALARS: [&str; 5] = [
    "ln_solvent_activity",
    "volume_difference",
    "residual_heat_capacity_difference",
    "residual_enthalpy_difference",
    "relative_enthalpy",
];

/// reaction as (stoichiometry, ln K0, T0 / K, Delta H0 / R / K, Delta c_p0 / R, (d Delta c_p / dT) / R / K^-1)
/// or as (stoichiometry, [a1, ..., a6]) with ln K = a1 + a2 T + a3 / T + a4 ln T + a5 / T^2 + a6 T^2
#[derive(FromPyObject)]
pub enum ReactionInput {
    HeatCapacity(Vec<f64>, f64, f64, f64, f64, f64),
    Coefficients(Vec<f64>, [f64; 6]),
}

#[pymethods]
impl PyPropertyAD {
    /// Properties of electrolyte solutions with ePCP-SAFT and their derivatives with respect to
    /// model parameters, evaluated in parallel for all rows of `input`.
    ///
    /// For every row, the solution and the pure solvent (amount of the solvent of the row, all
    /// other amounts exactly zero) are evaluated at the temperature and pressure of the row.
    ///
    /// Parameters
    /// ----------
    /// parameters : Parameters
    ///     The ePCP-SAFT parameters.
    /// derivatives : list[tuple[str, list[int]]]
    ///     Parameters for which derivatives are calculated, e.g. ``("sigma", [1])``,
    ///     ``("k_ij", [0, 1])``, ``("born_delta_cation", [])``. Names: m, sigma, epsilon_k, mu, q,
    ///     dipole_scaling, polarizability_scaling, correlation_integral_parameter, k_ij,
    ///     born_delta_cation, born_delta_anion, dh_delta_cation, dh_delta_anion, ion_pairing_shell, ion_pairing (indices
    ///     [cation, anion]).
    /// input : np.ndarray[float]
    ///     One row per state: temperature (K), pressure (Pa), amounts of all components (mol).
    ///     Every row must be electroneutral.
    /// solvent : int, optional
    ///     Index of the solvent. Defaults to 0.
    /// reactions : list[tuple], optional
    ///     Reaction equilibria, each as (stoichiometric coefficients of all components, ln K0,
    ///     T0 in K, standard reaction enthalpy at T0 divided by R in K, standard reaction heat
    ///     capacity at T0 divided by R, its temperature derivative divided by R in 1/K) (Knopf et
    ///     al. 2003, eq. 16) or as (stoichiometric coefficients of all components, [a1, ..., a6])
    ///     with ln K = a1 + a2 T + a3 / T + a4 ln T + a5 / T² + a6 T² (T in K); ln K in the
    ///     molality scale; the solvent may take part (activity relative to the pure solvent). The
    ///     amounts of a row are then the stoichiometric amounts; all results refer to the
    ///     equilibrium composition.
    /// solvent_molar_mass : float, optional
    ///     Molar mass of the solvent in kg/mol (molality scale of the equilibrium constants).
    ///     Defaults to that of water.
    /// max_eta, max_iter_cross_assoc, tol_cross_assoc, dq_variant, epcpsaft_variant, msa_packing,
    /// born_delta_cation, born_delta_anion, born_diameter, dh_delta_cation, dh_delta_anion, dh_delta_charge_scaling, ion_pairing_constant,
    /// ion_pairing_shell, bidh_dipole_factor, permittivity_offset, permittivity_offset_density,
    /// permittivity_offset_component : optional
    ///     Options of the equation of state, see `EquationOfState.epcpsaft`.
    ///
    /// Returns
    /// -------
    /// (dict[str, np.ndarray[float]], dict[str, np.ndarray[float]], np.ndarray[bool])
    ///     Values, derivatives and convergence status. Keys: ``ln_solvent_activity``,
    ///     ``volume_difference`` (volume of the solution minus volume of the pure solvent, m³),
    ///     ``residual_heat_capacity_difference`` (J/K), ``residual_enthalpy_difference`` (J),
    ///     ``relative_enthalpy`` (J), all with shape ``[n]``, ``ln_gamma`` with shape
    ///     ``[n, n_components]`` (mole-fraction scale; solutes: infinite dilution in the pure
    ///     solvent; solvent: pure solvent) and ``moles`` (equilibrium amounts, mol). The
    ///     derivatives have an additional last axis of length ``len(derivatives)``. Rows that did
    ///     not converge are NaN. The status is True for rows whose calculation returned without
    ///     error; their values are NaN where an iteration inside the model did not converge.
    #[staticmethod]
    #[pyo3(signature = (parameters, derivatives, input, solvent=0, max_eta=0.5, max_iter_cross_assoc=50, tol_cross_assoc=1e-10, dq_variant="dq35", epcpsaft_variant="dh", msa_packing="ions", born_delta_cation=0.0, born_delta_anion=0.0, born_diameter="hs", dh_delta_cation=0.0, dh_delta_anion=0.0, dh_delta_charge_scaling=false, ion_pairing_constant="shell", ion_pairing_shell=1.034, bidh_dipole_factor=0.25, permittivity_offset=vec![], permittivity_offset_density=vec![], permittivity_offset_component=0, reactions=vec![], solvent_molar_mass=0.018015268))]
    #[expect(clippy::too_many_arguments)]
    pub fn electrolyte_properties_derivatives<'py>(
        py: Python<'py>,
        parameters: PyParameters,
        derivatives: Vec<(String, Vec<usize>)>,
        input: PyReadonlyArray2<f64>,
        solvent: usize,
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
        reactions: Vec<ReactionInput>,
        solvent_molar_mass: f64,
    ) -> PyResult<ElectrolyteResult<'py>> {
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
        let parameters = parameters.try_convert()?;
        let model = Arc::new(
            ElectrolytePcpSaft::with_options(parameters, options).map_err(PyFeosError::from)?,
        );
        let derivatives = derivatives
            .iter()
            .map(|(name, index)| parse_parameter(name, index))
            .collect::<PyResult<Vec<_>>>()?;
        ElectrolytePcpSaftAD::new(model.clone())
            .check_derivatives(&derivatives)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let input = input.as_array().to_owned();
        let z = model.params().z.clone();
        let nc = z.len();
        if input.ncols() != 2 + nc {
            return Err(PyValueError::new_err(format!(
                "input needs 2 + {nc} columns (temperature, pressure, amounts), got {}",
                input.ncols()
            )));
        }
        if solvent >= nc {
            return Err(PyValueError::new_err(format!(
                "solvent index {solvent} out of range ({nc} components)"
            )));
        }
        for (i, row) in input.rows().into_iter().enumerate() {
            let n = row.iter().skip(2);
            let charge: f64 = n.clone().zip(&z).map(|(n, z)| n * z).sum();
            let scale: f64 = n.zip(&z).map(|(n, z)| (n * z).abs()).sum();
            if charge.abs() > 1e-12 * scale {
                return Err(PyValueError::new_err(format!(
                    "row {i} is not electroneutral (sum of n_i z_i = {charge})"
                )));
            }
        }
        let (n, np) = (input.nrows(), derivatives.len());
        let reactions: Vec<ReactionEquilibrium> = reactions
            .into_iter()
            .map(|reaction| {
                let r = match reaction {
                    ReactionInput::HeatCapacity(nu, ln_k0, t0, dh0, dcp0, dcp_dt) => {
                        ReactionEquilibrium::from_heat_capacity(
                            DVector::from_vec(nu),
                            ln_k0,
                            t0,
                            dh0,
                            dcp0,
                            dcp_dt,
                        )
                    }
                    ReactionInput::Coefficients(nu, a) => {
                        ReactionEquilibrium::new(DVector::from_vec(nu), a)
                    }
                };
                if r.stoichiometry.len() != nc {
                    return Err(PyValueError::new_err(format!(
                        "reaction needs {nc} stoichiometric coefficients, got {}",
                        r.stoichiometry.len()
                    )));
                }
                Ok(r)
            })
            .collect::<PyResult<_>>()?;
        for r in &reactions {
            let charge: f64 = r.stoichiometry.iter().zip(&z).map(|(nu, z)| nu * z).sum();
            if charge.abs() > 1e-12 {
                return Err(PyValueError::new_err(format!(
                    "reaction {:?} does not conserve charge",
                    r.stoichiometry.as_slice()
                )));
            }
        }

        let row = |i: usize| {
            let r = input.row(i);
            let moles = DVector::from_iterator(nc, r.iter().skip(2).copied()) * MOL;
            electrolyte_properties_derivatives(
                &model,
                &derivatives,
                r[0] * KELVIN,
                r[1] * PASCAL,
                &moles,
                solvent,
                solvent_molar_mass,
                &reactions,
            )
        };
        let results: Vec<_> = py.detach(|| {
            #[cfg(feature = "rayon")]
            let r = (0..n).into_par_iter().map(row).collect();
            #[cfg(not(feature = "rayon"))]
            let r = (0..n).map(row).collect();
            r
        });

        let mut scalars = [(); 5].map(|_| Array1::from_elem(n, f64::NAN));
        let mut scalar_grads = [(); 5].map(|_| Array2::from_elem((n, np), f64::NAN));
        let mut ln_gamma = Array2::from_elem((n, nc), f64::NAN);
        let mut ln_gamma_grad = Array3::from_elem((n, nc, np), f64::NAN);
        let mut moles = Array2::from_elem((n, nc), f64::NAN);
        let mut moles_grad = Array3::from_elem((n, nc, np), f64::NAN);
        let mut status = Array1::from_elem(n, false);
        for (i, result) in results.into_iter().enumerate() {
            let Ok(e): Result<ElectrolyteDerivatives, _> = result else {
                continue;
            };
            status[i] = true;
            let s = [
                &e.ln_solvent_activity,
                &e.volume_difference,
                &e.residual_heat_capacity_difference,
                &e.residual_enthalpy_difference,
                &e.relative_enthalpy,
            ];
            for (q, vg) in s.iter().enumerate() {
                scalars[q][i] = vg.value;
                for k in 0..np {
                    scalar_grads[q][(i, k)] = vg.gradient[k];
                }
            }
            for (c, vg) in e.ln_gamma.iter().enumerate() {
                ln_gamma[(i, c)] = vg.value;
                for k in 0..np {
                    ln_gamma_grad[(i, c, k)] = vg.gradient[k];
                }
            }
            for (c, vg) in e.moles.iter().enumerate() {
                moles[(i, c)] = vg.value;
                for k in 0..np {
                    moles_grad[(i, c, k)] = vg.gradient[k];
                }
            }
        }
        let values = PyDict::new(py);
        let gradients = PyDict::new(py);
        for (q, name) in SCALARS.iter().enumerate() {
            values.set_item(name, scalars[q].to_pyarray(py))?;
            gradients.set_item(name, scalar_grads[q].to_pyarray(py))?;
        }
        values.set_item("ln_gamma", ln_gamma.to_pyarray(py))?;
        gradients.set_item("ln_gamma", ln_gamma_grad.to_pyarray(py))?;
        values.set_item("moles", moles.to_pyarray(py))?;
        gradients.set_item("moles", moles_grad.to_pyarray(py))?;
        Ok((values, gradients, status.to_pyarray(py)))
    }
}
