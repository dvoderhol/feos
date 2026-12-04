//! ePCP-SAFT with model parameters as dual numbers (derivatives with respect to model parameters).
use super::{ElectrolytePcpSaft, ElectrolytePcpSaftVariants};
use crate::epcpsaft::parameters::ElectrolytePcpSaftPars;
use feos_core::ad::{ElectrolyteProperties, ReactionEquilibrium};
use feos_core::{FeosError, FeosResult, Residual, StateHD};
use nalgebra::{Const, DVector, Dyn, U1};
use num_dual::{Derivative, DualNum, DualSVec};
use quantity::{JOULE, KELVIN, METER, Moles, Pressure, Temperature};
use std::f64::consts::FRAC_PI_6;
use std::sync::Arc;

/// Adjustable parameters of ePCP-SAFT (component indices as in the parameter set).
///
/// The association parameters are adjusted per pair of components: `AssociationEnergy(i, j)` and
/// `AssociationVolume(i, j)` are the epsilon_k_ab and kappa_ab of all site pairs of components `i`
/// and `j` (A-B and C-C), whether given in binary records or combined from pure-component values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ElectrolytePcpSaftParameter {
    M(usize),
    Sigma(usize),
    EpsilonK(usize),
    Mu(usize),
    Q(usize),
    KIJ(usize, usize),
    DipoleScaling(usize),
    PolarizabilityScaling(usize),
    CorrelationIntegralParameter(usize),
    BornDeltaCation,
    BornDeltaAnion,
    /// correction of the diameter of all cations in the Debye-Hückel term
    DhDeltaCation,
    /// correction of the diameter of all anions in the Debye-Hückel term
    DhDeltaAnion,
    /// binding distance factor θ of the contact-shell association constant (BiDH, BiMSA)
    IonPairingShell,
    /// logarithm of the factor of the association constant of a cation and an anion (BiDH, BiMSA)
    IonPairing(usize, usize),
    /// association energy epsilon_k_ab of all site pairs of components i and j
    AssociationEnergy(usize, usize),
    /// association volume kappa_ab of all site pairs of components i and j
    AssociationVolume(usize, usize),
}

/// ePCP-SAFT with all adjustable parameters of the type `D`.
///
/// `ElectrolytePcpSaftAD<f64>` is identical to [ElectrolytePcpSaft]; [ElectrolytePcpSaftAD::derivatives] seeds the
/// derivatives with respect to selected parameters.
#[derive(Clone)]
pub struct ElectrolytePcpSaftAD<D> {
    model: Arc<ElectrolytePcpSaft>,
    pub params: ElectrolytePcpSaftPars<D>,
    /// hard-chain term evaluated (m != 1 for any component, or derivatives with respect to m)
    hard_chain: bool,
}

impl ElectrolytePcpSaftAD<f64> {
    pub fn new(model: Arc<ElectrolytePcpSaft>) -> Self {
        let params = model.params.clone();
        let hard_chain = model.hard_chain;
        Self {
            model,
            params,
            hard_chain,
        }
    }

    /// Model with derivatives with respect to `parameters` (gradient component k
    /// corresponds to `parameters[k]`).
    pub fn derivatives<const P: usize>(
        &self,
        parameters: [ElectrolytePcpSaftParameter; P],
    ) -> FeosResult<ElectrolytePcpSaftAD<DualSVec<f64, P>>> {
        self.derivatives_partial(&parameters)
    }

    /// Model with derivatives with respect to at most `P` parameters (gradient component k
    /// corresponds to `parameters[k]`; components `parameters.len()..P` are zero).
    pub fn derivatives_partial<const P: usize>(
        &self,
        parameters: &[ElectrolytePcpSaftParameter],
    ) -> FeosResult<ElectrolytePcpSaftAD<DualSVec<f64, P>>> {
        use ElectrolytePcpSaftParameter::*;
        if parameters.len() > P {
            return Err(FeosError::IncompatibleParameters(format!(
                "{} parameters, but only {P} derivative components",
                parameters.len()
            )));
        }
        let p0 = &self.params;
        let n = p0.m.len();
        let mut p = p0.map(DualSVec::from);
        let error = |msg: String| Err(FeosError::IncompatibleParameters(msg));
        let variant = self.model.options.epcpsaft_variant;
        let pairing = matches!(
            variant,
            ElectrolytePcpSaftVariants::BiDH | ElectrolytePcpSaftVariants::BiMSA
        );
        check_duplicates(parameters)?;
        for (k, &parameter) in parameters.iter().enumerate() {
            let seed = |x: &mut DualSVec<f64, P>| {
                x.eps = Derivative::derivative_generic(Const::<P>, U1, k)
            };
            let component = match parameter {
                M(i)
                | Sigma(i)
                | EpsilonK(i)
                | Mu(i)
                | Q(i)
                | DipoleScaling(i)
                | PolarizabilityScaling(i)
                | CorrelationIntegralParameter(i) => Some(i),
                KIJ(i, j)
                | IonPairing(i, j)
                | AssociationEnergy(i, j)
                | AssociationVolume(i, j) => Some(i.max(j)),
                BornDeltaCation | BornDeltaAnion | DhDeltaCation | DhDeltaAnion
                | IonPairingShell => None,
            };
            if component.is_some_and(|i| i >= n) {
                return error(format!("{parameter:?}: component index out of range"));
            }
            match parameter {
                M(i) => seed(&mut p.m[i]),
                Sigma(i) => seed(&mut p.sigma[i]),
                EpsilonK(i) => {
                    if p0.epsilon_k[i] == 0.0 {
                        return error(format!(
                            "{parameter:?}: epsilon_k = 0, sqrt(epsilon_k_i epsilon_k_j) is not differentiable"
                        ));
                    }
                    seed(&mut p.epsilon_k[i])
                }
                Mu(i) => {
                    if !p0.dipole_comp.contains(&i) {
                        return error(format!(
                            "{parameter:?}: mu = 0, the dipole term does not include this component"
                        ));
                    }
                    seed(&mut p.mu[i])
                }
                Q(i) => {
                    if !p0.quadpole_comp.contains(&i) {
                        return error(format!(
                            "{parameter:?}: q = 0, the quadrupole term does not include this component"
                        ));
                    }
                    seed(&mut p.q[i])
                }
                KIJ(i, j) => {
                    if i == j || p0.z[i] * p0.z[j] > 0.0 {
                        return error(format!(
                            "{parameter:?}: k_ij is fixed (i = j or ions of the same charge sign)"
                        ));
                    }
                    seed(&mut p.k_ij[(i, j)]);
                    seed(&mut p.k_ij[(j, i)]);
                }
                DipoleScaling(i) | PolarizabilityScaling(i) | CorrelationIntegralParameter(i) => {
                    let Some(perm) = p.permittivity.as_mut() else {
                        return error(format!("{parameter:?}: no permittivity records"));
                    };
                    let index = match parameter {
                        DipoleScaling(_) => 0,
                        PolarizabilityScaling(_) => 1,
                        _ => 2,
                    };
                    seed(&mut perm[index][i])
                }
                BornDeltaCation => seed(&mut p.born_delta[0]),
                BornDeltaAnion => seed(&mut p.born_delta[1]),
                DhDeltaCation | DhDeltaAnion => {
                    if !matches!(
                        variant,
                        ElectrolytePcpSaftVariants::DebyeHueckel | ElectrolytePcpSaftVariants::BiDH
                    ) {
                        return error(format!(
                            "{parameter:?}: the Debye-Hückel diameter is used only by the variants DebyeHueckel and BiDH"
                        ));
                    }
                    seed(&mut p.dh_delta[usize::from(parameter == DhDeltaAnion)])
                }
                IonPairingShell | IonPairing(..) if !pairing => {
                    return error(format!(
                        "{parameter:?}: ion pairing is used only by the variants BiDH and BiMSA"
                    ));
                }
                IonPairingShell => {
                    if !matches!(
                        self.model.options.ion_pairing_constant,
                        super::PairingConstant::Shell(_)
                    ) {
                        return error(format!(
                            "{parameter:?}: the association constant is not the contact-shell constant"
                        ));
                    }
                    seed(&mut p.shell_factor)
                }
                IonPairing(i, j) => {
                    if p0.z[i] * p0.z[j] >= 0.0 {
                        return error(format!(
                            "{parameter:?}: ion pairing only between a cation and an anion"
                        ));
                    }
                    seed(&mut p.ion_pairing[(i, j)]);
                    seed(&mut p.ion_pairing[(j, i)]);
                }
                AssociationEnergy(i, j) | AssociationVolume(i, j) => {
                    let a = &self.model.parameters.association;
                    let index = usize::from(matches!(parameter, AssociationVolume(..)));
                    let pair = |k: usize, l: usize| (k, l) == (i, j) || (k, l) == (j, i);
                    let mut found = false;
                    for (k, b) in a.binary_ab.iter().enumerate() {
                        if pair(a.sites_a[b.id1].assoc_comp, a.sites_b[b.id2].assoc_comp) {
                            seed(&mut p.association_ab[index][k]);
                            found = true;
                        }
                    }
                    for (k, b) in a.binary_cc.iter().enumerate() {
                        if pair(a.sites_c[b.id1].assoc_comp, a.sites_c[b.id2].assoc_comp) {
                            seed(&mut p.association_cc[index][k]);
                            found = true;
                        }
                    }
                    if !found {
                        return error(format!(
                            "{parameter:?}: no association between components {i} and {j}"
                        ));
                    }
                }
            }
        }
        let hard_chain = self.hard_chain || parameters.iter().any(|p| matches!(p, M(_)));
        Ok(ElectrolytePcpSaftAD {
            model: self.model.clone(),
            params: p.map(|x| x),
            hard_chain,
        })
    }
}

impl<D: DualNum<Primitive = f64> + Copy> Residual<Dyn, D> for ElectrolytePcpSaftAD<D> {
    fn components(&self) -> usize {
        self.params.m.len()
    }

    type Real = ElectrolytePcpSaftAD<f64>;
    type Lifted<D2: DualNum<Primitive = f64, Inner = D> + Copy> = ElectrolytePcpSaftAD<D2>;

    fn re(&self) -> Self::Real {
        ElectrolytePcpSaftAD {
            model: self.model.clone(),
            params: self.params.map(|x| x.re()),
            hard_chain: self.hard_chain,
        }
    }

    fn lift<D2: DualNum<Primitive = f64, Inner = D> + Copy>(&self) -> Self::Lifted<D2> {
        ElectrolytePcpSaftAD {
            model: self.model.clone(),
            params: self.params.map(|x| D2::from_inner(&x)),
            hard_chain: self.hard_chain,
        }
    }

    fn compute_max_density(&self, molefracs: &DVector<D>) -> D {
        let p = &self.params;
        let msigma3 = p.m.component_mul(&p.sigma.map(|v| v.powi(3)));
        (msigma3.dot(molefracs) * FRAC_PI_6).recip() * self.model.options.max_eta
    }

    fn for_each_contribution(&self, state: &StateHD<D>, f: impl FnMut(&'static str, D)) {
        self.model
            .for_each_contribution_with(&self.params, state, self.hard_chain, f)
    }
}

/// Number of derivatives evaluated simultaneously by [electrolyte_properties_derivatives].
pub const ELECTROLYTE_GRADIENT_CHUNK: usize = 8;

/// Error if a parameter is requested more than once (k_ij and k_ji are the same parameter).
fn check_duplicates(parameters: &[ElectrolytePcpSaftParameter]) -> FeosResult<()> {
    use ElectrolytePcpSaftParameter::{IonPairing, KIJ};
    for (k, &parameter) in parameters.iter().enumerate() {
        let same = |&q: &ElectrolytePcpSaftParameter| match (q, parameter) {
            (KIJ(a, b), KIJ(c, d)) | (IonPairing(a, b), IonPairing(c, d)) => {
                (a, b) == (c, d) || (a, b) == (d, c)
            }
            _ => q == parameter,
        };
        if parameters[..k].iter().any(same) {
            return Err(FeosError::IncompatibleParameters(format!(
                "{parameter:?}: requested more than once"
            )));
        }
    }
    Ok(())
}

impl ElectrolytePcpSaftAD<f64> {
    /// Error if the derivatives with respect to `parameters` cannot be calculated (unknown
    /// component, fixed parameter, duplicates; any number of parameters).
    pub fn check_derivatives(&self, parameters: &[ElectrolytePcpSaftParameter]) -> FeosResult<()> {
        check_duplicates(parameters)?;
        for chunk in parameters.chunks(ELECTROLYTE_GRADIENT_CHUNK) {
            self.derivatives_partial::<ELECTROLYTE_GRADIENT_CHUNK>(chunk)?;
        }
        Ok(())
    }
}

/// A value and its derivatives with respect to model parameters.
#[derive(Clone, Debug)]
pub struct ValueGradient {
    pub value: f64,
    pub gradient: DVector<f64>,
}

/// [feos_core::ad::ElectrolyteProperties] (SI units: m³, J/K, J) and their derivatives with
/// respect to model parameters.
#[derive(Clone, Debug)]
pub struct ElectrolyteDerivatives {
    pub ln_solvent_activity: ValueGradient,
    pub ln_gamma: Vec<ValueGradient>,
    pub moles: Vec<ValueGradient>,
    pub volume_difference: ValueGradient,
    pub residual_heat_capacity_difference: ValueGradient,
    pub residual_enthalpy_difference: ValueGradient,
    pub relative_enthalpy: ValueGradient,
}

/// Electrolyte properties ([feos_core::ad::ElectrolyteProperties]) at `temperature`, `pressure`
/// and amounts `moles` with the solvent `solvent`, in chemical equilibrium for `reactions`
/// (molality scale with `solvent_molar_mass` in kg/mol; see
/// [ElectrolyteProperties::with_reactions]), and their derivatives with respect to `parameters`
/// (any number; evaluated in chunks of [ELECTROLYTE_GRADIENT_CHUNK]). Every reaction must
/// conserve charge.
#[expect(clippy::too_many_arguments)]
pub fn electrolyte_properties_derivatives(
    model: &Arc<ElectrolytePcpSaft>,
    parameters: &[ElectrolytePcpSaftParameter],
    temperature: Temperature,
    pressure: Pressure,
    moles: &Moles<DVector<f64>>,
    solvent: usize,
    solvent_molar_mass: f64,
    reactions: &[ReactionEquilibrium],
) -> FeosResult<ElectrolyteDerivatives> {
    const P: usize = ELECTROLYTE_GRADIENT_CHUNK;
    check_duplicates(parameters)?;
    let z = &model.params().z;
    for r in reactions {
        let charge: f64 = r
            .stoichiometry
            .iter()
            .zip(z.iter())
            .map(|(nu, z)| nu * z)
            .sum();
        if r.stoichiometry.len() != z.len() || charge.abs() > 1e-12 {
            return Err(FeosError::IncompatibleParameters(format!(
                "reaction {:?} does not conserve charge",
                r.stoichiometry.as_slice()
            )));
        }
    }
    let n = moles.len();
    let np = parameters.len();
    let new = |v: f64| ValueGradient {
        value: v,
        gradient: DVector::zeros(np),
    };
    let ad = ElectrolytePcpSaftAD::new(model.clone());
    let mut out: Option<ElectrolyteDerivatives> = None;
    let chunks: Vec<_> = if parameters.is_empty() {
        vec![&parameters[..0]]
    } else {
        parameters.chunks(P).collect()
    };
    let mut offset = 0;
    for chunk in chunks {
        let eos = ad.derivatives_partial::<P>(chunk)?;
        let e = ElectrolyteProperties::with_reactions(
            &eos,
            temperature,
            pressure,
            moles,
            solvent,
            solvent_molar_mass,
            reactions,
        )?;
        let values = [
            e.ln_solvent_activity,
            e.volume_difference.convert_into(METER * METER * METER),
            e.residual_heat_capacity_difference
                .convert_into(JOULE / KELVIN),
            e.residual_enthalpy_difference.convert_into(JOULE),
            e.relative_enthalpy.convert_into(JOULE),
        ];
        let o = out.get_or_insert_with(|| ElectrolyteDerivatives {
            ln_solvent_activity: new(values[0].re),
            ln_gamma: e.ln_gamma.iter().map(|x| new(x.re)).collect(),
            moles: e.moles.iter().map(|x| new(x.re)).collect(),
            volume_difference: new(values[1].re),
            residual_heat_capacity_difference: new(values[2].re),
            residual_enthalpy_difference: new(values[3].re),
            relative_enthalpy: new(values[4].re),
        });
        let set = |target: &mut ValueGradient, x: &DualSVec<f64, P>| {
            let eps = x.eps.unwrap_generic(Const::<P>, U1);
            for k in 0..chunk.len() {
                target.gradient[offset + k] = eps[k];
            }
        };
        set(&mut o.ln_solvent_activity, &values[0]);
        set(&mut o.volume_difference, &values[1]);
        set(&mut o.residual_heat_capacity_difference, &values[2]);
        set(&mut o.residual_enthalpy_difference, &values[3]);
        set(&mut o.relative_enthalpy, &values[4]);
        for i in 0..n {
            set(&mut o.ln_gamma[i], &e.ln_gamma[i]);
            set(&mut o.moles[i], &e.moles[i]);
        }
        offset += chunk.len();
    }
    Ok(out.unwrap())
}

#[cfg(test)]
mod tests {
    use super::ElectrolytePcpSaftParameter::*;
    use super::*;
    use crate::epcpsaft::parameters::utils::{water_nacl_records, water_sulfuric_acid_records};
    use crate::epcpsaft::{
        ElectrolytePcpSaftAssociationRecord, ElectrolytePcpSaftBinaryRecord,
        ElectrolytePcpSaftParameters,
    };
    use approx::assert_relative_eq;
    use feos_core::parameter::{
        AssociationRecord, BinaryAssociationRecord, BinaryRecord, IdentifierOption,
    };
    use feos_core::{DensityInitialization, ReferenceSystem, ResidualDyn, State};
    use nalgebra::dvector;
    use num_dual::DualStruct;
    use quantity::{BAR, JOULE, KELVIN, METER, MOL, PASCAL, Pressure, Temperature};

    /// water, Na+, Cl- with k_ij(water, Na+) = 0.01, k_ij(Na+, Cl-) = 0.02
    fn water_nacl() -> FeosResult<ElectrolytePcpSaft> {
        let binary = vec![
            BinaryRecord::new(0, 1, Some(ElectrolytePcpSaftBinaryRecord::new(0.01))),
            BinaryRecord::new(1, 2, Some(ElectrolytePcpSaftBinaryRecord::new(0.02))),
        ];
        ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::new(
            water_nacl_records(),
            binary,
        )?)
    }

    /// water, Na+, Cl- with ion-water association: sites of the ions without own parameters
    /// (4 sites of type A on Na+, 4 of type B on Cl-, no cation-anion association), association
    /// with water from binary records
    fn water_nacl_hydration() -> FeosResult<ElectrolytePcpSaft> {
        let mut records = water_nacl_records();
        records[1].association_sites = vec![AssociationRecord::new(None, 4.0, 0.0, 0.0)];
        records[2].association_sites = vec![AssociationRecord::new(None, 0.0, 4.0, 0.0)];
        let association = |kappa_ab, epsilon_k_ab| {
            vec![BinaryAssociationRecord::new(
                ElectrolytePcpSaftAssociationRecord::new(kappa_ab, epsilon_k_ab),
            )]
        };
        let binary = vec![
            BinaryRecord::with_association(
                0,
                1,
                Some(ElectrolytePcpSaftBinaryRecord::new(0.01)),
                association(0.05, 1500.0),
            ),
            BinaryRecord::with_association(0, 2, None, association(0.03, 1200.0)),
        ];
        ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::new(records, binary)?)
    }

    /// indices of the A-B and C-C site pairs of components i and j
    fn association_pairs(eos: &ElectrolytePcpSaft, i: usize, j: usize) -> [Vec<usize>; 2] {
        let a = &eos.parameters.association;
        let pair = |k: usize, l: usize| (k, l) == (i, j) || (k, l) == (j, i);
        [
            (0..a.binary_ab.len())
                .filter(|&k| {
                    let b = &a.binary_ab[k];
                    pair(a.sites_a[b.id1].assoc_comp, a.sites_b[b.id2].assoc_comp)
                })
                .collect(),
            (0..a.binary_cc.len())
                .filter(|&k| {
                    let b = &a.binary_cc[k];
                    pair(a.sites_c[b.id1].assoc_comp, a.sites_c[b.id2].assoc_comp)
                })
                .collect(),
        ]
    }

    /// adds `h` to the association energy or volume of all site pairs of components i and j
    fn perturb_association(
        eos: &ElectrolytePcpSaft,
        p: &mut ElectrolytePcpSaftPars<f64>,
        parameter: ElectrolytePcpSaftParameter,
        h: f64,
    ) {
        let (AssociationEnergy(i, j) | AssociationVolume(i, j)) = parameter else {
            return;
        };
        let index = usize::from(matches!(parameter, AssociationVolume(..)));
        let [ab, cc] = association_pairs(eos, i, j);
        ab.into_iter().for_each(|k| p.association_ab[index][k] += h);
        cc.into_iter().for_each(|k| p.association_cc[index][k] += h);
    }

    fn mixture() -> FeosResult<ElectrolytePcpSaft> {
        ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::from_json(
            vec!["water", "acetone", "methanol"],
            "../../parameters/epcpsaft/esper2023_w_permittivity_added.json",
            Some("../../parameters/pcsaft/rehner2023_binary.json"),
            IdentifierOption::Name,
        )?)
    }

    /// model with one adjustable parameter changed by `h`
    fn perturbed(
        eos: &Arc<ElectrolytePcpSaft>,
        parameter: ElectrolytePcpSaftParameter,
        h: f64,
    ) -> ElectrolytePcpSaftAD<f64> {
        let mut ad = ElectrolytePcpSaftAD::new(eos.clone());
        let p = &mut ad.params;
        match parameter {
            M(i) => p.m[i] += h,
            Sigma(i) => p.sigma[i] += h,
            EpsilonK(i) => p.epsilon_k[i] += h,
            Mu(i) => p.mu[i] += h,
            Q(i) => p.q[i] += h,
            KIJ(i, j) => {
                p.k_ij[(i, j)] += h;
                p.k_ij[(j, i)] += h
            }
            DipoleScaling(i) => p.permittivity.as_mut().unwrap()[0][i] += h,
            PolarizabilityScaling(i) => p.permittivity.as_mut().unwrap()[1][i] += h,
            CorrelationIntegralParameter(i) => p.permittivity.as_mut().unwrap()[2][i] += h,
            BornDeltaCation => p.born_delta[0] += h,
            BornDeltaAnion => p.born_delta[1] += h,
            DhDeltaCation => p.dh_delta[0] += h,
            DhDeltaAnion => p.dh_delta[1] += h,
            IonPairingShell => p.shell_factor += h,
            IonPairing(i, j) => {
                p.ion_pairing[(i, j)] += h;
                p.ion_pairing[(j, i)] += h
            }
            AssociationEnergy(..) | AssociationVolume(..) => {
                perturb_association(eos, p, parameter, h)
            }
        }
        ad.params = ad.params.map(|x| x);
        ad
    }

    const M_WATER: f64 = 0.018015268;

    /// HSO4- = H+ + SO4 2- (Knopf et al. 2003, Table 2) for water, H+, SO4 2-, HSO4-
    fn bisulfate(ln_k0: f64) -> ReactionEquilibrium {
        ReactionEquilibrium::new(
            dvector![0.0, 1.0, 1.0, -1.0],
            ln_k0,
            298.15,
            -2231.620793,
            -24.7273,
            -0.11967,
        )
    }

    fn sulfuric_acid() -> FeosResult<Arc<ElectrolytePcpSaft>> {
        Ok(Arc::new(ElectrolytePcpSaft::new(
            ElectrolytePcpSaftParameters::new(water_sulfuric_acid_records(), vec![])?,
        )?))
    }

    /// ln K(T) of Knopf et al. (2003): numerical check of the paper (ln K(273 K) = -3.954) and
    /// van 't Hoff relation -d ln K / d(1/T) = Delta H / R.
    #[test]
    fn equilibrium_constant() {
        let r = bisulfate(1.0576e-2f64.ln());
        assert_relative_eq!(r.ln_k(273.0), -3.954, epsilon = 5e-4);
        assert_relative_eq!(r.ln_k(298.15), 1.0576e-2f64.ln(), max_relative = 1e-15);
        for t in [200.0, 298.15, 400.0] {
            let h = 1e-6;
            let dlnk = (r.ln_k(1.0 / (1.0 / t + h)) - r.ln_k(1.0 / (1.0 / t - h))) / (2.0 * h);
            assert_relative_eq!(-dlnk, r.reaction_enthalpy(t), max_relative = 1e-6);
        }
    }

    /// Chemical equilibrium of 1 mol/kg H2SO4: mass action law in the molality scale, charge
    /// balance, and nearly complete dissociation (ln K = 15) and association (ln K = -15).
    #[test]
    fn reaction_equilibrium() -> FeosResult<()> {
        let eos = sulfuric_acid()?;
        let ad = ElectrolytePcpSaftAD::new(eos.clone());
        let (t, p) = (298.15 * KELVIN, 1e5 * PASCAL);
        let m = 1.0;
        let moles = dvector![1.0 / M_WATER, 2.0 * m, m, 0.0] * MOL;
        let z = [0.0, 1.0, -2.0, -1.0];
        for (ln_k0, check) in [(1.0576e-2f64.ln(), 0), (15.0, 1), (-15.0, 2)] {
            let r = bisulfate(ln_k0);
            let e = ElectrolyteProperties::<f64>::with_reactions(
                &ad,
                t,
                p,
                &moles,
                0,
                M_WATER,
                std::slice::from_ref(&r),
            )?;
            let n = &e.moles;
            let ln_a =
                |i: usize| (n[i] / (n[0] * M_WATER)).ln() + e.ln_gamma[i] + e.solvent_molefrac.ln();
            assert_relative_eq!(ln_a(1) + ln_a(2) - ln_a(3), r.ln_k(298.15), epsilon = 1e-9);
            let charge: f64 = n.iter().zip(z).map(|(n, z)| n * z).sum();
            assert!(charge.abs() < 1e-12);
            assert_relative_eq!(n[2] + n[3], m, max_relative = 1e-12);
            match check {
                1 => assert!(n[3] < 1e-5),
                2 => assert!(n[2] < 1e-5 && (n[1] - m).abs() < 1e-5),
                _ => assert!(n[3] > 0.0 && n[3] < m, "{n}"),
            }
        }
        Ok(())
    }

    /// Electrolyte properties of 1 mol/kg H2SO4 in chemical equilibrium and their derivatives
    /// with respect to parameters of HSO4- and SO4 2- agree with central differences.
    #[test]
    fn reaction_equilibrium_gradient() -> FeosResult<()> {
        let eos = sulfuric_acid()?;
        let (t, p) = (310.0 * KELVIN, 1e5 * PASCAL);
        let moles = dvector![1.0 / M_WATER, 2.0, 1.0, 0.0] * MOL;
        let reactions = [bisulfate(1.0576e-2f64.ln())];
        let parameters = [Sigma(3), EpsilonK(3), KIJ(0, 3), DipoleScaling(3), Sigma(2)];
        let flatten = |e: &ElectrolyteDerivatives| {
            let mut v = vec![
                e.ln_solvent_activity.clone(),
                e.volume_difference.clone(),
                e.relative_enthalpy.clone(),
                e.residual_heat_capacity_difference.clone(),
            ];
            v.extend(e.ln_gamma.iter().cloned());
            v.extend(e.moles.iter().cloned());
            v
        };
        let d = flatten(&electrolyte_properties_derivatives(
            &eos,
            &parameters,
            t,
            p,
            &moles,
            0,
            M_WATER,
            &reactions,
        )?);
        let f64_values = |ad: &ElectrolytePcpSaftAD<f64>| -> FeosResult<Vec<f64>> {
            let e = ElectrolyteProperties::<f64>::with_reactions(
                ad, t, p, &moles, 0, M_WATER, &reactions,
            )?;
            let mut v = vec![
                e.ln_solvent_activity,
                e.volume_difference.convert_into(METER * METER * METER),
                e.relative_enthalpy.convert_into(JOULE),
                e.residual_heat_capacity_difference
                    .convert_into(JOULE / KELVIN),
            ];
            v.extend(e.ln_gamma.iter());
            v.extend(e.moles.iter());
            Ok(v)
        };
        let v0 = f64_values(&ElectrolytePcpSaftAD::new(eos.clone()))?;
        for (a, b) in d.iter().zip(&v0) {
            assert_relative_eq!(a.value, b, max_relative = 1e-6, epsilon = 1e-9);
        }
        let scale = |parameter| match parameter {
            Sigma(_) => 3.0,
            EpsilonK(_) => 200.0,
            DipoleScaling(_) => 5.0,
            _ => 1.0,
        };
        // 4th-order central differences; the equilibrium is converged to about 1e-10, which limits
        // their accuracy to about 1e-4 relative; the heat capacity is a central difference in T
        // of the equilibrium (step 0.05 K)
        for (k, &parameter) in parameters.iter().enumerate() {
            let h = 1e-2 * scale(parameter);
            let v = |h| f64_values(&perturbed(&eos, parameter, h));
            let (v1, v2, v3, v4) = (v(h)?, v(-h)?, v(2.0 * h)?, v(-2.0 * h)?);
            for i in 0..d.len() {
                let fd = (8.0 * (v1[i] - v2[i]) - (v3[i] - v4[i])) / (12.0 * h);
                let tol = if i == 3 { 1e-3 } else { 2e-4 };
                assert_relative_eq!(
                    d[i].gradient[k],
                    fd,
                    max_relative = tol,
                    epsilon = 1e-8 * (1.0 + v0[i].abs())
                );
            }
        }
        Ok(())
    }

    /// Electrolyte properties (water + NaCl, 1.5 mol/kg) and their derivatives with respect to
    /// 10 parameters (two chunks) agree with central differences (Debye-Hückel and MSA).
    #[test]
    fn electrolyte_properties_gradient() -> FeosResult<()> {
        use super::super::ElectrolytePcpSaftVariants::*;
        use super::super::MsaPacking::*;
        for (epcpsaft_variant, msa_packing) in [
            (DebyeHueckel, Ions),
            (MeanSphericalApproximation, Ions),
            (MeanSphericalApproximation, Total),
        ] {
            electrolyte_properties_gradient_variant(epcpsaft_variant, msa_packing)?;
        }
        Ok(())
    }

    fn electrolyte_properties_gradient_variant(
        epcpsaft_variant: super::super::ElectrolytePcpSaftVariants,
        msa_packing: super::super::MsaPacking,
    ) -> FeosResult<()> {
        let options = super::super::ElectrolytePcpSaftOptions {
            born_delta_cation: 0.1,
            born_delta_anion: -0.05,
            dh_delta_cation: 0.2,
            dh_delta_anion: 0.35,
            epcpsaft_variant,
            msa_packing,
            ..Default::default()
        };
        let binary = vec![
            BinaryRecord::new(0, 1, Some(ElectrolytePcpSaftBinaryRecord::new(0.01))),
            BinaryRecord::new(0, 2, Some(ElectrolytePcpSaftBinaryRecord::new(-0.02))),
        ];
        let eos = Arc::new(ElectrolytePcpSaft::with_options(
            ElectrolytePcpSaftParameters::new(water_nacl_records(), binary)?,
            options,
        )?);
        let moles = dvector![1.0 / 0.018015268, 1.5, 1.5] * MOL;
        let (t, p) = (320.0 * KELVIN, 2e5 * PASCAL);
        let mut parameters = vec![
            Sigma(1),
            EpsilonK(2),
            KIJ(0, 1),
            KIJ(0, 2),
            DipoleScaling(1),
            CorrelationIntegralParameter(2),
            BornDeltaCation,
            BornDeltaAnion,
            Sigma(2),
            EpsilonK(1),
        ];
        // parameters that do not enter the variant are rejected
        let ad = ElectrolytePcpSaftAD::new(eos.clone());
        if epcpsaft_variant == super::super::ElectrolytePcpSaftVariants::DebyeHueckel {
            parameters.extend([DhDeltaCation, DhDeltaAnion]);
        } else {
            assert!(ad.derivatives([DhDeltaCation]).is_err());
            assert!(ad.derivatives([DhDeltaAnion]).is_err());
        }
        assert!(ad.derivatives([IonPairing(1, 2)]).is_err());
        assert!(ad.derivatives([IonPairingShell]).is_err());
        let flatten = |e: &ElectrolyteDerivatives| {
            let mut v = vec![
                e.ln_solvent_activity.clone(),
                e.volume_difference.clone(),
                e.residual_heat_capacity_difference.clone(),
                e.residual_enthalpy_difference.clone(),
            ];
            v.extend(e.ln_gamma.iter().cloned());
            v
        };
        let d = flatten(&electrolyte_properties_derivatives(
            &eos,
            &parameters,
            t,
            p,
            &moles,
            0,
            0.018015268,
            &[],
        )?);
        let values: Vec<f64> = d.iter().map(|x| x.value).collect();
        let f64_values = |ad: &ElectrolytePcpSaftAD<f64>| -> FeosResult<Vec<f64>> {
            let e = ElectrolyteProperties::<f64>::new(ad, t, p, &moles, 0)?;
            let mut v = vec![
                e.ln_solvent_activity,
                e.volume_difference.convert_into(METER * METER * METER),
                e.residual_heat_capacity_difference
                    .convert_into(JOULE / KELVIN),
                e.residual_enthalpy_difference.convert_into(JOULE),
            ];
            v.extend(e.ln_gamma.iter());
            Ok(v)
        };
        let v0 = f64_values(&ElectrolytePcpSaftAD::new(eos.clone()))?;
        // the density iteration converges to its tolerance with dual and real numbers alike
        for (a, b) in values.iter().zip(&v0) {
            assert_relative_eq!(a, b, max_relative = 1e-8);
        }
        // 4th-order central differences with a step large compared to the convergence
        // tolerance of the density iteration
        let scale = |parameter| match parameter {
            Sigma(_) => 3.0,
            EpsilonK(_) => 200.0,
            DipoleScaling(_) => 5.0,
            BornDeltaCation | BornDeltaAnion | DhDeltaCation | DhDeltaAnion => 10.0,
            _ => 1.0,
        };
        for (k, &parameter) in parameters.iter().enumerate() {
            let h = 1e-3 * scale(parameter);
            let v = |h| f64_values(&perturbed(&eos, parameter, h));
            let (v1, v2, v3, v4) = (v(h)?, v(-h)?, v(2.0 * h)?, v(-2.0 * h)?);
            for i in 0..values.len() {
                let fd = (8.0 * (v1[i] - v2[i]) - (v3[i] - v4[i])) / (12.0 * h);
                println!("{parameter:?} {i}: {} {fd}", d[i].gradient[k]);
                assert_relative_eq!(
                    d[i].gradient[k],
                    fd,
                    max_relative = 1e-5,
                    epsilon = 1e-9 * (1.0 + values[i].abs())
                );
            }
        }
        // osmotic coefficient of the solution: physical range
        let phi = -values[0] / (0.018015268 * 3.0);
        assert!(phi > 0.3 && phi < 2.0, "phi = {phi}");
        Ok(())
    }

    /// the whole parameter list is checked (duplicates in different chunks, fixed parameters)
    #[test]
    fn check_derivatives() -> FeosResult<()> {
        let ad = ElectrolytePcpSaftAD::new(Arc::new(water_nacl()?));
        let mut long = vec![Sigma(1); 1];
        long.extend([
            Sigma(2),
            EpsilonK(1),
            EpsilonK(2),
            KIJ(0, 1),
            KIJ(0, 2),
            M(0),
            Sigma(0),
        ]);
        assert!(ad.check_derivatives(&long).is_ok());
        long.push(Sigma(1)); // duplicate in the second chunk
        assert!(ad.check_derivatives(&long).is_err());
        assert!(ad.check_derivatives(&[KIJ(1, 1)]).is_err());
        assert!(ad.check_derivatives(&[Mu(1)]).is_err());
        Ok(())
    }

    /// central difference of a / (kT) with respect to one adjustable parameter
    fn finite_difference(
        eos: &ElectrolytePcpSaft,
        state: &StateHD<f64>,
        parameter: ElectrolytePcpSaftParameter,
        h: f64,
    ) -> f64 {
        let a = |h: f64| {
            let mut p = eos.params.clone();
            match parameter {
                M(i) => p.m[i] += h,
                Sigma(i) => p.sigma[i] += h,
                EpsilonK(i) => p.epsilon_k[i] += h,
                Mu(i) => p.mu[i] += h,
                Q(i) => p.q[i] += h,
                KIJ(i, j) => {
                    p.k_ij[(i, j)] += h;
                    p.k_ij[(j, i)] += h
                }
                DipoleScaling(i) => p.permittivity.as_mut().unwrap()[0][i] += h,
                PolarizabilityScaling(i) => p.permittivity.as_mut().unwrap()[1][i] += h,
                CorrelationIntegralParameter(i) => p.permittivity.as_mut().unwrap()[2][i] += h,
                BornDeltaCation => p.born_delta[0] += h,
                BornDeltaAnion => p.born_delta[1] += h,
                DhDeltaCation => p.dh_delta[0] += h,
                DhDeltaAnion => p.dh_delta[1] += h,
                IonPairingShell => p.shell_factor += h,
                IonPairing(i, j) => {
                    p.ion_pairing[(i, j)] += h;
                    p.ion_pairing[(j, i)] += h
                }
                AssociationEnergy(..) | AssociationVolume(..) => {
                    perturb_association(eos, &mut p, parameter, h)
                }
            }
            let p = p.map(|x| x);
            let mut sum = 0.0;
            eos.for_each_contribution_with(&p, state, true, |_, a| sum += a);
            sum
        };
        (a(h) - a(-h)) / (2.0 * h)
    }

    fn check_gradient<const P: usize>(
        eos: ElectrolytePcpSaft,
        state: StateHD<f64>,
        parameters: [ElectrolytePcpSaftParameter; P],
    ) -> FeosResult<()> {
        let eos = Arc::new(eos);
        let ad = ElectrolytePcpSaftAD::new(eos.clone()).derivatives(parameters)?;
        let s = StateHD::new_density(
            DualSVec::from(state.temperature),
            state.partial_density.map(DualSVec::from),
        );
        let a = ad.reduced_residual_helmholtz_energy_density(&s);
        let a_f64 = (&*eos)
            .reduced_helmholtz_energy_density_contributions(&state)
            .iter()
            .map(|(_, a)| a)
            .sum::<f64>();
        assert_relative_eq!(a.re, a_f64, max_relative = 1e-14);
        let grad = a.eps.unwrap_generic(Const::<P>, U1);
        for (k, &parameter) in parameters.iter().enumerate() {
            let fd = finite_difference(&eos, &state, parameter, 1e-5);
            println!("{parameter:?}: {} {fd}", grad[k]);
            assert_relative_eq!(grad[k], fd, max_relative = 1e-6, epsilon = 1e-9);
        }
        Ok(())
    }

    #[test]
    fn same_as_model() -> FeosResult<()> {
        for eos in [water_nacl()?, mixture()?] {
            let n = eos.components();
            let state = StateHD::new(305.0, 30.0, &DVector::from_fn(n, |i, _| [0.8, 0.1, 0.1][i]));
            let eos = Arc::new(eos);
            let ad = ElectrolytePcpSaftAD::new(eos.clone());
            assert_eq!(
                ad.reduced_helmholtz_energy_density_contributions(&state),
                (&*eos).reduced_helmholtz_energy_density_contributions(&state)
            );
        }
        Ok(())
    }

    #[test]
    fn gradient_electrolyte() -> FeosResult<()> {
        for born_diameter in [
            super::super::BornDiameter::HardSphere,
            super::super::BornDiameter::Sigma,
        ] {
            let state = StateHD::new(310.0, 25.0, &dvector![0.9, 0.05, 0.05]);
            let options = super::super::ElectrolytePcpSaftOptions {
                born_delta_cation: 0.1,
                born_delta_anion: 0.05,
                born_diameter,
                ..Default::default()
            };
            let binary = vec![
                BinaryRecord::new(0, 1, Some(ElectrolytePcpSaftBinaryRecord::new(0.01))),
                BinaryRecord::new(1, 2, Some(ElectrolytePcpSaftBinaryRecord::new(0.02))),
            ];
            let eos = ElectrolytePcpSaft::with_options(
                ElectrolytePcpSaftParameters::new(water_nacl_records(), binary)?,
                options,
            )?;
            check_gradient(
                eos,
                state,
                [
                    Sigma(1),
                    Sigma(2),
                    EpsilonK(1),
                    M(0),
                    Sigma(0),
                    EpsilonK(0),
                    KIJ(0, 1),
                    KIJ(1, 2),
                    DipoleScaling(1),
                    PolarizabilityScaling(2),
                    CorrelationIntegralParameter(1),
                    DipoleScaling(0),
                    BornDeltaCation,
                    BornDeltaAnion,
                ],
            )?;
        }
        Ok(())
    }

    /// Derivatives of the ion-pairing variants (BiDH, BiMSA) with respect to the pairing parameter and the ion
    /// parameters (screening parameter and fractions of non-paired ions solved inside); BiDH also with respect to
    /// the shift of the Debye-Hückel diameters.
    #[test]
    fn gradient_ion_pairing() -> FeosResult<()> {
        use super::super::{ElectrolytePcpSaftVariants::*, PairingConstant::*};
        for (variant, constant, dipole) in [
            (BiDH, Bjerrum, 0.0),
            (BiMSA, Bjerrum, 0.0),
            (BiDH, Ebeling, 0.0),
            (BiMSA, Ebeling, 0.0),
            (BiDH, Shell(1.034), 0.0),
            (BiDH, Shell(1.034), 0.25),
            (BiDH, Bjerrum, 0.25),
            (BiMSA, Shell(1.034), 0.0),
        ] {
            let state = StateHD::new(310.0, 25.0, &dvector![0.9, 0.05, 0.05]);
            let options = super::super::ElectrolytePcpSaftOptions {
                epcpsaft_variant: variant,
                ion_pairing_constant: constant,
                bidh_dipole_factor: dipole,
                born_delta_cation: 0.1,
                ..Default::default()
            };
            let binary = vec![
                BinaryRecord::new(0, 1, Some(ElectrolytePcpSaftBinaryRecord::new(0.01))),
                BinaryRecord::new(
                    1,
                    2,
                    Some(ElectrolytePcpSaftBinaryRecord {
                        k_ij: 0.02,
                        ion_pairing: 1.5,
                    }),
                ),
            ];
            // shift of the Debye-Hückel diameters: BiDH only (not the contact distance of the pairs)
            if variant == BiDH {
                let shifted = ElectrolytePcpSaft::with_options(
                    ElectrolytePcpSaftParameters::new(water_nacl_records(), binary.clone())?,
                    super::super::ElectrolytePcpSaftOptions {
                        dh_delta_cation: 0.3,
                        dh_delta_anion: 0.5,
                        ..options
                    },
                )?;
                check_gradient(
                    shifted,
                    state.clone(),
                    [DhDeltaCation, DhDeltaAnion, Sigma(1), IonPairing(1, 2)],
                )?;
            } else {
                let ad = ElectrolytePcpSaftAD::new(Arc::new(ElectrolytePcpSaft::with_options(
                    ElectrolytePcpSaftParameters::new(water_nacl_records(), binary.clone())?,
                    options,
                )?));
                assert!(ad.derivatives([DhDeltaCation]).is_err());
            }
            let eos = ElectrolytePcpSaft::with_options(
                ElectrolytePcpSaftParameters::new(water_nacl_records(), binary)?,
                options,
            )?;
            if matches!(constant, Shell(_)) {
                check_gradient(
                    eos,
                    state,
                    [
                        IonPairing(1, 2),
                        IonPairingShell,
                        Sigma(1),
                        Sigma(2),
                        EpsilonK(1),
                        DipoleScaling(1),
                        CorrelationIntegralParameter(2),
                        BornDeltaCation,
                    ],
                )?;
            } else {
                check_gradient(
                    eos,
                    state,
                    [
                        IonPairing(1, 2),
                        Sigma(1),
                        Sigma(2),
                        EpsilonK(1),
                        DipoleScaling(1),
                        CorrelationIntegralParameter(2),
                        BornDeltaCation,
                    ],
                )?;
                // the shell factor is only an adjustable parameter of the contact-shell constant
                let ad = ElectrolytePcpSaftAD::new(Arc::new(ElectrolytePcpSaft::with_options(
                    ElectrolytePcpSaftParameters::new(water_nacl_records(), vec![])?,
                    options,
                )?));
                assert!(ad.derivatives([IonPairingShell]).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn gradient_neutral_polar_cross_association() -> FeosResult<()> {
        let state = StateHD::new(320.0, 60.0, &dvector![0.5, 0.3, 0.2]);
        check_gradient(
            mixture()?,
            state,
            [
                M(0),
                Sigma(0),
                EpsilonK(0),
                Mu(1),
                Sigma(1),
                M(1),
                KIJ(0, 1),
                KIJ(1, 2),
                Sigma(2),
            ],
        )
    }

    /// ion-water association from binary records: derivatives with respect to the association
    /// energies and volumes of the ion-water pairs and of water
    #[test]
    fn gradient_ion_water_association() -> FeosResult<()> {
        let eos = water_nacl_hydration()?;
        assert!(association_pairs(&eos, 1, 2).iter().all(Vec::is_empty));
        assert!(
            ElectrolytePcpSaftAD::new(Arc::new(water_nacl_hydration()?))
                .derivatives([AssociationEnergy(1, 2)])
                .is_err()
        );
        let state = StateHD::new(310.0, 25.0, &dvector![0.9, 0.05, 0.05]);
        check_gradient(
            eos,
            state,
            [
                AssociationEnergy(0, 1),
                AssociationVolume(1, 0),
                AssociationEnergy(0, 2),
                AssociationVolume(0, 2),
                AssociationEnergy(0, 0),
                AssociationVolume(0, 0),
                Sigma(1),
                KIJ(0, 1),
            ],
        )
    }

    #[test]
    fn fixed_parameters() -> FeosResult<()> {
        let ad = ElectrolytePcpSaftAD::new(Arc::new(water_nacl()?));
        assert!(ad.derivatives([KIJ(1, 1)]).is_err());
        assert!(ad.derivatives([Mu(0)]).is_err());
        assert!(ad.derivatives([Sigma(3)]).is_err());
        assert!(ad.derivatives([Sigma(1), Sigma(1)]).is_err());
        assert!(ad.derivatives([KIJ(0, 1), KIJ(1, 0)]).is_err());
        Ok(())
    }

    /// Ions without dispersion (epsilon_k = 0): finite derivatives with respect to all other
    /// parameters; epsilon_k of these ions cannot be differentiated.
    #[test]
    fn gradient_zero_epsilon_k() -> FeosResult<()> {
        let mut records = water_nacl_records();
        records[1].model_record.epsilon_k = 0.0;
        records[2].model_record.epsilon_k = 0.0;
        let binary = vec![BinaryRecord::new(
            0,
            1,
            Some(ElectrolytePcpSaftBinaryRecord::new(0.01)),
        )];
        let eos = ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::new(
            records.clone(),
            binary.clone(),
        )?)?;
        assert!(
            ElectrolytePcpSaftAD::new(Arc::new(eos))
                .derivatives([EpsilonK(1)])
                .is_err()
        );
        let eos = ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::new(records, binary)?)?;
        let state = StateHD::new(310.0, 25.0, &dvector![0.9, 0.05, 0.05]);
        check_gradient(
            eos,
            state,
            [
                Sigma(1),
                Sigma(2),
                EpsilonK(0),
                KIJ(0, 1),
                M(0),
                DipoleScaling(1),
            ],
        )
    }

    /// All m = 1: the hard-chain term vanishes, its derivative with respect to m does not.
    #[test]
    fn gradient_hard_chain_spheres() -> FeosResult<()> {
        let records = serde_json::from_str(
            r#"[
                {"identifier": {"name": "a"}, "molarweight": 16.0, "m": 1.0, "sigma": 3.7, "epsilon_k": 150.0},
                {"identifier": {"name": "b"}, "molarweight": 40.0, "m": 1.0, "sigma": 3.4, "epsilon_k": 120.0}
            ]"#,
        )
        .expect("Unable to parse json.");
        let eos = ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::new(records, vec![])?)?;
        assert!(!eos.hard_chain);
        let state = StateHD::new(200.0, 100.0, &dvector![0.6, 0.4]);
        check_gradient(eos, state, [M(0), M(1), Sigma(0)])
    }

    /// Derivative of the liquid density at given (T, p) (implicit differentiation in feos-core)
    #[test]
    fn density_derivative() -> FeosResult<()> {
        let (t, p, x) = (298.15 * KELVIN, BAR, dvector![0.9, 0.05, 0.05]);
        let rho = |dsigma: f64| -> FeosResult<f64> {
            let mut records = water_nacl_records();
            records[1].model_record.sigma += dsigma;
            let eos = ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::new(records, vec![])?)?;
            let s = State::new_npt(&&eos, t, p, &x, Some(DensityInitialization::Liquid))?;
            Ok(s.density.into_reduced())
        };
        let model = ElectrolytePcpSaft::new(ElectrolytePcpSaftParameters::new(
            water_nacl_records(),
            vec![],
        )?)?;
        let ad = ElectrolytePcpSaftAD::new(Arc::new(model)).derivatives([Sigma(1)])?;
        let s = State::new_npt(
            &ad,
            Temperature::from_inner(&t),
            Pressure::from_inner(&p),
            x.map(DualSVec::from),
            Some(DensityInitialization::Liquid),
        )?;
        let h = 1e-6;
        let fd = (rho(h)? - rho(-h)?) / (2.0 * h);
        let d = s.density.into_reduced();
        assert_relative_eq!(d.re, rho(0.0)?, max_relative = 1e-12);
        assert_relative_eq!(
            d.eps.unwrap_generic(Const::<1>, U1)[0],
            fd,
            max_relative = 1e-5
        );
        Ok(())
    }
}
