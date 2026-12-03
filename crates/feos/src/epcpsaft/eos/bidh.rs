//! Debye-Hückel term with ion pairing (BiDH; Naseri Boroujeni et al., J. Chem. Phys. 159, 154503, 2023).
//!
//! a / (kT V) = a_DH(ρ, d^DH, λ_B) + Σ_i ρ_i (ln X_i - X_i / 2 + 1/2),
//!
//! with the Debye-Hückel term of all ions (paired or not; [debye_hueckel]) with the Debye-Hückel diameters d^DH_i
//! (the hard-sphere diameters d_i plus the shift `dh_delta_cation` or `dh_delta_anion` of the model options) and the pairing of one site per ion
//! ([non_paired_fractions]) with the association strength of a cation i and an anion j (evaluated as ln Δ_ij)
//!
//! Δ_ij = exp(f_ij) K_ij g_ij y_ij,
//!
//! - K_ij: Bjerrum, Ebeling or contact-shell association constant ([PairingConstant]) with l = |z_i z_j| λ_B and the distance of closest
//!   approach d_ij = (d_i + d_j) / 2;
//! - f_ij: logarithm of an adjustable factor (`ion_pairing` of the binary parameters; 0: the constant K_ij itself);
//! - g_ij: contact value of the hard-sphere mixture of all species (segments) at d_ij, the same expression as in
//!   the association term;
//! - y_ij = exp(β μ_i + β μ_j - β μ_ij - β μ_DI,ij): electrostatic part of the cavity function of the reference
//!   without pairs, with the Debye-Hückel chemical potentials ([debye_hueckel_chemical_potential]) of the ions i and j
//!   and of a test particle of charge z_i + z_j and diameter d^DH_ij = (d^DH_i + d^DH_j) / 2 at zero density, and the
//!   interaction of the dipole of the pair (length d_ij) with the ionic atmosphere outside the radius d^DH_ij
//!   ([dipole_chemical_potential], eq. 29 of the publication; included if the factor β_mn of eq. 25 is not zero,
//!   β_mn = 1/4 for an inner permittivity of 0). The Debye-Hückel chemical potentials use the diameters d^DH; the
//!   association constant, the contact value and the dipole length use the contact distance d_ij. The Bjerrum length is that of
//!   the solution; a pair has the permittivity contribution of its two ions, so that the composition dependence of
//!   the permittivity does not enter y_ij.
//!
//! Differences from the printed equations of the publication: the association term has the sign of Wertheim's theory,
//! and the Debye-Hückel chemical potential is derived from a_DH.
use super::ion_pairing::{
    PairingConstant, PairingStrengths, non_paired_fractions, pairing_helmholtz_energy_density,
};
use super::ionic::{debye_hueckel, debye_hueckel_chemical_potential};
use nalgebra::{DMatrix, DVector};
use num_dual::DualNum;
use std::f64::consts::PI;

/// Reduced Helmholtz energy density of the BiDH term for the ions with densities `rho` (Å⁻³), charges `z`,
/// diameters `d` (Å; contact distances of the pairs), Debye-Hückel diameters `d_dh` (Å), contact values `g` of the
/// hard-sphere mixture at (d_i + d_j)/2, logarithms of the pairing
/// factors `f`, Bjerrum length `lb` (Å), association constant `constant` with the binding distance factor
/// `shell_factor` ([PairingConstant::Shell]) and factor β_mn of the dipole term `dipole_factor` (0: without).
/// Returns (a / (kT V), fractions of non-paired ions X).
#[expect(clippy::too_many_arguments)]
pub fn bidh<D: DualNum<Primitive = f64> + Copy>(
    rho: &[D],
    z: &[f64],
    d: &[D],
    d_dh: &[D],
    g: &DMatrix<D>,
    f: &DMatrix<D>,
    lb: D,
    constant: PairingConstant,
    shell_factor: D,
    dipole_factor: f64,
) -> (D, DVector<D>) {
    let n = rho.len();
    let a_dh = debye_hueckel(rho, z, d_dh, lb);
    let strengths = pairing_strengths(
        rho,
        z,
        d,
        d_dh,
        g,
        f,
        lb,
        constant,
        shell_factor,
        dipole_factor,
    );
    if strengths.pairs.is_empty() {
        return (a_dh, DVector::from_element(n, D::one()));
    }
    let rho_v = DVector::from_column_slice(rho);
    let (x, ln_x) = non_paired_fractions(&rho_v, &strengths);
    (
        a_dh + pairing_helmholtz_energy_density(&rho_v, &x, &ln_x),
        x,
    )
}

/// Association strengths of the BiDH term as ln Δ_ij = f_ij + ln K_ij + ln g_ij + ln y_ij for every cation-anion
/// pair with K_ij > 0 (Δ = 0 for ions of the same charge sign); contact distances from `d`, Debye-Hückel chemical
/// potentials and the radius of the dipole term from `d_dh`.
#[expect(clippy::too_many_arguments)]
pub fn pairing_strengths<D: DualNum<Primitive = f64> + Copy>(
    rho: &[D],
    z: &[f64],
    d: &[D],
    d_dh: &[D],
    g: &DMatrix<D>,
    f: &DMatrix<D>,
    lb: D,
    constant: PairingConstant,
    shell_factor: D,
    dipole_factor: f64,
) -> PairingStrengths<D> {
    let n = rho.len();
    let mu: Vec<D> = (0..n)
        .map(|i| debye_hueckel_chemical_potential(z[i], d_dh[i], rho, z, d_dh, lb))
        .collect();
    let mut ln_delta = DMatrix::zeros(n, n);
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            if z[i] * z[j] >= 0.0 {
                continue;
            }
            let dij = (d[i] + d[j]) * 0.5;
            let Some(ln_k) = constant.ln_constant(lb * (z[i] * z[j]).abs(), dij, shell_factor)
            else {
                continue;
            };
            let dij_dh = (d_dh[i] + d_dh[j]) * 0.5;
            let mu_pair = debye_hueckel_chemical_potential(z[i] + z[j], dij_dh, rho, z, d_dh, lb);
            let mu_di = if dipole_factor == 0.0 {
                D::zero()
            } else {
                dipole_chemical_potential(z[i], z[j], dij, dij_dh, rho, z, lb, dipole_factor)
            };
            let v = f[(i, j)] + ln_k + g[(i, j)].ln() + mu[i] + mu[j] - mu_pair - mu_di;
            ln_delta[(i, j)] = v;
            ln_delta[(j, i)] = v;
            pairs.push((i, j));
        }
    }
    PairingStrengths { ln_delta, pairs }
}

/// Below this value of κσ, the integral of [dipole_chemical_potential] is evaluated from its series.
const DIPOLE_SERIES_LIMIT: f64 = 0.5;
/// Number of terms of the series (|a_n| <= 2^(-n/2), relative truncation error < 1e-17 for κσ < 0.5).
const DIPOLE_SERIES_TERMS: usize = 80;

/// I(k) = ∫_0^k t³ / (1 + t + t²/2) dt = k² - 4k + 2 ln(1 + k + k²/2) + 4 arctan(1 + k) - π.
///
/// The closed form is a difference of terms of order 1 that cancel to order k⁴; for k < 0.5 the series
/// Σ_n a_n k^(n+4) / (n+4) with 1 / (1 + t + t²/2) = Σ_n a_n t^n (a_0 = 1, a_1 = -1, a_n = -a_(n-1) - a_(n-2)/2)
/// is used instead.
fn dipole_integral<D: DualNum<Primitive = f64> + Copy>(k: D) -> D {
    if k.re() < DIPOLE_SERIES_LIMIT {
        let (mut a_prev, mut a) = (0.0, 1.0);
        let mut kn = k.powi(4);
        let mut sum = D::zero();
        for n in 0..DIPOLE_SERIES_TERMS {
            sum += kn * (a / (n as f64 + 4.0));
            let a_next = -a - a_prev * 0.5;
            a_prev = a;
            a = a_next;
            kn *= k;
        }
        sum
    } else {
        k * k - k * 4.0 + (k + k * k * 0.5 + 1.0).ln() * 2.0 + (k + 1.0).atan() * 4.0 - PI
    }
}

/// Reduced chemical potential of the dipole of a contact pair of the ions i, j (charges `zi`, `zj`, distance of
/// the charges `sigma`) in the ionic atmosphere of the ions `rho`, `z` outside the radius `radius` (Naseri Boroujeni
/// et al., J. Chem. Phys. 159 (2023) 154503, eq. 29, with radius = σ; Response, J. Chem. Phys. 161 (2024) 057103):
///
/// β μ_DI = -3 β_mn δ² θ / (4π Σ_k ρ_k z_k²),   θ = I(κa) / a⁵,
///
/// with the factor β_mn (`dipole_factor`, eq. 25), κ² = 4π λ_B Σ_k ρ_k z_k², the radius a and the dipole moment of
/// the pair δ = (|z_i| + |z_j|) σ / 2 (in e Å; the publication defines δ = e Z σ for symmetric valences; the mean
/// absolute charge Z = (|z_i| + |z_j|) / 2 is the dipole of the two charges at ±σ/2 from the centre of the pair).
#[expect(clippy::too_many_arguments)]
pub fn dipole_chemical_potential<D: DualNum<Primitive = f64> + Copy>(
    zi: f64,
    zj: f64,
    sigma: D,
    radius: D,
    rho: &[D],
    z: &[f64],
    lb: D,
    dipole_factor: f64,
) -> D {
    let sum_rho_z2 = rho
        .iter()
        .zip(z)
        .fold(D::zero(), |acc, (&r, &z)| acc + r * z * z);
    if sum_rho_z2.re() == 0.0 {
        return D::zero();
    }
    let kappa = (lb * sum_rho_z2 * 4.0 * PI).sqrt();
    let delta = sigma * ((zi.abs() + zj.abs()) * 0.5);
    let theta = dipole_integral(kappa * radius) / radius.powi(5);
    -delta * delta * theta * (3.0 * dipole_factor) / (sum_rho_z2 * 4.0 * PI)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epcpsaft::eos::ion_pairing::{bjerrum_constant, shell_constant};
    use approx::assert_relative_eq;
    use nalgebra::DMatrix;
    use num_dual::Dual64;

    type Setup = (Vec<f64>, Vec<f64>, Vec<f64>, DMatrix<f64>, DMatrix<f64>);

    fn setup(scale: f64) -> Setup {
        // MgSO4-like 2:2 salt with Na+ and Cl-
        let rho: Vec<f64> = [0.003, 0.003, 0.001, 0.001]
            .iter()
            .map(|r| r * scale)
            .collect();
        let z = vec![2.0, -2.0, 1.0, -1.0];
        let d = vec![2.8, 3.4, 2.6, 2.9];
        let g = DMatrix::from_element(4, 4, 1.2);
        let f = DMatrix::from_element(4, 4, 0.0);
        (rho, z, d, g, f)
    }

    /// Without pairing (Δ = 0 through a large negative factor) the term equals the Debye-Hückel term.
    #[test]
    fn no_pairing_is_debye_hueckel() {
        let (rho, z, d, g, _) = setup(1.0);
        let f = DMatrix::from_element(4, 4, -200.0);
        let (a, x) = bidh(
            &rho,
            &z,
            &d,
            &d,
            &g,
            &f,
            7.1,
            PairingConstant::Bjerrum,
            1.0,
            0.0,
        );
        assert_relative_eq!(a, debye_hueckel(&rho, &z, &d, 7.1), max_relative = 1e-12);
        assert!(x.iter().all(|&x| (x - 1.0).abs() < 1e-12));
    }

    /// At low concentration Δ_ij -> K_ij g y with ln y -> λ_B κ z_i z_j (limiting law for the ions and for the pair
    /// of charge z_i + z_j), i.e. Δ_ij -> K_ij for g = 1 at infinite dilution.
    #[test]
    fn mass_action_at_infinite_dilution() {
        let (rho, z, d, _, f) = setup(1e-12);
        let g = DMatrix::from_element(4, 4, 1.0);
        let lb = 7.1;
        let strengths = pairing_strengths(
            &rho,
            &z,
            &d,
            &d,
            &g,
            &f,
            lb,
            PairingConstant::Bjerrum,
            1.0,
            0.0,
        );
        let delta = strengths.ln_delta.map(f64::exp);
        let k = bjerrum_constant(lb * 4.0, (d[0] + d[1]) * 0.5);
        let kappa = (4.0
            * std::f64::consts::PI
            * lb
            * rho.iter().zip(&z).map(|(r, z)| r * z * z).sum::<f64>())
        .sqrt();
        assert_relative_eq!(
            (delta[(0, 1)] / k).ln(),
            lb * kappa * z[0] * z[1],
            max_relative = 1e-3
        );
        assert_relative_eq!(delta[(0, 1)], k, max_relative = 1e-4);
        // same-sign pairs do not associate
        assert!(!strengths.pairs.contains(&(0, 2)));
    }

    /// Screening reduces pairing: Δ decreases with the ionic strength.
    #[test]
    fn screening_reduces_pairing() {
        let (_, z, d, g, f) = setup(1.0);
        let lb = 7.1;
        let low = pairing_strengths(
            &setup(0.01).0,
            &z,
            &d,
            &d,
            &g,
            &f,
            lb,
            PairingConstant::Bjerrum,
            1.0,
            0.0,
        )
        .ln_delta[(0, 1)];
        let high = pairing_strengths(
            &setup(1.0).0,
            &z,
            &d,
            &d,
            &g,
            &f,
            lb,
            PairingConstant::Bjerrum,
            1.0,
            0.0,
        )
        .ln_delta[(0, 1)];
        assert!(high < low);
    }

    /// Exact derivatives: d(a)/dρ_k from dual numbers (the fractions X carry their implicit derivatives) equals
    /// central differences, without and with the dipole term and for the three association constants.
    #[test]
    fn derivative_density() {
        let (rho, z, d, g, f) = setup(1.0);
        let lb = 7.1;
        for constant in [
            PairingConstant::Bjerrum,
            PairingConstant::Ebeling,
            PairingConstant::Shell(1.034),
        ] {
            for dipole in [0.0, 0.25] {
                for k in 0..4 {
                    let rho_d: Vec<Dual64> = (0..4)
                        .map(|i| Dual64::new(rho[i], if i == k { 1.0 } else { 0.0 }))
                        .collect();
                    let d_d: Vec<Dual64> = d.iter().map(|&x| Dual64::from(x)).collect();
                    let (a, _) = bidh(
                        &rho_d,
                        &z,
                        &d_d,
                        &d_d,
                        &g.map(Dual64::from),
                        &f.map(Dual64::from),
                        Dual64::from(lb),
                        constant,
                        Dual64::from(1.034),
                        dipole,
                    );
                    let h = 1e-7 * rho[k];
                    let mut rp = rho.clone();
                    let mut rm = rho.clone();
                    rp[k] += h;
                    rm[k] -= h;
                    let fd = (bidh(&rp, &z, &d, &d, &g, &f, lb, constant, 1.034, dipole).0
                        - bidh(&rm, &z, &d, &d, &g, &f, lb, constant, 1.034, dipole).0)
                        / (2.0 * h);
                    assert_relative_eq!(a.eps, fd, max_relative = 1e-6);
                }
            }
        }
    }

    /// Debye-Hückel diameters d + δ: without pairing the term equals the Debye-Hückel term with d + δ.
    #[test]
    fn dh_shift_no_pairing() {
        let (rho, z, d, g, _) = setup(1.0);
        let f = DMatrix::from_element(4, 4, -200.0);
        let d_dh: Vec<f64> = d.iter().map(|x| x + 1.0).collect();
        let (a, _) = bidh(
            &rho,
            &z,
            &d,
            &d_dh,
            &g,
            &f,
            7.1,
            PairingConstant::Bjerrum,
            1.0,
            0.25,
        );
        assert_relative_eq!(a, debye_hueckel(&rho, &z, &d_dh, 7.1), max_relative = 1e-12);
    }

    /// The association constant uses the contact distance: at infinite dilution Δ_ij -> K_ij(d_ij) g for any shift
    /// of the Debye-Hückel diameters.
    #[test]
    fn dh_shift_infinite_dilution() {
        let (rho, z, d, g, f) = setup(1e-14);
        let lb = 7.1;
        let d_dh: Vec<f64> = d.iter().map(|x| x + 1.0).collect();
        let shifted = pairing_strengths(
            &rho,
            &z,
            &d,
            &d_dh,
            &g,
            &f,
            lb,
            PairingConstant::Shell(1.034),
            1.034,
            0.25,
        );
        let k = shell_constant(lb * 4.0, (d[0] + d[1]) * 0.5, 1.034);
        assert_relative_eq!(
            shifted.ln_delta[(0, 1)],
            (k * g[(0, 1)]).ln(),
            max_relative = 1e-5
        );
    }

    /// Exact derivatives with respect to a common shift δ of all Debye-Hückel diameters from
    /// dual numbers equal central differences, with the dipole term.
    #[test]
    fn derivative_dh_shift() {
        let (rho, z, d, g, f) = setup(1.0);
        let lb = 7.1;
        let delta = 0.8;
        let constant = PairingConstant::Shell(1.034);
        let rho_d: Vec<Dual64> = rho.iter().map(|&x| Dual64::from(x)).collect();
        let d_d: Vec<Dual64> = d.iter().map(|&x| Dual64::from(x)).collect();
        let d_dh_d: Vec<Dual64> = d.iter().map(|&x| Dual64::new(x + delta, 1.0)).collect();
        let (a, _) = bidh(
            &rho_d,
            &z,
            &d_d,
            &d_dh_d,
            &g.map(Dual64::from),
            &f.map(Dual64::from),
            Dual64::from(lb),
            constant,
            Dual64::from(1.034),
            0.25,
        );
        let h = 1e-6;
        let shifted = |s: f64| -> f64 {
            let d_dh: Vec<f64> = d.iter().map(|x| x + s).collect();
            bidh(&rho, &z, &d, &d_dh, &g, &f, lb, constant, 1.034, 0.25).0
        };
        let fd = (shifted(delta + h) - shifted(delta - h)) / (2.0 * h);
        assert_relative_eq!(a.eps, fd, max_relative = 1e-6);
    }

    /// Series and closed form of the integral of the dipole term agree near the switch; leading term k⁴/4.
    #[test]
    fn dipole_integral_series() {
        let closed = |k: f64| {
            k * k - 4.0 * k + 2.0 * (1.0 + k + 0.5 * k * k).ln() + 4.0 * (1.0 + k).atan() - PI
        };
        for k in [0.3, 0.45, 0.4999] {
            assert_relative_eq!(dipole_integral(k), closed(k), max_relative = 1e-11);
        }
        assert_relative_eq!(dipole_integral(1e-3), 0.25e-12, max_relative = 1e-3);
        let x = Dual64::new(0.3, 1.0);
        assert_relative_eq!(
            dipole_integral(x).eps,
            0.027 / (1.0 + 0.3 + 0.045),
            max_relative = 1e-12
        );
    }
}
