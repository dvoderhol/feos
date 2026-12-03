#![allow(clippy::excessive_precision)]
#![cfg(feature = "dft")]
use approx::assert_relative_eq;
use feos::association::AssociationVersion;
use feos::hard_sphere::FMTVersion;
use feos::ideal_gas::{Joback, JobackParameters};
use feos::pcsaft::{PcSaft, PcSaftFunctional, PcSaftOptions, PcSaftParameters};
use feos_core::parameter::IdentifierOption;
use feos_core::{
    Contributions, EquationOfState, FeosResult, PhaseEquilibrium, ReferenceSystem, State,
};
use feos_dft::adsorption::{ExternalPotential, Pore1D, PoreProfile, PoreSpecification};
use feos_dft::interface::Interface;
use feos_dft::{
    AssociationFunctional, DFTSolver, Geometry, HelmholtzEnergyFunctional, RegionMeanField,
};
use nalgebra::dvector;
use ndarray::{Array1, Axis, arr2};
use quantity::*;
use std::error::Error;

fn parameters(comp: &str) -> FeosResult<PcSaftParameters> {
    PcSaftParameters::from_json(
        vec![comp],
        "tests/pcsaft/test_parameters.json",
        None,
        IdentifierOption::Name,
    )
}

#[test]
#[allow(non_snake_case)]
fn test_bulk_implementations() -> Result<(), Box<dyn Error>> {
    // correct for different k_B in old code
    let KB_old = 1.38064852e-23 * JOULE / KELVIN;
    let NAV_old = 6.022140857e23 / MOL;

    let eos = PcSaft::new(parameters("water_np")?);
    let func_pure = PcSaftFunctional::new(parameters("water_np")?);
    let func_full = PcSaftFunctional::with_options(
        parameters("water_np")?,
        FMTVersion::KierlikRosinberg,
        AssociationVersion::ISaft,
        PcSaftOptions::default(),
    );
    let t = 300.0 * KELVIN;
    let v = 0.002 * METER.powi::<3>() * NAV / NAV_old;
    let n = dvector![1.5] * MOL;
    let state = State::new_nvt(&&eos, t, v, &n)?;
    let state_pure = State::new_nvt(&&func_pure, t, v, &n)?;
    let state_full = State::new_nvt(&&func_full, t, v, &n)?;
    let p = state.pressure_contributions();
    let p_pure = state_pure.pressure_contributions();
    let p_full = state_full.pressure_contributions();

    println!("{}: {}", p[0].0, p[0].1);
    println!("{}: {}", p_pure[0].0, p_pure[0].1);
    println!("{}: {}", p_full[0].0, p_full[0].1);
    println!();
    println!("{:20}: {}", p[1].0, p[1].1);
    println!("{:20}: {}", p_pure[1].0, p_pure[1].1);
    println!("{:20}: {}", p_full[1].0, p_full[1].1);
    println!();
    println!("{:21}: {}", p[2].0, p[2].1);
    println!("{:21}: {}", p_pure[2].0, p_pure[2].1);
    println!("{:21}: {}", p_full[2].0, p_full[2].1);
    println!();
    println!("{:21}: {}", p[3].0, p[3].1);
    println!("{:21}: {}", p_pure[3].0, p_pure[3].1 + p_pure[4].1);
    println!("{:21}: {}", p_full[3].0, p_full[3].1 + p_full[4].1);
    println!();
    println!("{:21}: {}", p[4].0, p[4].1);
    println!("{:21}: {}", p_pure[5].0, p_pure[5].1);
    println!("{:21}: {}", p_full[5].0, p_full[5].1);

    let ideal_gas = 1.8707534688259309 * MEGA * PASCAL * KB / KB_old;
    assert_relative_eq!(p[0].1, ideal_gas, max_relative = 1e-14,);
    assert_relative_eq!(p_pure[0].1, ideal_gas, max_relative = 1e-14,);
    assert_relative_eq!(p_full[0].1, ideal_gas, max_relative = 1e-14,);

    let hard_sphere = 54.7102253882827583 * KILO * PASCAL * KB / KB_old;
    assert_relative_eq!(p[1].1, hard_sphere, max_relative = 1e-14,);
    assert_relative_eq!(p_pure[1].1, hard_sphere, max_relative = 1e-14,);
    assert_relative_eq!(p_full[1].1, hard_sphere, max_relative = 1e-14,);

    let hard_chains = -2.0847750028499230 * KILO * PASCAL * KB / KB_old;
    assert_relative_eq!(p[2].1, hard_chains, max_relative = 1e-14,);
    assert_relative_eq!(p_pure[2].1 + p_pure[4].1, hard_chains, max_relative = 2e-13,);
    assert_relative_eq!(p_full[2].1 + p_full[4].1, hard_chains, max_relative = 2e-13,);

    let dispersion = -262.895932352779993 * KILO * PASCAL * KB / KB_old;
    assert_relative_eq!(p[3].1, dispersion, max_relative = 1e-14,);
    assert_relative_eq!(p_pure[3].1, dispersion, max_relative = 1e-14,);
    assert_relative_eq!(p_full[3].1, dispersion, max_relative = 1e-14,);

    let association = -918.3899928262694630 * KILO * PASCAL * KB / KB_old;
    assert_relative_eq!(p[4].1, association, max_relative = 1e-14,);
    assert_relative_eq!(p_pure[5].1, association, max_relative = 1e-14,);
    assert_relative_eq!(p_full[5].1, association, max_relative = 1e-14,);
    Ok(())
}

#[test]
#[allow(non_snake_case)]
fn test_dft_propane() -> Result<(), Box<dyn Error>> {
    // correct for different k_B in old code
    let KB_old = 1.38064852e-23 * JOULE / KELVIN;
    let NAV_old = 6.022140857e23 / MOL;

    let func_pure = PcSaftFunctional::new(parameters("propane")?);
    let func_full = PcSaftFunctional::with_options(
        parameters("propane")?,
        FMTVersion::KierlikRosinberg,
        AssociationVersion::ISaft,
        PcSaftOptions::default(),
    );
    let t = 200.0 * KELVIN;
    let w = 150.0 * ANGSTROM;
    let points = 2048;
    let tc = State::critical_point(&&func_pure, (), None, None, Default::default())?.temperature;
    let vle_pure = PhaseEquilibrium::pure(&&func_pure, t, None, Default::default())?;
    let vle_full = PhaseEquilibrium::pure(&&func_full, t, None, Default::default())?;
    let profile_pure = Interface::planar_from_tanh(&vle_pure, points, w, tc).solve(None)?;
    let profile_full = Interface::planar_from_tanh(&vle_full, points, w, tc).solve(None)?;
    println!(
        "pure {} {} {}",
        profile_pure.surface_tension.unwrap(),
        vle_pure.vapor().density,
        vle_pure.liquid().density
    );
    println!(
        "full {} {} {}",
        profile_full.surface_tension.unwrap(),
        vle_full.vapor().density,
        vle_full.liquid().density
    );

    let vapor_density = 12.2557486248527745 * MOL / METER.powi::<3>() * NAV_old / NAV;
    assert_relative_eq!(
        vle_pure.vapor().density,
        vapor_density,
        max_relative = 1e-13,
    );
    assert_relative_eq!(
        vle_full.vapor().density,
        vapor_density,
        max_relative = 1e-13,
    );

    let liquid_density = 13.8941749145544549 * KILO * MOL / METER.powi::<3>() * NAV_old / NAV;
    assert_relative_eq!(
        vle_pure.liquid().density,
        liquid_density,
        max_relative = 1e-13,
    );
    assert_relative_eq!(
        vle_full.liquid().density,
        liquid_density,
        max_relative = 1e-13,
    );

    let surface_tension = 19.9931025166113692 * MILLI * NEWTON / METER * KB / KB_old;
    let surface_tension_kr = 19.9863313312996169 * MILLI * NEWTON / METER * KB / KB_old;
    assert_relative_eq!(
        profile_pure.surface_tension.unwrap(),
        surface_tension,
        max_relative = 1e-4,
    );
    assert_relative_eq!(
        profile_full.surface_tension.unwrap(),
        surface_tension_kr,
        max_relative = 1e-4,
    );
    Ok(())
}

#[test]
#[allow(non_snake_case)]
fn test_dft_water() -> Result<(), Box<dyn Error>> {
    // correct for different k_B in old code
    let KB_old = 1.38064852e-23 * JOULE / KELVIN;
    let NAV_old = 6.022140857e23 / MOL;

    // reference values for the association functional of Yu and Wu
    let func_pure = PcSaftFunctional::with_options(
        parameters("water_np")?,
        FMTVersion::WhiteBear,
        AssociationVersion::YuWu,
        PcSaftOptions::default(),
    );
    let t = 400.0 * KELVIN;
    let w = 120.0 * ANGSTROM;
    let points = 2048;
    let tc = State::critical_point(&&func_pure, (), None, None, Default::default())?.temperature;
    let vle_pure = PhaseEquilibrium::pure(&&func_pure, t, None, Default::default())?;
    let profile_pure = Interface::planar_from_tanh(&vle_pure, points, w, tc).solve(None)?;
    println!(
        "pure {} {} {}",
        profile_pure.surface_tension.unwrap(),
        vle_pure.vapor().density,
        vle_pure.liquid().density
    );

    let vapor_density = 75.8045715345905222 * MOL / METER.powi::<3>() * NAV_old / NAV;
    assert_relative_eq!(
        vle_pure.vapor().density,
        vapor_density,
        max_relative = 1e-13,
    );

    let liquid_density = 47.8480850281608454 * KILO * MOL / METER.powi::<3>() * NAV_old / NAV;
    assert_relative_eq!(
        vle_pure.liquid().density,
        liquid_density,
        max_relative = 1e-13,
    );

    let surface_tension = 70.1419567481980408 * MILLI * NEWTON / METER * KB / KB_old;
    assert_relative_eq!(
        profile_pure.surface_tension.unwrap(),
        surface_tension,
        max_relative = 1e-4,
    );
    Ok(())
}

#[test]
fn test_entropy_bulk_values() -> Result<(), Box<dyn Error>> {
    let params = PcSaftParameters::from_json(
        vec!["water_np"],
        "tests/pcsaft/test_parameters.json",
        None,
        IdentifierOption::Name,
    )?;
    let joback = Joback::new(JobackParameters::from_json(
        vec!["water_np"],
        "tests/pcsaft/test_parameters_joback.json",
        None,
        IdentifierOption::Name,
    )?);
    let func = EquationOfState::new(joback, PcSaftFunctional::new(params));
    let vle = PhaseEquilibrium::pure(&&func, 350.0 * KELVIN, None, Default::default())?;
    let tc = State::critical_point(&&func, (), None, None, Default::default())?.temperature;
    let profile = Interface::planar_from_tanh(&vle, 2048, 100.0 * ANGSTROM, tc).solve(None)?;
    let s_res = profile.profile.entropy_density(Contributions::Residual)?;
    let s_tot = profile.profile.entropy_density(Contributions::Total)?;
    println!(
        "Density:\n{}",
        profile.profile.density.index_axis(Axis(0), 0).to_owned()
    );
    println!(
        "liquid: {}, vapor: {}",
        profile.vle.liquid().density,
        profile.vle.vapor().density
    );
    println!("\nResidual:\n{s_res:?}");
    println!(
        "liquid: {:?}, vapor: {:?}",
        profile.vle.liquid().molar_entropy(Contributions::Residual)
            / profile.vle.liquid().molar_volume,
        profile.vle.vapor().molar_entropy(Contributions::Residual)
            / profile.vle.vapor().molar_volume
    );
    println!("\nTotal:\n{s_tot:?}");
    println!(
        "liquid: {:?}, vapor: {:?}",
        profile.vle.liquid().molar_entropy(Contributions::Total)
            / profile.vle.liquid().molar_volume,
        profile.vle.vapor().molar_entropy(Contributions::Total) / profile.vle.vapor().molar_volume
    );
    assert_relative_eq!(
        s_res.get(0),
        profile.vle.liquid().molar_entropy(Contributions::Residual)
            / profile.vle.liquid().molar_volume,
        max_relative = 1e-8,
    );
    assert_relative_eq!(
        s_res.get(2047),
        profile.vle.vapor().molar_entropy(Contributions::Residual)
            / profile.vle.vapor().molar_volume,
        max_relative = 1e-6,
    );
    assert_relative_eq!(
        s_tot.get(0),
        profile.vle.liquid().molar_entropy(Contributions::Total)
            / profile.vle.liquid().molar_volume,
        max_relative = 1e-8,
    );
    assert_relative_eq!(
        s_tot.get(2047),
        profile.vle.vapor().molar_entropy(Contributions::Total) / profile.vle.vapor().molar_volume,
        max_relative = 1e-6,
    );
    Ok(())
}

#[test]
fn test_initial_non_bonded_fractions() -> Result<(), Box<dyn Error>> {
    // the initial fractions of non-bonded sites of a profile solve the mass action equations, for
    // local (Yu-Wu, WDA) and nonlocal (iSAFT) association kernels
    for version in [
        AssociationVersion::YuWu,
        AssociationVersion::Wda,
        AssociationVersion::ISaft,
    ] {
        let func = &PcSaftFunctional::with_options(
            parameters("water_np")?,
            FMTVersion::WhiteBear,
            version,
            PcSaftOptions::default(),
        );
        let vle = PhaseEquilibrium::pure(&func, 350.0 * KELVIN, None, Default::default())?;
        let pore = Pore1D::new(
            &func,
            Geometry::Cartesian,
            20.0 * ANGSTROM,
            ExternalPotential::LJ93 {
                sigma_ss: 3.0,
                epsilon_k_ss: 100.0,
                rho_s: 0.08,
            },
            Some(512),
        );
        let profile = pore
            .initialize(vle.liquid(), None, PoreSpecification::ChemicalPotential)?
            .profile;
        let association = profile.functional.association().unwrap();
        let evaluation = association.evaluate(
            profile.temperature.to_reduced(),
            &profile.density.to_reduced(),
            &profile.non_bonded_fractions,
            profile.association_convolver.as_deref().unwrap(),
            profile.association_kernel_convolver.as_deref(),
        );
        assert!(
            evaluation
                .mass_action_residual
                .iter()
                .all(|r| r.abs() < 1e-10)
        );
    }
    Ok(())
}

#[test]
fn test_association_functional() -> Result<(), Box<dyn Error>> {
    // Reference values (reduced units) for the Yu-Wu version, calculated with the former
    // implementation of the Yu-Wu functional as functional contribution (the new implementation
    // agreed to 1e-12): surface tension, and N, dN/dmu, dN/dT, dN/dp in the pore.
    let gamma_ref = 5.89546958776040455e1;
    let pore_ref = [
        2.14194575140416427e-1,
        1.41041271950989350e-4,
        -2.54686328982616384e-4,
        4.72932743004560955e-3,
    ];

    // tight tolerance, so that the comparison is not limited by the convergence of the profiles
    let solver = DFTSolver::new(None).newton(None, None, Some(1e-13));
    let t = 350.0 * KELVIN;
    for version in [
        AssociationVersion::YuWu,
        AssociationVersion::Wda,
        AssociationVersion::ISaft,
    ] {
        let func = &PcSaftFunctional::with_options(
            parameters("water_np")?,
            FMTVersion::WhiteBear,
            version,
            PcSaftOptions::default(),
        );

        // planar interface
        let vle = PhaseEquilibrium::pure(&func, t, None, Default::default())?;
        let interface = Interface::planar_from_tanh(&vle, 1024, 100.0 * ANGSTROM, 600.0 * KELVIN)
            .solve(Some(&solver))?;
        let gamma = interface.surface_tension.unwrap().to_reduced();

        // slit pore
        let bulk = State::new_npt(&func, t, 5.0 * BAR, (), None)?;
        let mut pore = Pore1D::new(
            &func,
            Geometry::Cartesian,
            20.0 * ANGSTROM,
            ExternalPotential::LJ93 {
                epsilon_k_ss: 10.0,
                sigma_ss: 3.0,
                rho_s: 0.08,
            },
            None,
        )
        .initialize(&bulk, None, PoreSpecification::ChemicalPotential)?
        .solve(Some(&solver))?;
        let profile = &mut pore.profile;
        let n = [
            profile.moles().to_reduced()[0],
            profile.dn_dmu()?.to_reduced()[(0, 0)],
            profile.dn_dt_p(&bulk)?.to_reduced()[0],
            profile.dn_dp(&bulk)?.to_reduced()[0],
        ];
        println!("{version:?}: surface tension {gamma}, pore {n:?}");

        if version == AssociationVersion::YuWu {
            assert_relative_eq!(gamma, gamma_ref, max_relative = 1e-10);
            for (n, n_ref) in n.into_iter().zip(pore_ref) {
                assert_relative_eq!(n, n_ref, max_relative = 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn test_region_mean_field_shift() -> Result<(), Box<dyn Error>> {
    // One region covering the whole grid with coupling w: the mean field is the constant potential
    // v = w N, so the profile equals the profile without mean field in the external potential
    // V + w N, and Omega_mf = Omega(V + w N) - w N^2 / 2. Checks the integration weights, sign,
    // factor 1/2 and temperature convention in all one-dimensional geometries.
    let func = &PcSaftFunctional::new(parameters("methane")?);
    let temperature = 200.0 * KELVIN;
    let bulk = State::new_npt(&func, temperature, 5.0 * BAR, (), None)?;
    let kt = (KB * temperature).to_reduced();
    for (g, geometry) in [
        Geometry::Cartesian,
        Geometry::Cylindrical,
        Geometry::Spherical,
    ]
    .into_iter()
    .enumerate()
    {
        let pore = Pore1D::new(
            &func,
            geometry,
            20.0 * ANGSTROM,
            ExternalPotential::LJ93 {
                sigma_ss: 3.0,
                epsilon_k_ss: 100.0,
                rho_s: 0.08,
            },
            Some(256),
        );
        // coupling scaled with the number of molecules N0 without mean field, so that v = w N is of
        // the order of -kT/2 (for a strongly attractive w N the profile has no stable solution); repulsive and attractive
        let n0 = pore
            .initialize(&bulk, None, PoreSpecification::ChemicalPotential)?
            .solve(None)?
            .profile
            .total_moles()
            .to_reduced();
        for w in [0.5 * kt / n0, -0.1 * kt / n0] {
            let mean_field =
                RegionMeanField::new(Array1::zeros(256), Energy::from_reduced(arr2(&[[w]])))?;
            let mf = PoreProfile::new(
                pore.grid.clone(),
                &bulk,
                &pore.external_potential,
                None,
                PoreSpecification::ChemicalPotential,
            )
            .with_mean_field(Some(&mean_field))?
            .solve(None)
            .map_err(|e| format!("geometry {g}, mean field: {e}"))?;
            let n = mf.profile.region_moles().unwrap().to_reduced()[0];
            assert_relative_eq!(
                mf.profile.region_potential().unwrap().to_reduced()[0],
                w * n,
                max_relative = 1e-12
            );
            assert_relative_eq!(
                n,
                mf.profile.total_moles().to_reduced(),
                max_relative = 1e-12
            );
            let shifted: Energy<ndarray::Array2<f64>> =
                &pore.external_potential + Energy::from_reduced(w * n);
            let plain: PoreProfile<ndarray::Ix1, _> = PoreProfile::new(
                pore.grid.clone(),
                &bulk,
                &shifted,
                None,
                PoreSpecification::ChemicalPotential,
            )
            .solve(None)
            .map_err(|e| format!("geometry {g}, shifted potential: {e}"))?;
            let rho_mf = mf.profile.density.to_reduced();
            let rho = plain.profile.density.to_reduced();
            let dev = (&rho_mf - &rho)
                .mapv(f64::abs)
                .fold(0.0f64, |m, &x| m.max(x));
            assert!(
                dev < 1e-8 * rho.fold(0.0f64, |m, &x| m.max(x)),
                "geometry {g}: max deviation {dev}"
            );
            assert_relative_eq!(
                mf.grand_potential.unwrap().to_reduced(),
                plain.grand_potential.unwrap().to_reduced() - 0.5 * w * n * n,
                max_relative = 1e-8
            );
        }
    }
    Ok(())
}

#[test]
fn test_region_mean_field() -> Result<(), Box<dyn Error>> {
    // methane (m = 1) in a slit pore; the grid of a Cartesian Pore1D runs from the pore centre
    // (z = 0) to the wall, regions: the central eighth and the next eighth of the grid, with
    // attractive and repulsive couplings. Checks: zero coupling gives the profile without mean
    // field; Newton, Picard and Anderson give the same profile; dOmega/dmu = -N (Gibbs adsorption
    // equation); dN/dmu from the implicit derivative (Newton Jacobian) equals the finite
    // difference; an attractive coupling increases the adsorption.
    let func = &PcSaftFunctional::new(parameters("methane")?);
    let temperature = 200.0 * KELVIN;
    let n_grid = 512;
    let pore = Pore1D::new(
        &func,
        Geometry::Cartesian,
        20.0 * ANGSTROM,
        ExternalPotential::LJ93 {
            sigma_ss: 3.0,
            epsilon_k_ss: 100.0,
            rho_s: 0.08,
        },
        Some(n_grid),
    );
    let regions = Array1::from_shape_fn(n_grid, |i| match i {
        i if i < n_grid / 8 => 0,
        i if i < n_grid / 4 => 1,
        _ => -1,
    });
    let kt = (KB * temperature).to_reduced();
    let solve =
        |p: Pressure, coupling: [[f64; 2]; 2], solver: Option<&DFTSolver>| -> FeosResult<_> {
            let bulk = State::new_npt(&func, temperature, p, (), None)?;
            let coupling = Energy::from_reduced(arr2(&coupling) * kt);
            let mean_field = RegionMeanField::new(regions.clone(), coupling)?;
            let profile = PoreProfile::new(
                pore.grid.clone(),
                &bulk,
                &pore.external_potential,
                None,
                PoreSpecification::ChemicalPotential,
            )
            .with_mean_field(Some(&mean_field))?
            .solve(solver)?;
            let mu = bulk.residual_chemical_potential().get(0)
                + RGAS * temperature * bulk.density.to_reduced().ln();
            Ok((profile, mu))
        };
    let p = 5.0 * BAR;

    let plain = pore
        .initialize(
            &State::new_npt(&func, temperature, p, (), None)?,
            None,
            PoreSpecification::ChemicalPotential,
        )?
        .solve(None)?;
    let (zero, _) = solve(p, [[0.0, 0.0], [0.0, 0.0]], None)?;
    assert_relative_eq!(
        zero.profile.total_moles(),
        plain.profile.total_moles(),
        max_relative = 1e-10
    );
    assert_relative_eq!(
        zero.grand_potential.unwrap(),
        plain.grand_potential.unwrap(),
        max_relative = 1e-10
    );

    let coupling = [[-2.0, 0.5], [0.5, -1.0]];
    let (mut profile, _) = solve(p, coupling, None)?;
    let picard = DFTSolver::new(None).picard_iteration(None, Some(5000), Some(1e-11), Some(0.15));
    let anderson = DFTSolver::new(None).anderson_mixing(None, Some(1000), Some(1e-11), None, None);
    for solver in [picard, anderson] {
        let (other, _) = solve(p, coupling, Some(&solver))?;
        assert_relative_eq!(
            other.profile.total_moles(),
            profile.profile.total_moles(),
            max_relative = 1e-8
        );
    }
    let (profile_m, mu_m) = solve(p * (1.0 - 1e-4), coupling, None)?;
    let (profile_p, mu_p) = solve(p * (1.0 + 1e-4), coupling, None)?;
    let dn =
        -(profile_p.grand_potential.unwrap() - profile_m.grand_potential.unwrap()) / (mu_p - mu_m);
    assert_relative_eq!(dn, profile.profile.total_moles(), max_relative = 1e-6);
    let dn_dmu =
        (profile_p.profile.total_moles() - profile_m.profile.total_moles()) / (mu_p - mu_m);
    assert_relative_eq!(
        profile.profile.dn_dmu()?.get(0),
        dn_dmu,
        max_relative = 1e-5
    );
    assert!(profile.profile.total_moles() > plain.profile.total_moles());
    Ok(())
}

#[test]
fn test_region_mean_field_errors() -> Result<(), Box<dyn Error>> {
    let e = |w: [[f64; 2]; 2]| Energy::from_reduced(arr2(&w));
    let regions = Array1::from_vec(vec![0, 1, -1]);
    assert!(
        RegionMeanField::new(regions.clone(), Energy::from_reduced(arr2(&[[1.0, 0.0]]))).is_err()
    );
    assert!(RegionMeanField::new(regions.clone(), e([[1.0, 0.5], [0.4, 1.0]])).is_err());
    assert!(RegionMeanField::new(regions.clone(), e([[f64::NAN, 0.0], [0.0, 1.0]])).is_err());
    assert!(
        RegionMeanField::new(Array1::from_vec(vec![0, 2]), e([[1.0, 0.0], [0.0, 1.0]])).is_err()
    );
    let temperature = 200.0 * KELVIN;
    for (comp, n_grid) in [("methane", 64), ("propane", 64)] {
        let func = &PcSaftFunctional::new(parameters(comp)?);
        let bulk = State::new_npt(&func, temperature, 1.0 * BAR, (), None)?;
        let pore = Pore1D::new(
            &func,
            Geometry::Cartesian,
            20.0 * ANGSTROM,
            ExternalPotential::HardWall { sigma_ss: 1.0 },
            Some(n_grid),
        );
        let profile = || {
            PoreProfile::new(
                pore.grid.clone(),
                &bulk,
                &pore.external_potential,
                None,
                PoreSpecification::ChemicalPotential,
            )
        };
        // regions with the wrong shape
        let mf = RegionMeanField::new(
            Array1::zeros(n_grid + 1),
            Energy::from_reduced(arr2(&[[1.0]])),
        )?;
        assert!(profile().with_mean_field(Some(&mf)).is_err());
        // m != 1
        let mf = RegionMeanField::new(Array1::zeros(n_grid), Energy::from_reduced(arr2(&[[1.0]])))?;
        assert_eq!(
            profile().with_mean_field(Some(&mf)).is_err(),
            comp == "propane"
        );
    }
    Ok(())
}
