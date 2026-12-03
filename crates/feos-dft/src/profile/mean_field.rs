use crate::geometry::Grid;
use feos_core::{FeosError, FeosResult, ReferenceSystem};
use ndarray::{Array, Array1, Array2, ArrayView, Axis, Dimension, Zip};
use num_dual::DualNum;
use quantity::{Energy, Temperature};
use std::sync::Arc;

/// Mean-field interaction between the molecules in disjoint regions of the grid.
///
/// $$F^\mathrm{mf}=\frac{1}{2}\sum_{kl}W_{kl}N_kN_l,\qquad N_k=\sum_i\int_{V_k}\rho_i(\mathbf{r})\mathrm{d}\mathbf{r}$$
///
/// e.g. interactions between molecules at different adsorption sites that are not described by
/// the Helmholtz energy functional. A molecule in region $k$ feels the potential
/// $v_k=\sum_lW_{kl}N_l$, which enters the Euler-Lagrange equation in addition to the external
/// potential. The term is included in the grand potential and, like the external potential, it
/// does not depend on temperature. Only for molecules with one segment ($m=1$); the molecules of
/// all components count equally in $N_k$.
///
/// $N_k$ is the integral of the density over region $k$ on the grid of the profile. On a
/// three-dimensional grid it is the number of molecules in the region per periodic cell (or in
/// the region). On one- and two-dimensional grids, feos assumes a length of 1 Å in the
/// periodic directions, so $N_k$ is a number per Å² (one dimension) or per Å (two dimensions) and
/// $W$ correspondingly an energy times Å² or Å. The grid of a [Pore1D](crate::adsorption::Pore1D)
/// with Cartesian geometry spans half of the slit pore, so a region on it describes a region and
/// its mirror image, of which $N_k$ counts one.
#[derive(Clone)]
pub struct RegionMeanField<D: Dimension> {
    regions: Array<isize, D>,
    coupling: Energy<Array2<f64>>,
}

impl<D: Dimension> RegionMeanField<D> {
    /// Create a mean-field interaction from the region of every grid point (negative values: the
    /// point belongs to no region) and the symmetric interaction energies $W_{kl}$ between
    /// molecules in regions $k$ and $l$ (a square matrix with one row per region).
    pub fn new(regions: Array<isize, D>, coupling: Energy<Array2<f64>>) -> FeosResult<Self> {
        let w = coupling.to_reduced();
        let n = w.nrows();
        if w.ncols() != n {
            return Err(FeosError::Error(format!(
                "RegionMeanField: the coupling matrix must be square (shape {:?}).",
                w.shape()
            )));
        }
        if w.iter().any(|x| !x.is_finite()) {
            return Err(FeosError::Error(
                "RegionMeanField: the coupling matrix must be finite.".into(),
            ));
        }
        if regions.iter().any(|&k| k >= n as isize) {
            return Err(FeosError::Error(format!(
                "RegionMeanField: region indices must be smaller than the size of the coupling matrix ({n})."
            )));
        }
        let scale = w.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
        if Zip::from(&w)
            .and(w.t())
            .fold(false, |asym, &a, &b| asym || (a - b).abs() > 1e-12 * scale)
        {
            return Err(FeosError::Error(
                "RegionMeanField: the coupling matrix must be symmetric.".into(),
            ));
        }
        Ok(Self { regions, coupling })
    }

    /// The region of every grid point (negative values: no region).
    pub fn regions(&self) -> &Array<isize, D> {
        &self.regions
    }

    /// The interaction energies $W_{kl}$.
    pub fn coupling(&self) -> &Energy<Array2<f64>> {
        &self.coupling
    }

    /// Reduced form for a profile on `grid` at `temperature`.
    pub(crate) fn reduce(
        &self,
        grid: &Grid,
        temperature: Temperature,
    ) -> FeosResult<ReducedRegionMeanField<D>> {
        let shape: Vec<_> = grid.axes().iter().map(|ax| ax.grid.len()).collect();
        if self.regions.shape() != shape.as_slice() {
            return Err(FeosError::Error(format!(
                "RegionMeanField: the regions have shape {:?}, the grid has {:?} points.",
                self.regions.shape(),
                shape
            )));
        }
        let (axis_weights, functional_determinant) = grid.integration_weights();
        let mut weights = Array::from_elem(self.regions.raw_dim(), functional_determinant);
        for (i, w) in axis_weights.into_iter().enumerate() {
            for mut l in weights.lanes_mut(Axis(i)) {
                l *= w;
            }
        }
        Ok(ReducedRegionMeanField {
            regions: Arc::new(self.regions.clone()),
            coupling: Arc::new(self.coupling.to_reduced() / temperature.to_reduced()),
            weights: Arc::new(weights),
        })
    }
}

/// [RegionMeanField] with the coupling divided by $k_\mathrm{B}T$ of the profile and the
/// integration weights of the grid. Cloning a profile shares the arrays.
#[derive(Clone)]
pub(crate) struct ReducedRegionMeanField<D: Dimension> {
    regions: Arc<Array<isize, D>>,
    coupling: Arc<Array2<f64>>,
    weights: Arc<Array<f64, D>>,
}

impl<D: Dimension> ReducedRegionMeanField<D> {
    pub(crate) fn into_dyn(self) -> ReducedRegionMeanField<ndarray::IxDyn> {
        ReducedRegionMeanField {
            regions: Arc::new(Arc::unwrap_or_clone(self.regions).into_dyn()),
            coupling: self.coupling,
            weights: Arc::new(Arc::unwrap_or_clone(self.weights).into_dyn()),
        }
    }

    /// Number of molecules $N_k$ in every region for the total density `density` (sum over all
    /// segments).
    pub(crate) fn moles<N: DualNum<Primitive = f64> + Copy>(
        &self,
        density: ArrayView<N, D>,
    ) -> Array1<N> {
        let mut n = Array1::from_elem(self.coupling.nrows(), N::zero());
        Zip::from(&density)
            .and(self.weights.as_ref())
            .and(self.regions.as_ref())
            .for_each(|&rho, &w, &k| {
                if k >= 0 {
                    n[k as usize] += rho * w;
                }
            });
        n
    }

    /// Potential $\beta v_k$ of every region (at the temperature of the profile, multiplied by
    /// `ratio` like the external potential) for the total density `density`.
    pub(crate) fn region_potential<N: DualNum<Primitive = f64> + Copy>(
        &self,
        density: ArrayView<N, D>,
        ratio: N,
    ) -> Vec<N> {
        let n = self.moles(density);
        self.coupling
            .outer_iter()
            .map(|w| {
                w.iter()
                    .zip(&n)
                    .fold(N::zero(), |acc, (&w, &n)| acc + n * w)
                    * ratio
            })
            .collect()
    }

    /// Potential $\beta v_k$ (at the temperature of the profile, multiplied by `ratio` like the
    /// external potential) on every grid point for the total density `density`.
    pub(crate) fn potential<N: DualNum<Primitive = f64> + Copy>(
        &self,
        density: ArrayView<N, D>,
        ratio: N,
    ) -> Array<N, D> {
        let v = self.region_potential(density, ratio);
        self.regions
            .mapv(|k| if k >= 0 { v[k as usize] } else { N::zero() })
    }
}
