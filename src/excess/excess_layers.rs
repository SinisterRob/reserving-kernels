//! Parameterized lognormal severity layering and Limited Expected Values (LEV)
//! delegated to [`actuarial_core::layers`].

use crate::error::ReservingError;

/// Strongly-typed excess-of-loss layer specification `(attachment, limit)`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerSpec {
    /// Attachment point `A >= 0`.
    pub attachment: f64,
    /// Layer width (limit) `L >= 0`.
    pub limit: f64,
}

impl LayerSpec {
    #[inline]
    pub(crate) fn to_core(self) -> actuarial_core::layers::LayerSpec {
        actuarial_core::layers::LayerSpec {
            attachment: self.attachment,
            limit: self.limit,
        }
    }

    #[inline]
    fn from_core(spec: actuarial_core::layers::LayerSpec) -> Self {
        Self {
            attachment: spec.attachment,
            limit: spec.limit,
        }
    }

    /// Construct a validated layer from `(attachment, limit)` where `top = attachment + limit`.
    #[inline]
    pub fn from_attachment_limit(attachment: f64, limit: f64) -> Result<Self, ReservingError> {
        actuarial_core::layers::LayerSpec::from_attachment_limit(attachment, limit)
            .map(Self::from_core)
            .map_err(Into::into)
    }

    /// Construct a validated layer using reinsurance notation: `limit` excess of `attachment`.
    #[inline]
    pub fn xs(limit: f64, attachment: f64) -> Result<Self, ReservingError> {
        actuarial_core::layers::LayerSpec::xs(limit, attachment)
            .map(Self::from_core)
            .map_err(Into::into)
    }

    /// Construct a ground-up layer `0` to `limit`.
    #[inline]
    pub fn ground_up(limit: f64) -> Result<Self, ReservingError> {
        actuarial_core::layers::LayerSpec::ground_up(limit)
            .map(Self::from_core)
            .map_err(Into::into)
    }

    /// Construct a validated layer from `(attachment, top)` where `limit = top - attachment`.
    #[inline]
    pub fn from_attachment_top(attachment: f64, top: f64) -> Result<Self, ReservingError> {
        actuarial_core::layers::LayerSpec::from_attachment_top(attachment, top)
            .map(Self::from_core)
            .map_err(Into::into)
    }

    /// Exhaustion point `attachment + limit`.
    #[inline]
    pub fn top(self) -> f64 {
        self.to_core().top()
    }
}

/// Analytical lognormal severity layer model backed by [`actuarial_core::layers::LognormalLayerModel`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct LognormalLayerModel(actuarial_core::layers::LognormalLayerModel);

impl LognormalLayerModel {
    /// Construct a validated lognormal layer model from ground-up `mean > 0` and log-scale `sigma > 0`.
    #[inline]
    pub fn try_new(mean: f64, sigma: f64) -> Result<Self, ReservingError> {
        actuarial_core::layers::LognormalLayerModel::try_new(mean, sigma)
            .map(Self)
            .map_err(Into::into)
    }

    /// Ground-up mean severity.
    #[inline]
    pub fn mean(&self) -> f64 {
        self.0.mean()
    }

    /// Log-scale standard deviation `sigma`.
    #[inline]
    pub fn sigma(&self) -> f64 {
        self.0.sigma()
    }

    /// Closed-form Limited Expected Value `E[X ∧ L]`.
    #[inline]
    pub fn exact_lev(&self, limit: f64) -> f64 {
        self.0.exact_lev(limit)
    }

    /// Closed-form expected loss in layer `[attachment, top]`.
    #[inline]
    pub fn exact_layer(&self, attachment: f64, top: f64) -> f64 {
        self.0.exact_layer(attachment, top)
    }

    /// Closed-form expected loss in the typed [`LayerSpec`] layer.
    #[inline]
    pub fn exact_layer_spec(&self, layer: LayerSpec) -> f64 {
        self.0.exact_layer_spec(layer.to_core())
    }

    /// Exceedance probability `P(X > threshold)`.
    #[inline]
    pub fn exceedance_prob(&self, threshold: f64) -> f64 {
        self.0.exceedance_prob(threshold)
    }

    /// Lognormal probability density function `f_X(x)`.
    #[inline]
    pub fn pdf(&self, x: f64) -> f64 {
        self.0.pdf(x)
    }
}

/// Deterministic antithetic Monte Carlo lognormal layer sampler backed by
/// [`actuarial_core::layers::LognormalLayerSampler`].
#[derive(Debug, Clone)]
pub struct LognormalLayerSampler(actuarial_core::layers::LognormalLayerSampler);

impl LognormalLayerSampler {
    /// Generate `n_samples` (rounded up to even for antithetic pairing) deterministic draws.
    #[inline]
    pub fn try_new(
        model: LognormalLayerModel,
        n_samples: usize,
        seed: u64,
    ) -> Result<Self, ReservingError> {
        actuarial_core::layers::LognormalLayerSampler::try_new(model.0, n_samples, seed)
            .map(Self)
            .map_err(Into::into)
    }

    /// Underlying analytical [`LognormalLayerModel`].
    #[inline]
    pub fn model(&self) -> LognormalLayerModel {
        LognormalLayerModel(self.0.model())
    }

    /// Number of antithetic draws held by this sampler.
    #[inline]
    pub fn n_samples(&self) -> usize {
        self.0.n_samples()
    }

    /// Simulated Limited Expected Value `E[X ∧ L]` in `O(log N)`.
    #[inline]
    pub fn simulated_lev(&self, limit: f64) -> f64 {
        self.0.simulated_lev(limit)
    }

    /// Simulated expected loss in layer `[attachment, top]` in `O(log N)`.
    #[inline]
    pub fn simulated_layer(&self, attachment: f64, top: f64) -> f64 {
        self.0.simulated_layer(attachment, top)
    }
}
