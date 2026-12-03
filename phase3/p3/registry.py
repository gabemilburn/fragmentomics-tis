"""Named prior families (Experiment B) and the generic baseline (A2). See PRIORS.md for the generating mechanisms."""
from .priors import PriorConfig

ALL_SIGNALS = ("dense", "sparse", "subspace", "genomic")

PRIORS = {
    # B1: synthetic latent-factor background, class-conditional mean shifts (dense / sparse / in the factor subspace)
    "latent": PriorConfig(background="latent"),
    # B1 variant: discriminative labels (linear or random-Fourier function of the latent factors)
    "latent_disc": PriorConfig(background="latent", labels="discriminative"),
    # B2: Gaussian with the independent reference pool's covariance (top 256 axes + residual), spectrum perturbed
    "emp": PriorConfig(background="emp", signals=ALL_SIGNALS),
    # B4: real reference specimens as background + genome-structured tumour-like signal only
    "bio": PriorConfig(background="ref", signals=("genomic",), shared=0.8, amp_sd=(0.5, 1.5)),
    # B5: real reference feature vectors, labels from random functions of their principal coordinates
    "ref_disc": PriorConfig(background="ref", labels="discriminative"),
    # B4/B2 hybrid: real reference background + all signal types
    "ref": PriorConfig(background="ref", signals=ALL_SIGNALS),
    # B7: real reference background; class signals in the span of reference cancer-vs-healthy deviations (+ sparse),
    # shared tumour component in the same span
    "canc": PriorConfig(background="ref", signals=("cancer", "sparse"), shared=0.8, amp_sd=(0.3, 1.5)),
}
GENERIC = "generic"  # nanoTabICL SCM dump (p3.generic)
