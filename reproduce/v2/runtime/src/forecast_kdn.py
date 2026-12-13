"""Adapters for the reference Kalman Delta Networks mixer in our forecasting blocks."""

import hashlib
import importlib
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F


KDN_REPOSITORY = "https://github.com/ngocbh/kalman-delta-networks"
KDN_REVISION = "53e437be8591521a508bb6a04cd5b26594a3d5ec"
KDN_FLA_REVISION = "4b02d15d6a68700181b180235be62a9fb95d2a38"
# Also verifies mixer-only deployments that mount the published files without
# loading the unrelated language-model trainer under lit_gpt.__init__.
_SOURCE_HASHES = {
    "iso_kdn": (
        "8b8d7270affdd1dd4a7fd45aca80e1208e7ed18956922569c47a690e6d5cd583",
        "847038346e742bd8c9e5014b981d94f3b2e5d521051c64f6645b3dbfe528d25b",
        "c6ce4080c7d5a470df2466f9bfa60d9526f45f26cc92f5ebe69dfbc3598f1d4d",
    ),
    "diag_kdn": (
        "5829513fa6f062a7fd479b410085c01f2434c4c0c12d9e225bae436241414583",
        "45bc735ba4784e0026e86c71387af511e15cf65b15eef7088aa4977e98f5f68e",
        "87876ebe27fb175685548b7d8d59ad83e5c3e04164be78b4366f2a7ea226327d",
    ),
}


@lru_cache(maxsize=2)
def _reference_module(family):
    module = importlib.import_module(f"lit_gpt.{family}")
    layer_path = Path(module.__file__)
    paths = [layer_path, *(layer_path.parent / "kdn_ops" / f"{family}_{variant}.py"
                           for variant in ("chunk", "naive"))]
    for path, expected in zip(paths, _SOURCE_HASHES[family]):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{path} differs from {KDN_REPOSITORY}@{KDN_REVISION}")
    return module


def build_kdn_mixer(config, layer_idx):
    """Return the published fixed-length mixer with the same block-call ABI as FLA."""
    family = config["family"]
    if family not in _SOURCE_HASHES:
        raise ValueError(f"Unsupported KDN family {family!r}")
    if config["expand_v"] != 1 or config["width"] != config["heads"] * config["key_dim"]:
        raise ValueError("Reference KDN requires expand_v=1 and width=heads*key_dim")
    module = _reference_module(family)
    cls = (module.IsotropicKalmanDeltaNetwork if family == "iso_kdn"
           else module.DiagonalKalmanDeltaNetwork)
    mixer = cls(hidden_size=config["width"], head_dim=config["key_dim"],
                num_heads=config["heads"], expand_v=1.0, conv_size=4,
                norm_eps=1e-6, layer_idx=layer_idx)
    mixer.conv_size = 4
    mixer.uncertainty_state_elements = (config["heads"] if family == "iso_kdn"
                                        else config["width"])
    return mixer


def qualify_iso_kdn(mixer):
    """Compare the fused gains and memory outputs to the authors' tokenwise oracle.

    Two chunks and a partial final chunk exercise the scan boundaries. The
    projected layer inputs are shared. The reference derives the gates in
    PyTorch and differentiates the full recurrence, independently of Triton.
    This is an isolated test of the kernels used by the forecasting model.
    """
    _reference_module("iso_kdn")
    from lit_gpt.kdn_ops import iso_kdn_chunk as fast
    from lit_gpt.kdn_ops.iso_kdn_naive import naive_recurrent_iso_kdn

    device = mixer.A_log.device
    if device.type != "cuda":
        raise ValueError("The production KDN recurrence requires CUDA")
    generator = torch.Generator(device=device).manual_seed(9307)
    heads, dim = mixer.num_heads, mixer.head_k_dim
    shape = (1, 131, heads, dim)
    def sample(size):
        return torch.randn(size, device=device, generator=generator, dtype=torch.float32)

    q, k, v, g = [sample(shape).requires_grad_() for _ in range(4)]
    noise = sample((shape[0], shape[1], heads * 2)).requires_grad_()
    prior = mixer.initial_precision_param.detach().clone().requires_grad_()
    A = mixer.A_log.detach().float()
    dt = mixer.dt_bias.detach().float()
    w_bias = mixer.omega_proj.bias.detach().float()
    r_bias = mixer.r_proj.bias.detach().float()
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        q_bf, k_bf, v_bf = [t.to(torch.bfloat16) for t in (q, k, v)]
        cumul, contraction, omega, r, precision = fast._iso_kdn_gate_precumsum_paired(
            g, noise, w_bias, r_bias, A, dt, prior, mixer.omega_min, mixer.r_min)
        gain = fast.iso_kdn_gain(contraction, omega, r, precision, head_dim=dim,
                                 info_scale=mixer.info_scale)
        actual = fast._chunk_kda_precumsum_paired(q_bf, k_bf, v_bf, cumul, gain)

        # Production normalizes q/k before scanning, whereas the oracle uses
        # the supplied keys directly. Differentiate through normalization here.
        def unit(t):
            x = t.float()
            return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

        alpha = (-A.exp()[:, None] * F.softplus(g + dt.view(heads, dim))).exp()
        w_raw, r_raw = noise.chunk(2, dim=-1)
        reference, _ = naive_recurrent_iso_kdn(
            unit(q_bf), unit(k_bf), v_bf.float(), alpha,
            F.softplus(w_raw + w_bias) + mixer.omega_min,
            F.softplus(r_raw + r_bias) + mixer.r_min,
            initial_precision=F.softplus(prior) + 0.1, info_scale=mixer.info_scale)
        cotangent = sample(shape)
        inputs = (q, k, v, g, noise, prior)
        actual_grad = torch.autograd.grad((actual.float() * cotangent).sum(), inputs,
                                          retain_graph=True)
        reference_grad = torch.autograd.grad((reference * cotangent).sum(), inputs)

    errors = {}
    for name, observed, expected in zip(
        ("output", "q", "k", "v", "retention", "noise", "prior"),
        (actual, *actual_grad), (reference, *reference_grad),
    ):
        observed = observed.detach().float()
        expected = expected.detach().float()
        error = (observed - expected).norm() / expected.norm().clamp_min(1e-8)
        errors[name] = error.item()
        tolerance = 0.025 if name == "output" else 0.05
        if not errors[name] <= tolerance:
            raise AssertionError(f"KDN {name} relative L2 error {errors[name]:.5f} exceeds {tolerance}")
    return {"kdn_revision": KDN_REVISION, "relative_l2": errors, "positions": shape[1]}
