"""Reference backbones for continuous AR(1) forecasting.

HF LlamaModel (identity rotary embedding for the registered NoPE control) and
FLA recurrent mixers, all from pinned releases. No pretrained weights.
Legacy forecasting models remain available for reproducing old checkpoints.
"""
from contextlib import nullcontext

import torch
from torch import nn


class IdentityRotary(nn.Module):
    """Explicit NoPE adaptation: applying rotary with cos=1, sin=0 is identity."""
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x, position_ids):
        shape = (*position_ids.shape, self.head_dim)
        return x.new_ones(shape), x.new_zeros(shape)


class ReferenceForecaster(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        width, heads = config['width'], config['heads']
        if width % heads or config['precision'] not in ('float32', 'bfloat16'):
            raise ValueError('Invalid head dimensions or precision')
        common = dict(hidden_size=width, num_hidden_layers=config['layers'],
                      intermediate_size=config['intermediate_size'], vocab_size=1,
                      max_position_embeddings=131072, initializer_range=0.02,
                      use_cache=False, pad_token_id=None, bos_token_id=None, eos_token_id=None)
        if config['family'] == 'transformer_nope':
            from transformers import LlamaConfig, LlamaModel
            cfg = LlamaConfig(**common, num_attention_heads=heads, num_key_value_heads=heads,
                              head_dim=width // heads, rms_norm_eps=1e-6,
                              attention_bias=False, mlp_bias=False, attention_dropout=0.,
                              hidden_act='silu', attn_implementation='sdpa')
            self.backbone = LlamaModel(cfg)
            self.backbone.rotary_emb = IdentityRotary(width // heads)
            # Continuous inputs bypass token embeddings; remove unused parameters.
            self.backbone.embed_tokens = None
        elif config['family'] in ('gated_deltanet', 'delta_net', 'kda', 'gated_deltanet2',
                                  'iso_kdn', 'diag_kdn'):
            options = dict(**common, num_heads=heads, norm_eps=1e-6, hidden_act='swish',
                           attn_mode='chunk', use_short_conv=True, conv_size=4,
                           allow_neg_eigval=False, fuse_norm=True, fuse_swiglu=True,
                           fuse_cross_entropy=False)
            key_dim, expand_v = config['key_dim'], config['expand_v']
            if config['family'] == 'delta_net':
                from fla.models.delta_net import DeltaNetConfig, DeltaNetModel
                # DeltaNet's expansion ratios are relative to model width.
                expand_k = heads * key_dim / width
                cfg = DeltaNetConfig(**options, expand_k=expand_k, expand_v=expand_k * expand_v,
                                     use_gate=True, use_beta=True, qk_norm='l2', qk_activation='silu')
                self.backbone = DeltaNetModel(cfg)
            elif config['family'] == 'gated_deltanet':
                from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetModel
                cfg = GatedDeltaNetConfig(**options, num_v_heads=heads, head_dim=key_dim,
                                         expand_v=expand_v, use_gate=True, output_gate_activation='swish')
                self.backbone = GatedDeltaNetModel(cfg)
            else:
                from fla.models.kda import KDAConfig, KDAModel
                cfg = KDAConfig(**options, num_v_heads=heads, head_dim=key_dim, expand_v=expand_v,
                                safe_gate=False)
                cfg.forecast_mixer_family = config['family']
                self.backbone = KDAModel(cfg)
                if config['family'] == 'gated_deltanet2':
                    from fla.layers.gdn2 import GatedDeltaNet2
                    # FLA 0.6.0 ships the GDN-2 mixer without a standalone model.
                    for idx, block in enumerate(self.backbone.layers):
                        mixer = GatedDeltaNet2(hidden_size=width, head_dim=key_dim, expand_v=expand_v,
                                              num_heads=heads, num_v_heads=heads, mode=cfg.attn_mode,
                                              use_short_conv=cfg.use_short_conv, conv_size=cfg.conv_size,
                                              allow_neg_eigval=cfg.allow_neg_eigval, norm_eps=cfg.norm_eps,
                                              layer_idx=idx)
                        mixer.apply(self.backbone._init_weights)
                        block.attn = mixer
                elif config['family'] in ('iso_kdn', 'diag_kdn'):
                    from forecast_kdn import build_kdn_mixer
                    for idx, block in enumerate(self.backbone.layers):
                        block.attn = build_kdn_mixer(config, idx)
            self.backbone.embeddings = None
        else:
            raise ValueError(config['family'])
        self.input = nn.Linear(2, width)
        self.output = nn.Linear(width, 1)
        for layer in (self.input, self.output):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def precision_context(self, device_type):
        if self.config['precision'] == 'bfloat16':
            return torch.autocast(device_type, dtype=torch.bfloat16)
        return nullcontext()

    def forward(self, tokens, states=None, return_state=False):
        if tokens.ndim != 3 or tokens.shape[-1] != 2 or tokens.shape[1] < 1:
            raise ValueError('Expected B,T,2 observed-transition tokens')
        if states is not None and not return_state:
            raise ValueError('Carried state requires return_state=True')
        if return_state and self.config['family'] in ('iso_kdn', 'diag_kdn'):
            raise ValueError('The reference KDN mixer requires one complete sequence per forward pass')
        with self.precision_context(tokens.device.type):
            result = self.backbone(inputs_embeds=self.input(tokens),
                                   past_key_values=states, use_cache=return_state,
                                   return_dict=True)
        # Keep regression readout and MSE in FP32, even with mixed-precision blocks.
        with torch.autocast(tokens.device.type, enabled=False):
            prediction = self.output(result.last_hidden_state.float()).squeeze(-1)
        return (prediction, result.past_key_values) if return_state else prediction

    def description(self):
        recurrent = convolution = uncertainty = 0
        if self.config['family'] != 'transformer_nope':
            for block in self.backbone.layers:
                m = block.attn
                recurrent += m.value_dim * m.head_k_dim
                convolution += (2 * m.key_dim + m.value_dim) * m.conv_size
                uncertainty += getattr(m, 'uncertainty_state_elements', 0)
        mixer = (self.backbone.layers[0].self_attn if self.config['family'] == 'transformer_nope'
                 else self.backbone.layers[0].attn)
        return dict(parameters=sum(p.numel() for p in self.parameters()),
                    backbone_class=type(self.backbone).__name__,
                    mixer_class=type(mixer).__name__,
                    recurrent_state_elements_per_series=recurrent + uncertainty,
                    uncertainty_state_elements_per_series=uncertainty,
                    convolution_cache_elements_per_series=convolution,
                    persistent_state_elements_per_series=recurrent + uncertainty + convolution,
                    positional_embedding='none', precision=self.config['precision'],
                    state_excludes='weights, transient activations; Transformer KV cache grows with history',
                    adaptations=['continuous input/output projections', 'identity rotary for Transformer',
                                 'unused vocabulary embedding removed'])


def build_reference_forecaster(config):
    """Reconstruct the native or feedback reference backbone from its saved config."""
    if 'rich_feedback' in config:
        from forecast_rich_feedback import RichFeedbackForecaster
        return RichFeedbackForecaster(config, config['rich_feedback'])
    if 'gate_feedback' in config:
        from forecast_gate_feedback_model import GateFeedbackForecaster
        return GateFeedbackForecaster(config, config['gate_feedback'])
    return ReferenceForecaster(config)


def build_forecaster(config):
    if config.get('implementation', 'legacy') == 'reference':
        return build_reference_forecaster(config)
    from forecast_models import Forecaster
    return Forecaster(config)
