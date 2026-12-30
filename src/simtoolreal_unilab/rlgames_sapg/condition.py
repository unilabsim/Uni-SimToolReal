"""Use the ordered lookup VJP only in the pinned, coefficient-conditioned SAPG networks."""

from __future__ import annotations

import torch
from rl_games.algos_torch import model_builder
from rl_games.algos_torch.network_builder import A2CBuilder

from . import condition_cuda
from .efficient import OptimizedAgent


class _Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, ids):
        ctx.save_for_backward(ids)
        return table[ids]

    @staticmethod
    def backward(ctx, dy):
        (ids,) = ctx.saved_tensors
        if not torch.is_grad_enabled() and condition_cuda.supports(ids, dy):
            return condition_cuda.backward(ids, dy), None
        # Keep higher derivatives and unexpected upstream strides on ATen.
        grad = dy.new_zeros((6, dy.size(1)))
        return grad.index_put_((ids,), dy, accumulate=True), None


class _Rows:
    def __init__(self, table):
        self.table = table

    def __getitem__(self, ids):
        # The fork computes these control IDs with argmax over exactly six
        # columns. No device-to-host validation is needed in a minibatch.
        return _Lookup.apply(self.table, ids)


class _LookupView:
    """Expose only the two indexed attributes differently inside the stock forward.

    Real parameters stay registered in their original order on the network.
    Tensor subclasses can silently change Adam's choice of foreach kernels.
    """

    def __init__(self, network):
        self.network = network
        self.extra_params = _Rows(network.extra_params)
        if not network.central_value:
            self.sigma = _Rows(network.sigma)

    def __getattr__(self, name):
        return getattr(self.network, name)


class _ConditionNetwork(A2CBuilder.Network):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        if (
            self.net_type != "extra_param"
            or self.extra_params.shape != (6, 32)
            or self.param_ids.numel() != 6
        ):
            raise ValueError("Expected the six SAPG coefficient embeddings")
        if not self.central_value and (
            self.fixed_sigma != "coef_cond"
            or self.sigma.shape != (6, 29)
            or self.sigma_ids.numel() != 6
        ):
            raise ValueError("Expected per-group log standard deviations")

    def forward(self, obs_dict):
        if not torch.is_grad_enabled():
            return super().forward(obs_dict)
        return A2CBuilder.Network.forward(_LookupView(self), obs_dict)


class _ConditionBuilder(A2CBuilder):
    def build(self, name, **kwargs):
        return _ConditionNetwork(self.params, **kwargs)


class ConditionalAgent(OptimizedAgent):
    """Preserve the existing learner and use the public RL-Games builder registry."""

    def load_networks(self, params):
        name = "simtoolreal_sapg_condition"
        model_builder.register_network(name, _ConditionBuilder)
        for network in (params["network"], params["config"]["central_value_config"]["network"]):
            if network["name"] != "actor_critic":
                raise ValueError("Unsupported RL-Games network for SAPG conditioning")
            network["name"] = name
        super().load_networks(params)
