from __future__ import annotations

from typing import Iterable, Type

import torch


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization with explicit same-super-batch steps."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer: Type[torch.optim.Optimizer],
        rho: float = 0.15,
        adaptive: bool = False,
        **kwargs,
    ):
        if rho < 0:
            raise ValueError("rho must be non-negative")
        defaults = {"rho": float(rho), "adaptive": bool(adaptive), **kwargs}
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = True) -> None:
        norm = self._grad_norm()
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite SAM gradient norm: {norm}")
        for group in self.param_groups:
            scale = group["rho"] / (norm + 1e-12)
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                perturbation = (
                    parameter.pow(2) if group["adaptive"] else torch.ones_like(parameter)
                ) * parameter.grad * scale.to(parameter)
                parameter.add_(perturbation)
                self.state[parameter]["sam_perturbation"] = perturbation
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def second_step(self, zero_grad: bool = True) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                perturbation = self.state[parameter].pop("sam_perturbation", None)
                if perturbation is not None:
                    parameter.sub_(perturbation)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def step(self, closure=None):
        raise RuntimeError("SAM requires explicit first_step() and second_step()")

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {
            "sam_state": super().state_dict(),
            "base_optimizer": self.base_optimizer.state_dict(),
        }

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict["sam_state"])
        self.base_optimizer.load_state_dict(state_dict["base_optimizer"])
        self.param_groups = self.base_optimizer.param_groups

    def _grad_norm(self) -> torch.Tensor:
        device = self.param_groups[0]["params"][0].device
        norms = []
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = (parameter.abs() if group["adaptive"] else 1.0) * parameter.grad
                norms.append(torch.norm(gradient, p=2).to(device))
        if not norms:
            raise RuntimeError("SAM first_step found no gradients")
        return torch.norm(torch.stack(norms), p=2)
