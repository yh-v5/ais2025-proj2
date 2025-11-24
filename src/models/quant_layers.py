from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn


def _symmetric_quant_params(weight: torch.Tensor, num_bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if num_bits >= 32:
        return weight.clone(), torch.ones(1, device=weight.device, dtype=weight.dtype)

    max_val = weight.abs().max()
    if max_val <= 0:
        return torch.zeros_like(weight), torch.ones(1, device=weight.device, dtype=weight.dtype)

    if num_bits == 1:
        scale = max_val
        quantized = weight.sign() * scale
        return quantized, torch.as_tensor(scale, device=weight.device, dtype=weight.dtype)

    qmax = (1 << (num_bits - 1)) - 1
    scale = max_val / qmax
    w_int = torch.clamp((weight / scale).round(), -qmax, qmax)
    quantized = w_int * scale
    return quantized, torch.as_tensor(scale, device=weight.device, dtype=weight.dtype)


def quantize_weight(weight: torch.Tensor, num_bits: int) -> torch.Tensor:
    quantized, _ = _symmetric_quant_params(weight, num_bits)
    return quantized


def _fake_quant_activation(
    x: torch.Tensor,
    num_bits: int,
    unsigned: bool,
) -> torch.Tensor:
    """Fake-quantize activations with STE."""
    if num_bits >= 32:
        return x
    if unsigned:
        max_val = x.max()
        if max_val <= 0:
            return torch.zeros_like(x)
        qmax = (1 << num_bits) - 1
        scale = max_val / qmax
        x_int = torch.clamp((x / scale).round(), 0, qmax)
    else:
        max_val = x.abs().max()
        if max_val <= 0:
            return torch.zeros_like(x)
        qmax = (1 << (num_bits - 1)) - 1
        scale = max_val / qmax
        x_int = torch.clamp((x / scale).round(), -qmax, qmax)
    x_q = x_int * scale
    return x + (x_q - x).detach()


class QATLinear(nn.Linear):
    """Linear layer with symmetric fake quantization on weights and optional activation quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_bits: int,
        bias: bool = True,
        act_bits_in: Optional[int] = None,
        act_bits_out: Optional[int] = None,
        unsigned_input: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        if num_bits < 1:
            raise ValueError("num_bits must be >= 1")
        self.num_bits = num_bits
        self.act_bits_in = act_bits_in
        self.act_bits_out = act_bits_out
        self.unsigned_input = unsigned_input

    def _fake_quant_weight(self) -> torch.Tensor:
        quantized, _ = _symmetric_quant_params(self.weight, self.num_bits)
        # Straight-through estimator: gradients pass through original weight
        return self.weight + (quantized - self.weight).detach()

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if self.act_bits_in is not None:
            input = _fake_quant_activation(input, self.act_bits_in, unsigned=self.unsigned_input)
        weight_q = self._fake_quant_weight()
        out = nn.functional.linear(input, weight_q, self.bias)
        if self.act_bits_out is not None:
            out = _fake_quant_activation(out, self.act_bits_out, unsigned=False)
        return out


def apply_ptq_to_linear(linear: nn.Linear, num_bits: int) -> None:
    """In-place symmetric PTQ on a Linear layer's weights."""
    if num_bits < 1:
        raise ValueError("num_bits must be >= 1")
    with torch.no_grad():
        linear.weight.copy_(quantize_weight(linear.weight, num_bits))
        # Bias remains in FP32 per experimental focus


def _quantize_activation_ptq(x: torch.Tensor, num_bits: int, unsigned: bool) -> torch.Tensor:
    """Statically quantize activations (no STE, for PTQ/inference)."""
    if num_bits >= 32:
        return x
    if unsigned:
        max_val = x.max()
        if max_val <= 0:
            return torch.zeros_like(x)
        qmax = (1 << num_bits) - 1
        scale = max_val / qmax
        x_int = torch.clamp((x / scale).round(), 0, qmax)
    else:
        max_val = x.abs().max()
        if max_val <= 0:
            return torch.zeros_like(x)
        qmax = (1 << (num_bits - 1)) - 1
        scale = max_val / qmax
        x_int = torch.clamp((x / scale).round(), -qmax, qmax)
    return x_int * scale


class PTQLinearWithAct(nn.Module):
    """Wrapper adding PTQ activation quantization around an already quantized Linear layer."""

    def __init__(
        self,
        base: nn.Linear,
        act_bits_in: int,
        act_bits_out: int,
        unsigned_input: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.act_bits_in = act_bits_in
        self.act_bits_out = act_bits_out
        self.unsigned_input = unsigned_input

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = _quantize_activation_ptq(input, self.act_bits_in, unsigned=self.unsigned_input)
        y = nn.functional.linear(x, self.base.weight, self.base.bias)
        y = _quantize_activation_ptq(y, self.act_bits_out, unsigned=False)
        return y


def create_ptq_linear_with_activation(
    base: nn.Linear,
    act_bits_in: int,
    act_bits_out: int,
    unsigned_input: bool = True,
) -> nn.Module:
    """Create a PTQ Linear wrapper that quantizes both input and output activations."""
    if act_bits_in < 1 or act_bits_out < 1:
        raise ValueError("act_bits_in/out must be >= 1")
    return PTQLinearWithAct(base, act_bits_in=act_bits_in, act_bits_out=act_bits_out, unsigned_input=unsigned_input)


