"""ModelConfig (RunConfig.model).

Kept in a TORCH-FREE module so the run driver (RunConfig) can embed it
without importing torch (layering: runtime may import bgrl.nn modules, but no
heavy package at module scope). bgrl.nn.model re-exports it.

Every field is STRUCTURAL: a change alters parameter names or shapes, so it
is refused on resume (fork the run instead).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from bgrl.core.config import config_section, knob
from bgrl.core.errors import ConfigError

DEFAULT_BUILDER = "bgrl.nn.trunk:build_reference_model"

AUX_LOSSES = ("mse", "huber", "bce", "ce")
GRID_GEOMETRIES = ("square", "hex")     # == nn.builders.GEOMETRIES (torch-free copy)
HLGAUSS_BINS = 51
"""Default hlgauss bin count; lo/hi default to [0, 1] (prob) / [-1, 1] (real,
normalised units)."""


@dataclass(frozen=True)
class AuxSpec:
    """One aux head: an mlp(dim -> out_dim, `layers` Linear layers) on `source`
    ('global', an entity set, a grid, or 'privileged' = the critic token);
    loss = weight * masked mean over the MASKED elements (nn.loss._aux_term).
    out_dim 1 -> pred (B,) (or (B, N) per token); 'ce' -> out_dim classes.
    Model params live under 'aux.<name>.' (owned, excluded from the
    inference export by prefix). Duck-types loss.AuxLossSpec."""
    name: str
    source: str = "global"
    out_dim: int = 1
    loss: str = "mse"
    weight: float = 1.0
    layers: int = 3
    huber_delta: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or "." in self.name:
            raise ConfigError(f"aux name {self.name!r} must be a non-empty str without '.'")
        if self.loss not in AUX_LOSSES:
            raise ConfigError(f"aux {self.name!r}: loss {self.loss!r} not in {AUX_LOSSES}")
        if int(self.out_dim) < 1 or int(self.layers) < 1:
            raise ConfigError(f"aux {self.name!r}: out_dim and layers must be >= 1")
        if self.loss == "ce" and int(self.out_dim) < 2:
            raise ConfigError(f"aux {self.name!r}: 'ce' needs out_dim = classes >= 2")

    @classmethod
    def from_any(cls, x: Any) -> AuxSpec:
        """AuxSpec | dict | any object with the loss fields (AuxLossSpec)."""
        if isinstance(x, cls):
            return x
        if isinstance(x, Mapping):
            names = {f.name for f in dataclasses.fields(cls)}
            bad = sorted(set(x) - names)
            if bad:
                raise ConfigError(f"aux spec {dict(x)!r}: unknown keys {bad}")
            return cls(**dict(x))
        return cls(**{f.name: getattr(x, f.name) for f in dataclasses.fields(cls)
                      if hasattr(x, f.name)})


def aux_specs(items: Iterable[Any]) -> tuple[AuxSpec, ...]:
    """Parse a list of AuxSpec-likes; duplicate names -> ConfigError."""
    out = tuple(AuxSpec.from_any(a) for a in items)
    names = [a.name for a in out]
    if len(set(names)) != len(names):
        raise ConfigError(f"duplicate aux names {names}")
    return out


@config_section
class ModelConfig:
    """Model architecture. `builder` names the build function
    ('module:function', called as fn(schema, actions, streams, cfg)); the
    other fields configure the reference trunk (nn/trunk.py) and are
    passed unchanged to a custom builder, which may ignore them."""
    builder: str = knob(
        DEFAULT_BUILDER, cls="structural",
        doc="'module:function' model builder; default: the reference trunk. A game "
            "with its own layers names its own builder")
    dim: int = knob(
        128, cls="structural",
        doc="trunk width (every stream token and the global token)")
    blocks: int = knob(
        3, cls="structural",
        doc="number of trunk blocks (set blocks + global mlp + bridge)")
    head_layers: int = knob(
        2, cls="structural",
        doc="Linear layers per policy / value head (1 = a single nn.Linear)")
    heads: int = knob(
        4, cls="structural", doc="attention heads; must divide dim")
    kernel: int = knob(
        3, cls="structural", doc="GridBlock conv kernel (odd; grid streams)")
    grid_kernel: dict = knob(
        {}, cls="structural",
        doc="per-grid GridBlock kernel {grid: k | [kh, kw]} (odd sizes) overriding "
            "`kernel` for that grid stream; 1 on an axis = no mixing along it "
            "(an unordered axis, e.g. the cards of a hand)")
    grid_geometry: dict = knob(
        {}, cls="structural",
        doc="per-grid lattice {grid: 'square' | 'hex'} (default square); 'hex' "
            "means the grid is an axial array (bgrl.core.hexgrid) and its convs "
            "are HexConv2d with ONE odd kernel size (no [kh, kw])")
    sum_pool: bool = knob(
        True, cls="structural",
        doc="add masked SUM pools of every stream into global each block "
            "(counts survive pooling)")
    self_attention: bool = knob(
        True, cls="structural",
        doc="self-attention over entity sets (else token-wise mlp blocks)")
    self_attn_max: int = knob(
        256, cls="structural", unit="tokens",
        doc="guard: a batch whose entity set is wider than this raises "
            "(O(N^2) attention); set self_attention=False for big sets")
    priv_blocks: int = knob(
        1, cls="structural", doc="blocks of the privileged critic, built only when the "
                                "encoder has privileged tensors; runs do not train it yet")
    value_family: dict[str, str] = knob(
        {}, cls="structural",
        doc="{stream: family}: sigmoid_scalar | real_scalar | hlgauss | "
            "seat_vector; default sigmoid_scalar for prob streams and "
            "real_scalar for real streams")
    hlgauss: dict = knob(
        {}, cls="structural",
        doc="hlgauss support in NORMALISED units: {lo, hi, bins} for every "
            "hlgauss stream and/or {stream: {lo, hi, bins}} per stream; "
            "defaults bins 51, [0, 1] (prob) / [-1, 1] (real)")
    max_seats: int = knob(
        0, cls="structural",
        doc="seat_vector width; 0 = ActionSchema.max_seats (build_for_game "
            "fills it from GameModule.max_seats)")
    aux: list = knob(
        [], cls="structural",
        doc="AuxSpec dicts {name, source, out_dim, loss, weight, layers, "
            "huber_delta} (aux heads under 'aux.<name>')")

    def __post_init__(self) -> None:
        if ":" not in self.builder:
            raise ConfigError(f"ModelConfig.builder must be 'module:function', "
                              f"got {self.builder!r}", context={"field": "builder"})
        for name in ("dim", "heads", "head_layers", "self_attn_max"):
            if getattr(self, name) < 1:
                raise ConfigError(f"ModelConfig.{name} must be >= 1",
                                  context={"field": name})
        for name in ("blocks", "priv_blocks"):
            if getattr(self, name) < 0:
                raise ConfigError(f"ModelConfig.{name} must be >= 0",
                                  context={"field": name})
        if self.dim % self.heads:
            raise ConfigError(f"ModelConfig.heads ({self.heads}) must divide dim "
                              f"({self.dim})", context={"field": "heads"})
        if self.kernel < 1 or self.kernel % 2 != 1:
            raise ConfigError(f"ModelConfig.kernel must be odd, got {self.kernel}",
                              context={"field": "kernel"})
        for g, k in dict(self.grid_kernel).items():
            ks = [k] if isinstance(k, int) else list(k) if isinstance(k, (list, tuple)) else []
            if not isinstance(g, str) or len(ks) not in (1, 2) \
                    or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 or x % 2 != 1
                           for x in ks):
                raise ConfigError(f"ModelConfig.grid_kernel[{g!r}] must be an odd int or "
                                  f"[kh, kw] of odd ints, got {k!r}",
                                  context={"field": "grid_kernel"})
        for g, geo in dict(self.grid_geometry).items():
            if not isinstance(g, str) or geo not in GRID_GEOMETRIES:
                raise ConfigError(f"ModelConfig.grid_geometry[{g!r}] must be one of "
                                  f"{GRID_GEOMETRIES}, got {geo!r}",
                                  context={"field": "grid_geometry"})
            k = dict(self.grid_kernel).get(g, self.kernel)
            if geo == "hex" and not isinstance(k, int):
                raise ConfigError(f"ModelConfig.grid_kernel[{g!r}] = {k!r}: grid {g!r} is "
                                  f"hex, which takes ONE odd kernel size (the hex disk of "
                                  f"radius (k - 1) // 2), not [kh, kw]",
                                  context={"field": "grid_kernel"})
        if self.max_seats < 0:
            raise ConfigError("ModelConfig.max_seats must be >= 0",
                              context={"field": "max_seats"})
        aux_specs(self.aux)                    # validates names / losses


__all__ = ["ModelConfig", "DEFAULT_BUILDER", "AuxSpec", "aux_specs", "AUX_LOSSES",
           "HLGAUSS_BINS", "GRID_GEOMETRIES"]
