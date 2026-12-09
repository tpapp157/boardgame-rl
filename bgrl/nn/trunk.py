"""The reference trunk: the default model (model.builder).

Built ONLY from the standard-module blocks of nn/builders.py and the heads of
nn/heads.py -- no custom layers. One token stream per input group (entity
sets, grids, a global token), joined by a bridge each block; any number of
streams.

  STREAMS  one token stream per 'entities:<set>' (tensors of the same set
           share the set's axis and are concatenated on features); one grid
           stream per 'grid:<name>' (B, H, W, C), H / W axis names or ints,
           tensors of one grid concatenated on features; one 'global' token
           (all 'global' tensors; a learned constant token if none).
  STEM     nn.Linear per stream, re-masked by its existence mask (grids:
           outer(H_mask, W_mask), AND the per-item 'cellmask:<grid>' bool
           (H, W) tensor when the schema has one -- off-board cells of a
           non-rectangular board then never become tokens: no conv input,
           no bridge key, no pool contribution).
  BLOCK    (cfg.blocks times, width dim, all residual)
           * per set: SetBlock; a square 'relation:<S>-><S>' tensor adds a
             RelationBias (one per relation tensor and block) as attn_mask
             (forces attention even with self_attention=False); else plain
             self-attention if cfg.self_attention, else a token-wise mlp;
           * per grid: GridBlock (nn.Conv2d kh x kw: cfg.grid_kernel[grid],
             else cfg.kernel x cfg.kernel; HexConv2d with the hex-disk taps
             when cfg.grid_geometry[grid] == 'hex');
           * INDEX_INTO, tensor (X, k) role 'index_into:<Y>': the set on
             axis X += Linear(gather(LN(set on axis Y), idx)); an entry
             -1 means 'none' (reads zeros). A tensor (H, W, k) on a GRID's
             dims instead makes every cell of that grid gather k rows of Y
             (cell <- the entity it belongs to: a scoring feature, a unit);
           * GRID_INDEX, tensor (X, k, 2) int role 'grid_index:<grid>': each
             row of the set on axis X gathers the k cells (row, col) of the
             grid (-1 = none; off-board / padded cells read zeros) -- an
             entity reads the cells it covers (a candidate placement, a
             route);
           * RECTANGULAR RELATION 'relation:<A>-><B>' (A != B): A queries B
             (CrossBlock, RelationBias(A, B) as attn_mask) and B queries A
             (transposed codes), both from the pre-update tokens;
           * global: mlp residual block;
           * BRIDGE: global queries all streams (one CrossBlock over their
             concatenation, grids flattened to H*W tokens); with >= 2
             streams each queries the OTHER streams; masked SUM pools of
             every stream's LayerNormed tokens added into global through one
             nn.Linear.
           PRE-LN: every branch reads a LayerNorm of
           the residual stream it reads and only ADDS to a residual stream;
           nothing multiplies a stream (that feeds back across blocks and
           overflows).
           BOUNDED WRITES: the set, cross, global, pool, index and gather
           branches end in a LayerNorm, and attention writes into a token set
           are centred (builders.SetBlock), so tokens stay distinct. The grid
           convs have no output norm.
  OUTPUT   final LayerNorm per stream, then nn.heads.Heads (policy heads read
           'global', a set or a grid per HeadSpec.source; a 'pair' head reads
           two sets 'A,B' and scores every (a, b) from both tokens, plus the
           'pair:<A>-><B>' tensors (axis_A, axis_B, F...) as per-pair
           features; one value head per stream on global, family per
           cfg.value_family). Pair tensors feed only the pair heads.
  PRIVILEGED BRANCH. NOT IMPLEMENTED IN RUNS: self-play logs and
           training batches hold no privileged tensors, so a run neither
           trains nor uses it. The branch itself works and is tested; it is
           the starting point for a privileged critic.
           role='privileged' tensors ((axis, ints...) token
           sets grouped by axis, or fixed-shape vectors) get their own stems
           and cfg.priv_blocks blocks. A critic token starts from
           Linear(global embedding) (+ the privileged vector stem + Linear of
           the privileged sets' sum pools), then per block: SetBlock per
           privileged set (critic as the always-valid key), CrossBlock
           critic -> all privileged tokens, mlp residual. Gradients of
           privileged losses may flow into the trunk (no detach), but no
           policy logit is computed from anything that reads a privileged
           tensor: logits are bit-identical under any change of the
           privileged inputs (T13). Outputs 'privileged_value_logits'
           {stream} (same families) and embeddings['privileged'] only when
           the batch carries the privileged view.
  TOKEN STREAMS  on request only (forward(token_streams=True), or the
           attribute emit_token_streams): every set / grid stream as it
           enters the first block, after the last block and after its final
           norm, for nn.metrics.TokenAccumulator (token collapse).
  AUX      cfg.aux AuxSpecs -> nn.ModuleDict 'aux' of AuxHeads on
           'global', a set, a grid or 'privileged'; outputs 'aux' {name}.

Batch: the collated dict of core.batching.collate (numpy or torch); entries
are moved to the parameters' device with torch.as_tensor.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor, nn

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.schema import ActionSchema, TensorSchema, TensorSpec
from bgrl.nn.builders import (CrossBlock, GridBlock, RelationBias, SetBlock, gather_rows,
                              grid_mask, masked, masked_pool, mlp)
from bgrl.nn.heads import AuxHead, Heads, value_heads
from bgrl.nn.model import BGRLModel, resolve_value_family, resolve_value_params
from bgrl.nn.model_config import ModelConfig, aux_specs

RELATION_BITS = 8
"""Relation codes are bit fields: a bool tensor is 1 relation, any integer
tensor up to 8 (RelationBias table 2**8 x heads, zero-initialised)."""

RESERVED_STREAMS = ("global", "privileged")


class _Stream:
    """Build-time description of one entity set or grid stream."""

    def __init__(self, name: str, axes: tuple):
        self.name, self.axes = name, axes
        self.tensors: list[TensorSpec] = []
        self.in_dim = 0


def _feat_dim(t: TensorSpec, skip: int) -> int:
    dims = t.shape[skip:]
    if any(isinstance(d, str) for d in dims):
        raise SchemaError(f"tensor {t.name!r} {t.shape}: the reference trunk takes "
                          f"{skip} leading axis dim(s) and int feature dims after them")
    return math.prod(int(d) for d in dims)


class _Parsed:
    def __init__(self) -> None:
        self.glob: list[TensorSpec] = []
        self.sets: dict[str, _Stream] = {}
        self.grids: dict[str, _Stream] = {}
        self.relations: list[tuple[str, str, str, int]] = []   # (tensor, A, B, bits)
        self.index: list[tuple[str, str, str, int]] = []       # (tensor, X set, Y set, k)
        self.priv_sets: dict[str, _Stream] = {}                # by axis
        self.priv_vec: list[TensorSpec] = []
        self.priv: list[str] = []
        self.pairs: list[tuple[str, str, str, int]] = []        # (tensor, A, B, feat dim)
        self.cellmasks: dict[str, str] = {}                     # grid -> tensor
        self.grid_index: list[tuple[str, str, str, int]] = []   # (tensor, X set, grid, k)
        self.cell_index: list[tuple[str, str, str, int]] = []   # (tensor, grid, Y set, k)
        self.ignored: list[str] = []


def _set_on_axis(p: _Parsed, axis: str, what: str) -> str:
    hits = [s for s, es in p.sets.items() if es.axes[0] == axis]
    if len(hits) != 1:
        raise SchemaError(f"{what}: needs exactly one entity set on axis {axis!r}, found "
                          f"{hits or 'none'}")
    return hits[0]


def _parse_schema(schema: TensorSchema) -> _Parsed:
    p = _Parsed()
    rel: list[TensorSpec] = []
    idx: list[TensorSpec] = []
    pair: list[TensorSpec] = []
    cmask: list[TensorSpec] = []
    gidx: list[TensorSpec] = []
    for t in schema.tensors:
        role = t.role
        if role is None:
            p.ignored.append(t.name)
        elif role == "privileged":
            p.priv.append(t.name)
            if not t.shape or not isinstance(t.shape[0], str):
                _feat_dim(t, 0)
                p.priv_vec.append(t)
            else:
                ps = p.priv_sets.setdefault(t.shape[0], _Stream(t.shape[0], (t.shape[0],)))
                ps.tensors.append(t)
                ps.in_dim += _feat_dim(t, 1)
        elif role == "global":
            if any(isinstance(d, str) for d in t.shape):
                raise SchemaError(f"global tensor {t.name!r} cannot have a ragged axis")
            p.glob.append(t)
        elif role.startswith("entities:"):
            name = role.split(":", 1)[1]
            if not t.shape or not isinstance(t.shape[0], str):
                raise SchemaError(f"entity tensor {t.name!r} {t.shape}: the first "
                                  f"dimension must be the set's ragged axis")
            es = p.sets.setdefault(name, _Stream(name, (t.shape[0],)))
            if t.shape[0] != es.axes[0]:
                raise SchemaError(f"entity set {name!r}: tensor {t.name!r} is on axis "
                                  f"{t.shape[0]!r}, the set is on {es.axes[0]!r}")
            es.tensors.append(t)
            es.in_dim += _feat_dim(t, 1)
        elif role.startswith("grid:"):
            name = role.split(":", 1)[1]
            if len(t.shape) < 2:
                raise SchemaError(f"grid tensor {t.name!r} {t.shape}: needs (H, W, ...)")
            gs = p.grids.setdefault(name, _Stream(name, tuple(t.shape[:2])))
            if tuple(t.shape[:2]) != gs.axes:
                raise SchemaError(f"grid {name!r}: tensor {t.name!r} has dims "
                                  f"{t.shape[:2]}, the grid has {gs.axes}")
            gs.tensors.append(t)
            gs.in_dim += _feat_dim(t, 2)
        elif role.startswith("relation:"):
            rel.append(t)
        elif role.startswith("index_into:"):
            idx.append(t)
        elif role.startswith("pair:"):
            pair.append(t)
        elif role.startswith("cellmask:"):
            cmask.append(t)
        elif role.startswith("grid_index:"):
            gidx.append(t)
        else:                                           # TensorSchema validates roles
            raise SchemaError(f"tensor {t.name!r}: unknown role {role!r}")
    names = list(p.sets) + list(p.grids)
    clash = sorted({n for n in names if names.count(n) > 1} | (set(names) & set(RESERVED_STREAMS)))
    if clash:
        raise SchemaError(f"stream names {clash} clash (sets and grids share one namespace; "
                          f"'global' / 'privileged' are reserved)")
    for t in rel:
        a, b = t.role.split(":", 1)[1].split("->")
        for s in (a, b):
            if s not in p.sets:
                raise SchemaError(f"relation tensor {t.name!r}: {s!r} is not an entity set "
                                  f"(sets: {sorted(p.sets)})")
        want = (p.sets[a].axes[0], p.sets[b].axes[0])
        if tuple(t.shape) != want:
            raise SchemaError(f"relation tensor {t.name!r} {t.shape}: expected {want}")
        if t.dtype not in ("bool",) and not str(t.dtype).startswith(("uint", "int")):
            raise SchemaError(f"relation tensor {t.name!r}: dtype {t.dtype} is not bool or "
                              f"integer bit codes")
        p.relations.append((t.name, a, b, 1 if t.dtype == "bool" else RELATION_BITS))
    for t in idx:
        y_axis = t.role.split(":", 1)[1]
        y = _set_on_axis(p, y_axis, f"index_into tensor {t.name!r} target")
        grid = next((g for g, gs in p.grids.items()
                     if len(t.shape) == 3 and tuple(t.shape[:2]) == gs.axes), None)
        if grid is not None:          # (H, W, k): every cell of the grid gathers k rows of Y
            p.cell_index.append((t.name, grid, y, _feat_dim(t, 2)))
            continue
        if not t.shape or not isinstance(t.shape[0], str):
            raise SchemaError(f"index_into tensor {t.name!r} {t.shape}: first dim must be "
                              f"the indexing set's axis, or the first two a grid's dims")
        x = _set_on_axis(p, t.shape[0], f"index_into tensor {t.name!r}")
        p.index.append((t.name, x, y, _feat_dim(t, 1)))
    for t in gidx:
        g = t.role.split(":", 1)[1]
        if g not in p.grids:
            raise SchemaError(f"grid_index tensor {t.name!r}: {g!r} is not a grid stream "
                              f"(grids: {sorted(p.grids)})")
        if len(t.shape) != 3 or not isinstance(t.shape[0], str) or t.shape[2] != 2 \
                or isinstance(t.shape[1], str):
            raise SchemaError(f"grid_index tensor {t.name!r} {t.shape}: expected (axis, k, 2) "
                              f"(row, col) pairs, -1 = none")
        x = _set_on_axis(p, t.shape[0], f"grid_index tensor {t.name!r}")
        p.grid_index.append((t.name, x, g, int(t.shape[1])))
    for t in pair:
        a, b = t.role.split(":", 1)[1].split("->")
        for s in (a, b):
            if s not in p.sets:
                raise SchemaError(f"pair tensor {t.name!r}: {s!r} is not an entity set "
                                  f"(sets: {sorted(p.sets)})")
        want = (p.sets[a].axes[0], p.sets[b].axes[0])
        if tuple(t.shape[:2]) != want:
            raise SchemaError(f"pair tensor {t.name!r} {t.shape}: expected {want} + int "
                              f"feature dims")
        p.pairs.append((t.name, a, b, _feat_dim(t, 2)))
    for t in cmask:
        g = t.role.split(":", 1)[1]
        if g not in p.grids:
            raise SchemaError(f"cellmask tensor {t.name!r}: {g!r} is not a grid stream "
                              f"(grids: {sorted(p.grids)})")
        if tuple(t.shape) != p.grids[g].axes:
            raise SchemaError(f"cellmask tensor {t.name!r} {t.shape}: expected exactly the "
                              f"grid's dims {p.grids[g].axes}")
        if g in p.cellmasks:
            raise SchemaError(f"grid {g!r} has two cellmask tensors "
                              f"({p.cellmasks[g]!r}, {t.name!r})")
        p.cellmasks[g] = t.name
    return p


def _check_heads(actions: ActionSchema, p: _Parsed) -> None:
    for h in actions.heads:
        src = h.source or "global"
        if h.kind == "grid":
            if src not in p.grids:
                raise SchemaError(f"grid head {h.name!r}: source {src!r} is not a grid "
                                  f"stream (grids: {sorted(p.grids)})")
            axes = tuple(d for d in h.shape if isinstance(d, str))
            if axes != p.grids[src].axes:
                grid_axes = p.grids[src].axes
                hint = ""
                if any(isinstance(d, int) for d in grid_axes):
                    hint = (f". A head shape names grid dims by AXIS NAME and every int in it "
                            f"is an extra output channel, so an int-sized grid dim cannot be "
                            f"spanned: declare that dim as a named axis (e.g. "
                            f"AxisSpec('col') with the tensor shaped ('row', 'col', F)) even "
                            f"if its size never changes")
                raise SchemaError(f"grid head {h.name!r} spans {axes}, its grid {src!r} is "
                                  f"on {grid_axes}{hint}")
        elif h.kind == "pair":
            sa, sb = src.split(",")
            for s in (sa, sb):
                if s not in p.sets:
                    raise SchemaError(f"pair head {h.name!r}: source {s!r} is not an entity "
                                      f"set (sets: {sorted(p.sets)})")
            want = (p.sets[sa].axes[0], p.sets[sb].axes[0])
            if tuple(h.shape[:2]) != want:
                raise SchemaError(f"pair head {h.name!r} spans {tuple(h.shape[:2])}, its sets "
                                  f"{sa!r} x {sb!r} are on {want}")
        elif h.kind == "pointer":
            if src not in p.sets:
                raise SchemaError(f"pointer head {h.name!r}: source {src!r} is not an "
                                  f"entity set (sets: {sorted(p.sets)})")
            if p.sets[src].axes[0] != h.shape[0]:
                raise SchemaError(f"pointer head {h.name!r} points over axis "
                                  f"{h.shape[0]!r}, but its source set {src!r} is on "
                                  f"axis {p.sets[src].axes[0]!r}")
        elif src != "global":
            raise SchemaError(f"{h.kind} head {h.name!r} reads 'global', not {src!r}")


def _bounded(branch: nn.Module, d: int) -> nn.Module:
    """A branch whose write to a residual stream ends in a LayerNorm."""
    return nn.Sequential(branch, nn.LayerNorm(d))


def _mean_square(x: Tensor, mask: Tensor | None = None) -> Tensor:
    """(B,) mean square of x (B, ..., d) over the live positions of mask
    (B, ...) and the features; NaN for an item without any."""
    ms = x.float().square().mean(dim=-1).reshape(x.shape[0], -1)
    if mask is None:
        return ms.mean(dim=1)
    w = mask.reshape(x.shape[0], -1)
    return torch.where(w, ms, 0.0).sum(dim=1) / w.sum(dim=1)


class ReferenceTrunk(BGRLModel):
    """Entity sets + grids + global token + bridge (+ privileged critic,
    aux heads); see the module docstring."""

    def __init__(self, schema: TensorSchema, actions: ActionSchema, streams: Iterable[Any],
                 cfg: ModelConfig):
        streams = tuple(streams)
        fam = resolve_value_family(streams, cfg)
        super().__init__(actions, streams, fam,
                         resolve_value_params(streams, fam, cfg, actions.max_seats))
        p = _parse_schema(schema)
        _check_heads(actions, p)
        d = cfg.dim
        self.cfg = cfg
        self.global_tensors = tuple(t.name for t in p.glob)
        self.set_names = tuple(p.sets)
        self.set_axes = {s: es.axes[0] for s, es in p.sets.items()}
        self.set_tensors = {s: tuple(t.name for t in es.tensors) for s, es in p.sets.items()}
        self.grid_names = tuple(p.grids)
        self.grid_axes = {g: gs.axes for g, gs in p.grids.items()}
        self.grid_tensors = {g: tuple(t.name for t in gs.tensors) for g, gs in p.grids.items()}
        self.relations = tuple(p.relations)
        self.square_rel = {s: tuple(r for r in p.relations if r[1] == s and r[2] == s)
                           for s in p.sets}
        self.rect_rel = tuple(r for r in p.relations if r[1] != r[2])
        self.index_into = tuple(p.index)
        self.grid_index = tuple(p.grid_index)
        self.cell_index = tuple(p.cell_index)
        # pair heads: their (A, B) feature tensors, concatenated on features
        self.pair_tensors = {h.name: tuple(t for t, a, b, _ in p.pairs
                                           if f"{a},{b}" == h.source)
                             for h in actions.heads if h.kind == "pair"}
        pair_dims = {h: sum(k for t, *_, k in p.pairs if t in ts)
                     for h, ts in self.pair_tensors.items()}
        self.privileged_tensors = tuple(p.priv)
        self.priv_set_axes = tuple(p.priv_sets)
        self.priv_set_tensors = {a: tuple(t.name for t in ps.tensors)
                                 for a, ps in p.priv_sets.items()}
        self.priv_vec_tensors = tuple(t.name for t in p.priv_vec)
        self.ignored_tensors = tuple(p.ignored)
        self.self_attention = cfg.self_attention
        self.self_attn_max = cfg.self_attn_max
        self.emit_embeddings = False
        self.emit_token_streams = False
        self._capture: dict[str, Any] | None = None                  # filled by encode()
        self.nhead = cfg.heads
        self.aux_specs = aux_specs(cfg.aux)
        names = self.set_names + self.grid_names            # token streams
        unknown = sorted(set(cfg.grid_kernel) - set(self.grid_names))
        if unknown:
            raise ConfigError(f"ModelConfig.grid_kernel names {unknown}, which are not grid "
                              f"streams (grids: {list(self.grid_names)})")
        self.grid_kernels = {g: cfg.grid_kernel.get(g, cfg.kernel) for g in self.grid_names}
        unknown = sorted(set(cfg.grid_geometry) - set(self.grid_names))
        if unknown:
            raise ConfigError(f"ModelConfig.grid_geometry names {unknown}, which are not grid "
                              f"streams (grids: {list(self.grid_names)})")
        self.grid_geometry = {g: cfg.grid_geometry.get(g, "square") for g in self.grid_names}
        self.grid_cellmask = dict(p.cellmasks)

        g_in = sum(_feat_dim(t, 0) for t in p.glob)
        stem: dict[str, nn.Module] = {}
        if g_in:
            stem["global"] = nn.Linear(g_in, d)
            self.global_const = None
        else:
            self.global_const = nn.Parameter(torch.randn(d) * 0.02)
        for s, es in list(p.sets.items()) + list(p.grids.items()):
            if es.in_dim < 1:
                raise SchemaError(f"stream {s!r} has no features")
            stem[s] = nn.Linear(es.in_dim, d)
        self.stem = nn.ModuleDict(stem)

        blocks = []
        for _ in range(cfg.blocks):
            b: dict[str, nn.Module] = {"glob": _bounded(mlp(d, d, hidden=4 * d, layers=2), d)}
            if self.set_names:
                b["sets"] = nn.ModuleDict({
                    s: (SetBlock(d, cfg.heads) if (cfg.self_attention or self.square_rel[s])
                        else _bounded(mlp(d, d, hidden=4 * d, layers=2), d))
                    for s in self.set_names})
            if any(self.square_rel.values()):
                b["rel"] = nn.ModuleDict({r[0]: RelationBias(r[3], cfg.heads)
                                          for s in self.set_names for r in self.square_rel[s]})
            if self.grid_names:
                b["grids"] = nn.ModuleDict({g: GridBlock(d, self.grid_kernels[g],
                                                         self.grid_geometry[g])
                                            for g in self.grid_names})
            if self.index_into:
                # pre-LN: the gathered rows are read through a LayerNorm
                b["index_norm"] = nn.ModuleDict({t: nn.LayerNorm(d)
                                                 for t, *_ in self.index_into})
                b["index"] = nn.ModuleDict({t: _bounded(nn.Linear(k * d, d), d)
                                            for t, _, _, k in self.index_into})
            gathers = self.grid_index + self.cell_index
            if gathers:
                # grid gathers: entity <- its cells, cell <- its entities
                b["gather_norm"] = nn.ModuleDict({t: nn.LayerNorm(d) for t, *_ in gathers})
                b["gather"] = nn.ModuleDict({t: _bounded(nn.Linear(k * d, d), d)
                                             for t, _, _, k in gathers})
            if self.rect_rel:
                b["rel_ab"] = nn.ModuleDict({r[0]: RelationBias(r[3], cfg.heads)
                                             for r in self.rect_rel})
                b["rel_ba"] = nn.ModuleDict({r[0]: RelationBias(r[3], cfg.heads)
                                             for r in self.rect_rel})
                b["cross_ab"] = nn.ModuleDict({r[0]: CrossBlock(d, cfg.heads)
                                               for r in self.rect_rel})
                b["cross_ba"] = nn.ModuleDict({r[0]: CrossBlock(d, cfg.heads)
                                               for r in self.rect_rel})
            if names:
                b["bridge_global"] = CrossBlock(d, cfg.heads, center=False)
                if len(names) >= 2:
                    b["bridge"] = nn.ModuleDict({s: CrossBlock(d, cfg.heads) for s in names})
                if cfg.sum_pool:
                    # pool LayerNormed tokens: the sum then grows with the
                    # token count only, never with the stream's magnitude
                    b["pool_norm"] = nn.ModuleDict({s: nn.LayerNorm(d) for s in names})
                    b["pool"] = _bounded(nn.Linear(len(names) * d, d), d)
            blocks.append(nn.ModuleDict(b))
        self.blocks = nn.ModuleList(blocks)
        self.out_norm = nn.ModuleDict({k: nn.LayerNorm(d) for k in ("global",) + names})
        self.readout = Heads(actions, self.streams, d, value_family=self.value_family,
                             layers=cfg.head_layers, value_params=self.value_params,
                             pair_dims=pair_dims)

        # privileged branch (NOT IMPLEMENTED IN RUNS, see the module
        # docstring): own stems + blocks + critic token
        if self.privileged_tensors:
            pstem: dict[str, nn.Module] = {}
            pv_in = sum(_feat_dim(t, 0) for t in p.priv_vec)
            if pv_in:
                pstem["vec"] = nn.Linear(pv_in, d)
            for a, ps in p.priv_sets.items():
                pstem[a] = nn.Linear(ps.in_dim, d)
            self.priv_stem = nn.ModuleDict(pstem)
            self.critic_in = nn.Linear(d, d)
            if p.priv_sets:
                self.priv_pool = nn.Linear(len(p.priv_sets) * d, d)
            pblocks = []
            for _ in range(cfg.priv_blocks):
                pb: dict[str, nn.Module] = {"ff": _bounded(mlp(d, d, hidden=4 * d, layers=2), d)}
                if p.priv_sets:
                    pb["sets"] = nn.ModuleDict({a: SetBlock(d, cfg.heads) for a in p.priv_sets})
                    pb["cross"] = CrossBlock(d, cfg.heads, center=False)
                pblocks.append(nn.ModuleDict(pb))
            self.priv_blocks = nn.ModuleList(pblocks)
            self.priv_norm = nn.LayerNorm(d)
            self.priv_value = value_heads(self.streams, d, self.value_family, cfg.head_layers,
                                          self.value_params)

        # aux heads: params under 'aux.<name>.'
        if self.aux_specs:
            avail = {"global", "privileged" if self.privileged_tensors else "global",
                     *names}
            for a in self.aux_specs:
                if a.source not in avail:
                    raise ConfigError(f"aux {a.name!r}: source {a.source!r} not in "
                                      f"{sorted(avail)}")
            self.aux = nn.ModuleDict({a.name: AuxHead(a, d) for a in self.aux_specs})
        else:
            self.aux = None

    # ------------------------------------------------------------------
    def _get(self, batch: Mapping[str, Any], key: str, dev: torch.device) -> Tensor:
        if key not in batch:
            raise SchemaError(f"reference trunk: batch lacks {key!r}")
        return torch.as_tensor(batch[key], device=dev)

    def _axis_mask(self, batch: Mapping[str, Any], d: Any, B: int | None,
                   dev: torch.device) -> Tensor:
        if isinstance(d, str):
            return self._get(batch, f"{d}_mask", dev).to(torch.bool)
        if B is None:
            raise SchemaError("reference trunk: a grid with int dims needs another tensor "
                              "to fix the batch size")
        return torch.ones(B, int(d), dtype=torch.bool, device=dev)

    def _features(self, batch: Mapping[str, Any], names: tuple[str, ...], lead: tuple,
                  dev: torch.device, dtype: torch.dtype, what: str) -> Tensor:
        parts = []
        for name in names:
            x = self._get(batch, name, dev)
            if tuple(x.shape[:len(lead)]) != lead:
                raise SchemaError(f"tensor {name!r} {tuple(x.shape)} does not match the "
                                  f"{what} mask {lead}")
            parts.append(x.to(dtype).reshape(*lead, -1))
        return torch.cat(parts, dim=-1)

    def _bias(self, rb: RelationBias, codes: Tensor, ma: Tensor, mb: Tensor) -> Tensor:
        # garbage in padded cells must not change anything (nor trip the range check)
        valid = ma[:, :, None] & mb[:, None, :]
        return rb(torch.where(valid, codes.long(), torch.zeros((), dtype=torch.long,
                                                                device=codes.device)))

    def encode(self, batch: Mapping[str, Any]) -> tuple[Tensor, dict[str, Tensor],
                                                       dict[str, Tensor]]:
        """Trunk only: (global (B, dim), {stream: tokens}, {stream: mask}) with
        sets (B, W, dim) / (B, W) and grids (B, H, W, dim) / (B, H, W)."""
        p = next(self.parameters())
        dev, dtype = p.device, p.dtype
        tokens: dict[str, Tensor] = {}
        masks: dict[str, Tensor] = {}
        B = None
        if self.global_tensors:
            B = int(torch.as_tensor(batch[self.global_tensors[0]]).shape[0]) \
                if self.global_tensors[0] in batch else None
        for s in self.set_names:
            mask = self._get(batch, f"{self.set_axes[s]}_mask", dev).to(torch.bool)
            B, W = mask.shape
            if (self.self_attention or self.square_rel[s]) and W > self.self_attn_max:
                raise ConfigError(f"entity set {s!r} is {W} wide in this batch, above "
                                  f"ModelConfig.self_attn_max={self.self_attn_max}; "
                                  f"raise it or set self_attention=False")
            x = masked(self._features(batch, self.set_tensors[s], (B, W), dev, dtype,
                                      self.set_axes[s]), mask)   # drops padding garbage
            tokens[s] = masked(self.stem[s](x), mask)
            masks[s] = mask
        for gname in self.grid_names:
            ha, wa = self.grid_axes[gname]
            hm = self._axis_mask(batch, ha, B, dev)
            B = hm.shape[0]
            mask = grid_mask(hm, self._axis_mask(batch, wa, B, dev))
            if gname in self.grid_cellmask:
                cm = self._get(batch, self.grid_cellmask[gname], dev).to(torch.bool)
                if tuple(cm.shape) != tuple(mask.shape):
                    raise SchemaError(f"cellmask {self.grid_cellmask[gname]!r} "
                                      f"{tuple(cm.shape)} does not match grid {gname!r} "
                                      f"{tuple(mask.shape)}")
                mask = mask & cm
            x = masked(self._features(batch, self.grid_tensors[gname], tuple(mask.shape), dev,
                                      dtype, f"grid {gname!r}"), mask)
            tokens[gname] = masked(self.stem[gname](x), mask)
            masks[gname] = mask
        if self.global_tensors:
            gx = [self._get(batch, n, dev) for n in self.global_tensors]
            B = gx[0].shape[0]
            g = self.stem["global"](torch.cat([x.to(dtype).reshape(B, -1) for x in gx], -1))
        else:
            if B is None:
                raise SchemaError("reference trunk: a schema with no global and no "
                                  "entity tensors has nothing to read")
            g = self.global_const.to(dtype)[None, :].expand(B, -1)
        codes = {t: self._get(batch, t, dev) for t, *_ in self.relations}
        idx = {t: self._get(batch, t, dev).long()
               for t, *_ in self.index_into + self.grid_index + self.cell_index}

        names = self.set_names + self.grid_names
        cap = self._capture
        if cap is not None:
            cap.update(input=dict(tokens), mask=dict(masks), blocks={})
        for i, blk in enumerate(self.blocks, 1):
            for s in self.set_names:
                rels = self.square_rel[s]
                if rels:
                    bias = sum(self._bias(blk["rel"][t], codes[t], masks[s], masks[s])
                               for t, *_ in rels)
                    tokens[s] = blk["sets"][s](tokens[s], masks[s], g, attn_mask=bias)
                elif self.self_attention:
                    tokens[s] = blk["sets"][s](tokens[s], masks[s], g)
                else:
                    tokens[s] = masked(tokens[s] + blk["sets"][s](tokens[s]), masks[s])
            for gname in self.grid_names:
                tokens[gname] = blk["grids"][gname](tokens[gname], masks[gname])
            for t, x, y, k in self.index_into:
                ii = idx[t].reshape(B, idx[t].shape[1], -1)
                ok = masks[x][:, :, None] & (ii >= 0)          # -1 = none
                gath = gather_rows(masked(blk["index_norm"][t](tokens[y]), masks[y]), ii, ok)
                tokens[x] = masked(tokens[x] + blk["index"][t](gath), masks[x])
            for t, x, gr, k in self.grid_index:                # entity X <- k cells of gr
                gt = masked(blk["gather_norm"][t](tokens[gr]), masks[gr])
                Hg, Wg = gt.shape[1], gt.shape[2]
                ij = idx[t]                                     # (B, X, k, 2)
                ok = masks[x][:, :, None] & (ij[..., 0] >= 0) & (ij[..., 1] >= 0) \
                    & (ij[..., 0] < Hg) & (ij[..., 1] < Wg)
                flat = ij[..., 0] * Wg + ij[..., 1]
                cell_ok = masks[gr].reshape(B, -1)
                ok = ok & torch.gather(cell_ok, 1, torch.where(ok, flat, 0).reshape(B, -1)
                                       ).reshape(ok.shape)      # off-board cells read nothing
                gath = gather_rows(gt.reshape(B, Hg * Wg, -1), flat, ok)
                tokens[x] = masked(tokens[x] + blk["gather"][t](gath), masks[x])
            for t, gr, y, k in self.cell_index:                # every cell of gr <- k rows of Y
                rows = masked(blk["gather_norm"][t](tokens[y]), masks[y])
                Hg, Wg = tokens[gr].shape[1], tokens[gr].shape[2]
                ii = idx[t].reshape(B, Hg * Wg, -1)
                ok = masks[gr].reshape(B, -1)[:, :, None] & (ii >= 0)
                gath = gather_rows(rows, ii, ok).reshape(B, Hg, Wg, -1)
                tokens[gr] = masked(tokens[gr] + blk["gather"][t](gath), masks[gr])
            if self.rect_rel:
                new = dict(tokens)
                for t, a, b_, _ in self.rect_rel:
                    ab = self._bias(blk["rel_ab"][t], codes[t], masks[a], masks[b_])
                    ba = self._bias(blk["rel_ba"][t], codes[t].transpose(1, 2),
                                    masks[b_], masks[a])
                    new[a] = blk["cross_ab"][t](new[a], masks[a], tokens[b_], masks[b_], g,
                                                attn_mask=ab)
                    new[b_] = blk["cross_ba"][t](new[b_], masks[b_], tokens[a], masks[a], g,
                                                 attn_mask=ba)
                tokens = new
            g = g + blk["glob"](g)
            if names:
                flat = {s: tokens[s].reshape(B, -1, tokens[s].shape[-1]) for s in names}
                fmask = {s: masks[s].reshape(B, -1) for s in names}
                ones = torch.ones(B, 1, dtype=torch.bool, device=g.device)
                g = blk["bridge_global"](g[:, None, :], ones, [flat[s] for s in names],
                                         [fmask[s] for s in names], g)[:, 0]
                if "bridge" in blk:
                    for s in names:
                        others = [o for o in names if o != s]
                        y = blk["bridge"][s](flat[s], fmask[s], [flat[o] for o in others],
                                             [fmask[o] for o in others], g)
                        tokens[s] = y.reshape(tokens[s].shape)
                    flat = {s: tokens[s].reshape(B, -1, tokens[s].shape[-1]) for s in names}
                if "pool" in blk:
                    pooled = torch.cat([masked_pool(blk["pool_norm"][s](flat[s]), fmask[s], "sum")
                                        for s in names], dim=-1)
                    g = g + blk["pool"](pooled)
            if cap is not None:
                cap["blocks"][str(i)] = self._block_stats(blk, g, tokens, masks)
        g = self.out_norm["global"](g)
        if cap is not None:
            cap["resid"] = dict(tokens)
        tokens = {s: masked(self.out_norm[s](tokens[s]), masks[s]) for s in names}
        if cap is not None:
            cap["out"] = dict(tokens)
        return g, tokens, masks

    def _block_stats(self, blk: nn.ModuleDict, g: Tensor, tokens: Mapping[str, Tensor],
                     masks: Mapping[str, Tensor]) -> dict[str, dict[str, Tensor]]:
        """{'global' | stream: {name: (B,)}} after one block; see forward()."""
        res = {"global": {"resid": _mean_square(g)}}
        for s in tokens:
            res[s] = {"resid": _mean_square(tokens[s], masks[s])}

        def put(s: str, kind: str, stats: Mapping[str, Tensor]) -> None:
            res[s].update({f"{kind}_{k}": v for k, v in stats.items()})
        for s in self.set_names:
            if isinstance(blk["sets"][s], SetBlock):
                put(s, "self", blk["sets"][s].attn_stats)
        if "bridge_global" in blk:
            put("global", "bridge", {"entropy": blk["bridge_global"].attn_stats["entropy"]})
        for s, m in (blk["bridge"].items() if "bridge" in blk else ()):
            put(s, "bridge", m.attn_stats)
        rel: dict[str, list[dict[str, Tensor]]] = {}
        for t, a, b, _ in self.rect_rel:
            rel.setdefault(a, []).append(blk["cross_ab"][t].attn_stats)
            rel.setdefault(b, []).append(blk["cross_ba"][t].attn_stats)
        for s, parts in rel.items():                  # several relations: their mean
            put(s, "relation", {k: torch.stack([p[k] for p in parts]).nanmean(dim=0)
                                for k in parts[0]})
        return res

    # ------------------------------------------------------------------
    def has_privileged(self, batch: Mapping[str, Any]) -> bool:
        """True when the batch carries the privileged view (all privileged
        tensors); a partial set is a SchemaError."""
        if not self.privileged_tensors:
            return False
        have = [n for n in self.privileged_tensors if n in batch]
        if have and len(have) != len(self.privileged_tensors):
            missing = sorted(set(self.privileged_tensors) - set(have))
            raise SchemaError(f"batch carries only part of the privileged view "
                              f"(missing {missing})")
        return bool(have)

    def critic(self, batch: Mapping[str, Any], g: Tensor) -> Tensor:
        """The privileged critic token (B, dim) from the privileged tensors and
        the policy global embedding g. Nothing here feeds a policy head."""
        dev, dtype = g.device, g.dtype
        B = g.shape[0]
        c = self.critic_in(g)
        if "vec" in self.priv_stem:
            xs = [self._get(batch, n, dev).to(dtype).reshape(B, -1)
                  for n in self.priv_vec_tensors]
            c = c + self.priv_stem["vec"](torch.cat(xs, dim=-1))
        toks, ms = {}, {}
        for a in self.priv_set_axes:
            m = self._get(batch, f"{a}_mask", dev).to(torch.bool)
            x = masked(self._features(batch, self.priv_set_tensors[a], tuple(m.shape), dev,
                                      dtype, a), m)
            toks[a], ms[a] = masked(self.priv_stem[a](x), m), m
        if toks:
            c = c + self.priv_pool(torch.cat([masked_pool(toks[a], ms[a], "sum")
                                              for a in self.priv_set_axes], dim=-1))
        ones = torch.ones(B, 1, dtype=torch.bool, device=dev)
        for pb in self.priv_blocks:
            if toks:
                for a in self.priv_set_axes:
                    toks[a] = pb["sets"][a](toks[a], ms[a], c)
                c = pb["cross"](c[:, None, :], ones, [toks[a] for a in self.priv_set_axes],
                                [ms[a] for a in self.priv_set_axes], c)[:, 0]
            c = c + pb["ff"](c)
        return self.priv_norm(c)

    def forward(self, batch: Mapping[str, Any], *, embeddings: bool | None = None,
                token_streams: bool | None = None) -> dict[str, Any]:
        """Raw outputs per the model contract. embeddings: also return
        {'embeddings': {'global': (B, dim), stream: tokens[, 'privileged':
        (B, dim)]}} (default: self.emit_embeddings). With the privileged
        view in the batch: 'privileged_value_logits' {stream}. With aux
        heads: 'aux' {name: pred} (privileged-sourced ones only when the
        privileged view is present).
        token_streams: also return {'token_streams': {stream: {'input',
        'resid', 'out', 'mask'}}}: the tokens entering the first block, after
        the last block, and after the final norm, with their live mask
        (default: self.emit_token_streams), and {'trunk_stats': {block '1'..:
        {'global' | stream: {name: (B,)}}}}, NaN where an item has nothing to
        measure:
          resid                     mean square of the stream after the block
          <kind>_entropy, <kind>_query_diff   builders.attention_stats of the
                                    tokens as queries; kind 'self', 'bridge'
                                    (to the other streams) or 'relation'
        Both keys are missing when a subclass's encode() does not fill
        self._capture."""
        want = self.emit_token_streams if token_streams is None else token_streams
        cap: dict[str, Any] | None = {} if want else None
        self._capture = cap
        probed = [m for m in self.blocks.modules()
                  if isinstance(m, (SetBlock, CrossBlock))] if want else []
        for m in probed:
            m.probe = True
        try:
            g, tokens, masks = self.encode(batch)
        finally:
            self._capture = None
            for m in probed:
                m.probe, m.attn_stats = False, None
        pf = {}
        for h, names in self.pair_tensors.items():
            if names:
                ma, mb = (masks[s] for s in self.readout.policy[h].sources)
                pf[h] = self._features(batch, names, (g.shape[0], ma.shape[1], mb.shape[1]),
                                       g.device, g.dtype, f"pair head {h!r}")
        out = self.readout({"global": g, **tokens}, masks, pair_features=pf)
        emb: dict[str, Tensor] = {"global": g, **tokens}
        if self.has_privileged(batch):
            c = self.critic(batch, g)
            emb["privileged"] = c
            out["privileged_value_logits"] = {s: self.priv_value[s](c) for s in self.streams}
        if self.aux is not None:
            out["aux"] = {a.name: self.aux[a.name](emb[a.source], masks.get(a.source))
                          for a in self.aux_specs if a.source in emb}
        if self.emit_embeddings if embeddings is None else embeddings:
            out["embeddings"] = emb
        if cap and "out" in cap:
            out["token_streams"] = {s: {k: cap[k][s] for k in ("input", "resid", "out", "mask")}
                                    for s in cap["out"]}
            out["trunk_stats"] = cap["blocks"]
        return out


def build_reference_model(schema: TensorSchema, actions: ActionSchema,
                          streams: Iterable[Any], cfg: ModelConfig | None = None
                          ) -> ReferenceTrunk:
    """The default ModelConfig.builder. Use nn.model.build_model (or
    build_for_game) to get the checkpoint metadata stamped as well."""
    return ReferenceTrunk(schema, actions, streams, ModelConfig() if cfg is None else cfg)


__all__ = ["ReferenceTrunk", "build_reference_model", "RELATION_BITS"]
