"""Render value types.

Plain frozen dataclasses with to_json/from_json. render never imports play:
the viewer in a ViewSpec is a plain dict {kind, seats}.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

FORMATS = ("svg", "png")
CHROMES = ("board", "full")


def _r(v: float) -> float:
    return round(float(v), 2)


@dataclass(frozen=True)
class Anchor:
    """Geometry of one clickable / overlay-able object, frame coordinates.
    bbox = (x, y, w, h); path = outline (SVG path data) used for drawing
    highlights; hit_path = the hit area when it is not the bbox."""
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    path: str | None = None
    hit_path: str | None = None
    z: int = 0

    @classmethod
    def from_bbox(cls, x: float, y: float, w: float, h: float, *, path: str | None = None,
                  hit_path: str | None = None, z: int = 0) -> Anchor:
        return cls(bbox=(_r(x), _r(y), _r(w), _r(h)), center=(_r(x + w / 2), _r(y + h / 2)),
                   path=path, hit_path=hit_path, z=int(z))

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"bbox": list(self.bbox), "center": list(self.center), "z": self.z}
        if self.path is not None:
            d["path"] = self.path
        if self.hit_path is not None:
            d["hit_path"] = self.hit_path
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Anchor:
        return cls(bbox=tuple(float(v) for v in d["bbox"]),
                   center=tuple(float(v) for v in d["center"]),
                   path=d.get("path"), hit_path=d.get("hit_path"), z=int(d.get("z", 0)))


@dataclass(frozen=True)
class ViewSpec:
    """How a principal looks at the board. viewer = {'kind': 'seat' |
    'spectator' | 'host', 'seats': [..]} (a plain dict, never a play type),
    plus optional 'acting': the held seat whose legal moves the principal
    is choosing in a simultaneous round, so a multi-seat viewer's
    clickable private zone is drawn for that seat."""
    viewer: dict = field(default_factory=lambda: {"kind": "spectator", "seats": []})
    reveal: bool = False
    orientation: str | None = None
    box: tuple[int, int] | None = None
    chrome: str = "board"
    options: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chrome not in CHROMES:
            raise ValueError(f"ViewSpec.chrome must be one of {CHROMES}, got {self.chrome!r}")
        if not isinstance(self.viewer, dict) or "kind" not in self.viewer:
            raise ValueError(f"ViewSpec.viewer must be a dict with 'kind', got {self.viewer!r}")

    @property
    def seats(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.viewer.get("seats", ()))

    @property
    def acting(self) -> int | None:
        a = self.viewer.get("acting")
        return None if a is None else int(a)

    def to_json(self) -> dict[str, Any]:
        viewer: dict[str, Any] = {"kind": self.viewer["kind"], "seats": list(self.seats)}
        if self.acting is not None:
            viewer["acting"] = self.acting
        return {"viewer": viewer,
                "reveal": bool(self.reveal), "orientation": self.orientation,
                "box": list(self.box) if self.box else None, "chrome": self.chrome,
                "options": dict(self.options)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> ViewSpec:
        box = d.get("box")
        return cls(viewer=dict(d.get("viewer") or {"kind": "spectator", "seats": []}),
                   reveal=bool(d.get("reveal", False)), orientation=d.get("orientation"),
                   box=tuple(int(v) for v in box) if box else None,
                   chrome=d.get("chrome", "board"), options=dict(d.get("options") or {}))

    def key(self) -> str:
        """Stable hash (render cache key)."""
        s = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(s.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class RenderOutput:
    format: str
    data: str | bytes
    width: int
    height: int
    anchors: dict[str, Anchor] = field(default_factory=dict)
    native_overlays: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.format not in FORMATS:
            raise ValueError(f"RenderOutput.format must be one of {FORMATS}")
        if self.format == "svg" and not isinstance(self.data, str):
            raise ValueError("svg RenderOutput needs str data")
        if self.format == "png" and not isinstance(self.data, (bytes, bytearray)):
            raise ValueError("png RenderOutput needs bytes data")

    def to_json(self) -> dict[str, Any]:
        data = self.data if self.format == "svg" else base64.b64encode(self.data).decode()
        return {"format": self.format, "data": data, "width": int(self.width),
                "height": int(self.height),
                "anchors": {k: a.to_json() for k, a in sorted(self.anchors.items())},
                "native_overlays": list(self.native_overlays)}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> RenderOutput:
        data = d["data"] if d["format"] == "svg" else base64.b64decode(d["data"])
        return cls(format=d["format"], data=data, width=int(d["width"]),
                   height=int(d["height"]),
                   anchors={k: Anchor.from_json(a) for k, a in d.get("anchors", {}).items()},
                   native_overlays=tuple(d.get("native_overlays", ())))


__all__ = ["Anchor", "ViewSpec", "RenderOutput", "FORMATS", "CHROMES"]
