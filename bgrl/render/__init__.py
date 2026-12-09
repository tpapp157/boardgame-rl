"""bgrl.render -- SVG / raster rendering; depends on core only, never on play or
torch. PyMuPDF is imported lazily by raster.py only."""

from bgrl.render.output import Anchor, RenderOutput, ViewSpec
from bgrl.render.svg import Svg, canonical, text_width

__all__ = ["Anchor", "RenderOutput", "ViewSpec", "Svg", "canonical", "text_width"]
