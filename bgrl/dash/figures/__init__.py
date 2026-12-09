"""Figure builders: Python builds complete Plotly figure dicts; the page only
renders them.

  base       figure skeleton, the scale rule, run styles, finalize
  series     lines (fork prefix), dots + error bars, rolling median + band,
             threshold bands, episode tints
  lane       the event lane and vertical guides
  multiples  shared-x small multiples
  downsample LTTB
  caterpillar dot + CI per entrant, best first, tied block shaded (Pick)
  dotplot    latest anchor scores, rows = anchor x N, a dot per run (Strength)
"""

from bgrl.dash.figures.base import (HIGHLIGHT_MAX, RunStyle, ScaleMismatch, add, figure,
                                    finalize, run_styles)

__all__ = ["HIGHLIGHT_MAX", "RunStyle", "ScaleMismatch", "add", "figure", "finalize",
           "run_styles"]
