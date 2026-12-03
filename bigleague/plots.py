"""Matplotlib renderers: strike zone, hot zones, movement, spray chart, park.

Every renderer:
  1. Selects only the columns it needs (huge perf win on Statcast frames).
  2. Validates non-empty input, before any figure exists.
  3. Returns the image as bytes (PNG by default; `fmt="svg"` or `"pdf"` for
     vector output, `dpi=` for raster resolution), or, given `ax=`, draws on
     the caller's matplotlib Axes and returns it, so plots can be combined
     into one figure or restyled.
  4. Calls `gc.collect()` in a `finally` block after rendering a figure it
     created — mandatory. A figure is a web of reference cycles that holds a
     C-side bitmap, so without the collection each render's memory lingers
     until the cyclic GC happens to run. A caller-owned `ax` is left alone.

matplotlib and numpy are imported on the first render, not at
`import bigleague`: together they cost about 40 MB of resident memory, which a
process that never plots (lookups, standings, leaderboards) shouldn't pay.
Figures are built directly on `matplotlib.figure.Figure` rather than through
pyplot, so there is no global figure registry to leak from and no backend to
select: saving uses matplotlib's own renderers, and the caller's backend is
left alone.
"""

from __future__ import annotations

import gc
import warnings
from collections.abc import Callable
from io import BytesIO
from typing import TYPE_CHECKING, Any, Literal, overload

import polars as pl

from bigleague.stadiums import LEGACY_TEAM_CODES, STADIUM_DATA, STADIUM_TO_TEAM_CODE
from bigleague.stats import (
    PITCH_OUTCOMES,
    ZoneMetric,
    pitch_outcome_expr,
    zone_summary,
)

if TYPE_CHECKING:  # annotations only; the real imports happen at first render
    import matplotlib.axes
    import matplotlib.figure
    import matplotlib.patches

ImageFormat = Literal["png", "svg", "pdf"]
_FORMATS: frozenset[str] = frozenset({"png", "svg", "pdf"})
_DEFAULT_DPI = 150

_PITCH_COLORS: dict[str, str] = {
    "FF": "red",
    "SL": "blue",
    "CH": "green",
    "CU": "purple",
    "SI": "orange",
    "FC": "pink",
    "FS": "brown",
    "KC": "teal",
    "ST": "magenta",
    "SV": "olive",
}
_DEFAULT_PITCH_COLOR = "gray"

_OUTCOME_COLORS: dict[str, str] = {
    "Ball": "#4c78a8",
    "Called strike": "#e45756",
    "Whiff": "#b279a2",
    "Foul": "#f2a541",
    "In play": "#54a24b",
    "HBP": "#222222",
    "Other": "lightgray",
}

# Colors for `colorby` columns other than pitch_type / outcome: matplotlib's
# tab10, cycled.
_CYCLE_COLORS: tuple[str, ...] = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
)  # fmt: skip

# Strike zone outline — feet from plate center.
_ZONE_X_MIN, _ZONE_X_MAX = -0.83, 0.83
_ZONE_Z_MIN, _ZONE_Z_MAX = 1.5, 3.5


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _save(fig: matplotlib.figure.Figure, fmt: str, dpi: int | None) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format=fmt, bbox_inches="tight", dpi=dpi or _DEFAULT_DPI)
    return buf.getvalue()


def _new_fig(
    figsize: tuple[float, float],
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """A figure with one axes, built without pyplot (and imported on demand)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize)
    return fig, fig.add_subplot()


def _check_output(fmt: str, dpi: int | None) -> None:
    if fmt not in _FORMATS:
        raise ValueError(f"fmt must be one of {sorted(_FORMATS)}, got {fmt!r}")
    if dpi is not None and dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi!r}")


def _render(
    draw: Callable[[matplotlib.axes.Axes], None],
    *,
    figsize: tuple[float, float],
    fmt: str,
    dpi: int | None,
    ax: matplotlib.axes.Axes | None,
) -> Any:
    """Run `draw` on the caller's axes, or on a fresh figure saved to bytes."""
    _check_output(fmt, dpi)
    if ax is not None:
        draw(ax)
        return ax
    fig, own = _new_fig(figsize)
    try:
        draw(own)
        return _save(fig, fmt, dpi)
    finally:
        del fig, own
        gc.collect()  # load-bearing: see the module docstring


def _set_title(ax: matplotlib.axes.Axes, title: str, **kwargs: Any) -> None:
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", **kwargs)


def _draw_strike_zone(ax: matplotlib.axes.Axes) -> None:
    """Outer rectangle + 3x3 grid lines for the official MLB strike zone."""
    import matplotlib.patches as mpatches

    rect = mpatches.Rectangle(
        (_ZONE_X_MIN, _ZONE_Z_MIN),
        width=_ZONE_X_MAX - _ZONE_X_MIN,
        height=_ZONE_Z_MAX - _ZONE_Z_MIN,
        linewidth=2,
        edgecolor="black",
        facecolor="none",
        zorder=3,
    )
    ax.add_patch(rect)
    third_w = (_ZONE_X_MAX - _ZONE_X_MIN) / 3
    third_h = (_ZONE_Z_MAX - _ZONE_Z_MIN) / 3
    for i in (1, 2):
        ax.plot(
            [_ZONE_X_MIN + i * third_w, _ZONE_X_MIN + i * third_w],
            [_ZONE_Z_MIN, _ZONE_Z_MAX],
            color="black",
            lw=0.8,
            zorder=3,
        )
        ax.plot(
            [_ZONE_X_MIN, _ZONE_X_MAX],
            [_ZONE_Z_MIN + i * third_h, _ZONE_Z_MIN + i * third_h],
            color="black",
            lw=0.8,
            zorder=3,
        )


def _color_groups(data: pl.DataFrame, colorby: str) -> list[tuple[str, str, pl.DataFrame]]:
    """Split `data` into (label, color, rows) groups for a scatter legend.

    pitch_type uses the fixed pitch palette (unknown codes gray), outcome
    uses the outcome palette in `PITCH_OUTCOMES` order, and any other column
    cycles through tab10 in order of first appearance.
    """
    if colorby not in data.columns:
        return [("", _DEFAULT_PITCH_COLOR, data)]
    groups = [
        (str(key if key is not None else ""), group)
        for (key,), group in data.group_by(colorby, maintain_order=True)
    ]
    if colorby == "outcome":
        order = {label: i for i, label in enumerate((*PITCH_OUTCOMES, "Other"))}
        groups.sort(key=lambda g: order.get(g[0], len(order)))
        return [(k, _OUTCOME_COLORS.get(k, "lightgray"), g) for k, g in groups]
    if colorby == "pitch_type":
        return [(k, _PITCH_COLORS.get(k, _DEFAULT_PITCH_COLOR), g) for k, g in groups]
    return [(k, _CYCLE_COLORS[i % len(_CYCLE_COLORS)], g) for i, (k, g) in enumerate(groups)]


# ---------------------------------------------------------------------------
# Strike zone family
# ---------------------------------------------------------------------------


@overload
def strike_zone(
    df: pl.DataFrame,
    title: str = "",
    colorby: str = "pitch_type",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: None = None,
) -> bytes: ...
@overload
def strike_zone(
    df: pl.DataFrame,
    title: str = "",
    colorby: str = "pitch_type",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes,
) -> matplotlib.axes.Axes: ...
def strike_zone(
    df: pl.DataFrame,
    title: str = "",
    colorby: str = "pitch_type",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> bytes | matplotlib.axes.Axes:
    """Pitch-location scatter with the MLB strike zone overlay (catcher's view).

    `colorby` picks the marker color:

    - "pitch_type" (default): one color per pitch type
    - "outcome": what happened on the pitch (ball, called strike, whiff,
      foul, in play, HBP), from the `description` column
    - any other column (e.g. "stand", "p_throws", "balls"): one color per value

    Returns image bytes (`fmt` "png", "svg" or "pdf"), or draws on `ax` and
    returns it.
    """
    data = df
    if colorby == "outcome":
        if "description" not in df.columns:
            raise ValueError("colorby='outcome' needs a 'description' column.")
        data = df.with_columns(pitch_outcome_expr().alias("outcome"))
    needed = data.select([c for c in ("plate_x", "plate_z", colorby) if c in data.columns])
    needed = needed.drop_nulls(subset=["plate_x", "plate_z"])
    if colorby in needed.columns:
        needed = needed.drop_nulls(subset=[colorby])
    if needed.is_empty():
        raise ValueError(f"No plottable pitches after filtering on {colorby!r}.")

    def draw(ax: matplotlib.axes.Axes) -> None:
        # One scatter artist per color group, not per pitch — league-wide
        # frames would otherwise create tens of thousands of artists.
        for label, color, group in _color_groups(needed, colorby):
            ax.scatter(
                group["plate_x"].to_numpy(),
                group["plate_z"].to_numpy(),
                c=color,
                label=label,
                alpha=0.6,
                s=40,
                edgecolors="black",
                linewidths=0.3,
                zorder=2,
            )
        _draw_strike_zone(ax)

        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(0.0, 5.0)
        ax.set_aspect("equal")
        ax.set_xlabel("Horizontal Location (ft, catcher's view)")
        ax.set_ylabel("Vertical Location (ft)")
        _set_title(ax, title)
        # With no colorby column there is one unlabeled group; a legend call
        # would only warn "No artists with labels".
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)

    return _render(draw, figsize=(8, 8), fmt=fmt, dpi=dpi, ax=ax)


def batter_zone(df: pl.DataFrame, title: str = "", **kwargs: Any) -> Any:
    """Deprecated: identical to `strike_zone(df, title)`. Use that instead."""
    warnings.warn(
        "batter_zone is deprecated and will be removed in a future release; "
        "it is identical to strike_zone(df, title).",
        DeprecationWarning,
        stacklevel=2,
    )
    return strike_zone(df, title, **kwargs)


def matchup_zone(df: pl.DataFrame, title: str = "", **kwargs: Any) -> Any:
    """Deprecated: identical to `strike_zone(df, title)`. Use that instead.

    For a pitcher-vs-batter view, filter the frame to the matchup first, and
    consider `colorby="outcome"`.
    """
    warnings.warn(
        "matchup_zone is deprecated and will be removed in a future release; "
        "it is identical to strike_zone(df, title).",
        DeprecationWarning,
        stacklevel=2,
    )
    return strike_zone(df, title, **kwargs)


# ---------------------------------------------------------------------------
# Hot zones (3x3 grid of a per-zone metric)
# ---------------------------------------------------------------------------

# Per metric: colorbar label, (vmin, vcenter, vmax) for the diverging map,
# whether values print as percentages, and the noun for the sample.
_ZONE_STYLE: dict[str, tuple[str, tuple[float, float, float], bool, str]] = {
    "avg": ("Batting Average", (0.100, 0.250, 0.400), False, "at-bats"),
    "woba": ("wOBA", (0.200, 0.320, 0.450), False, "plate appearances"),
    "xwoba": ("xwOBA", (0.200, 0.320, 0.450), False, "plate appearances"),
    "swing": ("Swing Rate", (0.40, 0.65, 0.90), True, "pitches"),
    "whiff": ("Whiff Rate", (0.05, 0.20, 0.40), True, "swings"),
}


@overload
def hot_zones(
    df: pl.DataFrame,
    title: str = "",
    metric: ZoneMetric = "avg",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: None = None,
) -> bytes: ...
@overload
def hot_zones(
    df: pl.DataFrame,
    title: str = "",
    metric: ZoneMetric = "avg",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes,
) -> matplotlib.axes.Axes: ...
def hot_zones(
    df: pl.DataFrame,
    title: str = "",
    metric: ZoneMetric = "avg",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> bytes | matplotlib.axes.Axes:
    """Render a 3x3 heatmap of a per-zone metric over Statcast zones 1..9.

    `metric` is one of "avg" (batting average, the default), "woba",
    "xwoba", "swing" (swing rate) or "whiff" (whiffs per swing); see
    `stats.zone_summary`. Zones with no sample are drawn gray with a dash.

    Catcher's-POV layout: zones 1-3 top, 4-6 middle, 7-9 bottom.
    """
    if metric not in _ZONE_STYLE:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {', '.join(_ZONE_STYLE)}.")
    label, (vmin, vcenter, vmax), as_pct, noun = _ZONE_STYLE[metric]
    summary = zone_summary(df, metric)
    # Check sample sizes, not the values: an 0-for-everything cold slump has
    # all-zero averages but real at-bats and should still render.
    if not any(n for _v, n in summary.values()):
        raise ValueError(f"No {noun} recorded in the strike zone for this dataset.")

    def fmt_value(v: float) -> str:
        return f"{v:.0%}" if as_pct else f"{v:.3f}".replace("0.", ".", 1)

    def draw(ax: matplotlib.axes.Axes) -> None:
        import matplotlib.colors as mcolors
        import numpy as np

        values = np.ma.masked_invalid(
            np.array(
                [
                    [v if n else np.nan for v, n in (summary[z] for z in row)]
                    for row in ((1, 2, 3), (4, 5, 6), (7, 8, 9))
                ],
                dtype=float,
            )
        )
        from matplotlib import colormaps

        cmap = colormaps["RdYlBu_r"].with_extremes(bad="lightgray")
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        im = ax.imshow(values, cmap=cmap, norm=norm, interpolation="nearest")

        hot = vcenter + 0.6 * (vmax - vcenter)
        cold = vcenter - 0.6 * (vcenter - vmin)
        for i, row in enumerate(((1, 2, 3), (4, 5, 6), (7, 8, 9))):
            for j, zone in enumerate(row):
                val, n = summary[zone]
                text = fmt_value(val) if n else "—"
                color = "white" if n and (val > hot or val < cold) else "black"
                ax.text(
                    j, i, text, ha="center", va="center", color=color,
                    fontsize=14, fontweight="bold",
                )  # fmt: skip

        _set_title(ax, title, pad=20)
        ax.set_xticks([])
        ax.set_yticks([])
        for i in range(4):
            ax.axhline(i - 0.5, color="black", lw=2)
            ax.axvline(i - 0.5, color="black", lw=2)

        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8, pad=0.05)
        cbar.ax.set_ylabel(label, rotation=-90, va="bottom")
        if as_pct:
            from matplotlib.ticker import PercentFormatter

            cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    return _render(draw, figsize=(6, 6), fmt=fmt, dpi=dpi, ax=ax)


# ---------------------------------------------------------------------------
# Pitch movement
# ---------------------------------------------------------------------------


@overload
def movement_chart(
    df: pl.DataFrame,
    title: str = "",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: None = None,
) -> bytes: ...
@overload
def movement_chart(
    df: pl.DataFrame,
    title: str = "",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes,
) -> matplotlib.axes.Axes: ...
def movement_chart(
    df: pl.DataFrame,
    title: str = "",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> bytes | matplotlib.axes.Axes:
    """Pitch movement: horizontal vs. induced vertical break, by pitch type.

    Takes a pitch-level Statcast frame (`statcast_pitcher`, `statcast_game`,
    ...) and plots each pitch's `pfx_x` / `pfx_z` in inches from the
    catcher's view: positive x breaks toward the first-base side, positive
    y rises relative to a spinless pitch. A large marker shows each pitch
    type's average, and the legend gives its count and average velocity.
    """
    cols = [c for c in ("pfx_x", "pfx_z", "pitch_type", "release_speed") if c in df.columns]
    if "pfx_x" not in cols or "pfx_z" not in cols:
        raise ValueError("movement_chart needs 'pfx_x' and 'pfx_z' columns.")
    data = (
        df.select(cols)
        .drop_nulls(subset=["pfx_x", "pfx_z"])
        .with_columns(
            (pl.col("pfx_x").cast(pl.Float64) * 12).alias("hb"),
            (pl.col("pfx_z").cast(pl.Float64) * 12).alias("ivb"),
        )
    )
    if "pitch_type" in data.columns:
        data = data.drop_nulls(subset=["pitch_type"])
    if data.is_empty():
        raise ValueError("No pitches with movement data to plot.")

    # Largest group first, so the legend reads like an arsenal by usage.
    groups = sorted(_color_groups(data, "pitch_type"), key=lambda g: -g[2].height)
    reach = max(25.0, float(data.select(pl.col("hb", "ivb").abs().max()).max_horizontal()[0]) + 2)

    def draw(ax: matplotlib.axes.Axes) -> None:
        ax.axhline(0, color="#888888", lw=0.8, zorder=1)
        ax.axvline(0, color="#888888", lw=0.8, zorder=1)
        for label, color, group in groups:
            n = group.height
            velo = ""
            if "release_speed" in group.columns:
                mph = group["release_speed"].cast(pl.Float64).mean()
                if isinstance(mph, float):
                    velo = f" {mph:.1f} mph"
            ax.scatter(
                group["hb"].to_numpy(),
                group["ivb"].to_numpy(),
                c=color,
                alpha=0.35,
                s=18,
                linewidths=0,
                zorder=2,
            )
            ax.scatter(
                [group["hb"].mean()],
                [group["ivb"].mean()],
                c=color,
                s=180,
                edgecolors="black",
                linewidths=1.2,
                zorder=3,
                label=f"{label or '?'}{velo} (n={n})",
            )
        ax.set_xlim(-reach, reach)
        ax.set_ylim(-reach, reach)
        ax.set_aspect("equal")
        ax.grid(True, color="#dddddd", lw=0.5, zorder=0)
        ax.set_xlabel("Horizontal Break (in, catcher's view)")
        ax.set_ylabel("Induced Vertical Break (in)")
        _set_title(ax, title)
        # With no colorby column there is one unlabeled group; a legend call
        # would only warn "No artists with labels".
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)

    return _render(draw, figsize=(8, 8), fmt=fmt, dpi=dpi, ax=ax)


# ---------------------------------------------------------------------------
# Stadium drawing (also used by spray_chart)
# ---------------------------------------------------------------------------

# Palette for the park diagram.
_STANDS = "#b5b5b5"
_FOUL_GROUND = "#4a7a4a"
_FAIR_GRASS = "darkgreen"
_WALL = "#222222"
_WARNING_TRACK = "sienna"
_DIRT = "#d2b48c"


def _draw_stadium(ax: matplotlib.axes.Axes, stadium_key: str, label: bool = True) -> None:
    """Draw a ballpark from its real outline, in Savant's hc_x / hc_y grid.

    The axes use that grid directly (y grows toward home plate, so the y axis
    is inverted), which is what lets batted balls be scattered on it as they
    come from Statcast. An unknown key draws the generic park.
    """
    from bigleague import stadium_paths

    key = stadium_key if stadium_key in stadium_paths.known_parks() else "generic"
    seg = stadium_paths.paths(key)

    ax.set_facecolor("lightgray")
    if "outfield_inner" in seg:
        _draw_real_park(ax, key, seg, label)
    else:
        _draw_generic_park(ax, seg)

    outer_x, outer_y = seg["outfield_outer"]
    pad = 5.0
    ax.set_xlim(min(outer_x) - pad, max(outer_x) + pad)
    ax.set_ylim(max(outer_y) + pad, min(outer_y) - pad)  # y grows toward home plate
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _add_poly(
    ax: matplotlib.axes.Axes, path: tuple[list[float], list[float]], **kwargs: Any
) -> matplotlib.patches.Polygon:
    import matplotlib.patches as mpatches

    patch = mpatches.Polygon(list(zip(*path, strict=True)), closed=True, **kwargs)
    ax.add_patch(patch)
    return patch


def _draw_real_park(
    ax: matplotlib.axes.Axes,
    key: str,
    seg: dict[str, tuple[list[float], list[float]]],
    label: bool,
) -> None:
    """One of the 30 parks: stands, wall, foul and fair ground, dirt and grass."""
    import matplotlib.patches as mpatches

    _add_poly(
        ax, seg["outfield_outer"], facecolor=_STANDS, edgecolor="#777777", linewidth=0.8, zorder=0
    )

    # The foul-line path is a loop that starts and ends at home plate, out to
    # each pole and back; the poles are its leftmost and rightmost points.
    foul_pts = list(zip(*seg["foul_lines"], strict=True))
    home_x, home_y = max(foul_pts, key=lambda pt: pt[1])
    lx, ly = min(foul_pts)
    rx, ry = max(foul_pts)

    # Everything inside the wall, foul ground included, then the fair-territory
    # wedge (home plate through each foul pole, extended) over it in a brighter
    # green, so foul ground reads as foul ground.
    reach = 10.0
    wedge = mpatches.Polygon(
        [
            (home_x, home_y),
            (home_x + reach * (lx - home_x), home_y + reach * (ly - home_y)),
            (home_x + reach * (rx - home_x), home_y + reach * (ry - home_y)),
        ],
        closed=True,
        transform=ax.transData,
    )
    wall = _add_poly(ax, seg["outfield_inner"], facecolor=_FOUL_GROUND, edgecolor="none", zorder=1)
    fair = _add_poly(ax, seg["outfield_inner"], facecolor=_FAIR_GRASS, edgecolor="none", zorder=1.1)
    fair.set_clip_path(wedge)

    # Warning track: a wide stroke along the wall, clipped to the inside of it.
    xs, ys = seg["outfield_inner"]
    (track,) = ax.plot(
        xs, ys, color=_WARNING_TRACK, lw=9, alpha=0.7, zorder=1.2, solid_capstyle="butt"
    )
    track.set_clip_path(wall)
    ax.plot(xs + xs[:1], ys + ys[:1], color=_WALL, lw=2, zorder=1.3)

    _add_poly(ax, seg["infield_outer"], facecolor=_DIRT, edgecolor="none", zorder=2)
    _add_poly(ax, seg["infield_inner"], facecolor=_FAIR_GRASS, edgecolor="none", zorder=2.1)
    ax.plot([lx, home_x, rx], [ly, home_y, ry], color="white", lw=1.4, zorder=2.5)
    _add_poly(
        ax, seg["home_plate"], facecolor="white", edgecolor="#555555", linewidth=0.6, zorder=2.6
    )

    if label:
        from bigleague.stadiums import STADIUM_DATA

        meta = STADIUM_DATA[key]
        # CF sits at the wall's farthest point from home plate.
        cx, cy = min(zip(xs, ys, strict=True), key=lambda pt: pt[1])
        style: dict[str, Any] = {"color": "white", "fontsize": 9, "zorder": 2.7}
        ax.text(lx + 4, ly - 4, f"LF {int(meta['lf'])}'", ha="left", va="bottom", **style)
        ax.text(cx, cy + 5, f"CF {int(meta['cf'])}'", ha="center", va="top", **style)
        ax.text(rx - 4, ry - 4, f"RF {int(meta['rf'])}'", ha="right", va="bottom", **style)


def _draw_generic_park(
    ax: matplotlib.axes.Axes, seg: dict[str, tuple[list[float], list[float]]]
) -> None:
    """The generic park: a plain fan-shaped field, no stands or foul ground."""
    xs, ys = seg["outfield_outer"]
    pts = list(zip(xs, ys, strict=True))
    home_x, home_y = max(pts, key=lambda pt: pt[1])
    lx, ly = min(pts)
    rx, ry = max(pts)

    wall = _add_poly(ax, seg["outfield_outer"], facecolor=_FAIR_GRASS, edgecolor="none", zorder=1)
    # The wall is the arc beyond the poles; the rest of the path is the foul lines.
    arc = [pt for pt in pts if pt[1] <= max(ly, ry) + 0.5]
    arc_x, arc_y = zip(*arc, strict=True)
    (track,) = ax.plot(
        arc_x, arc_y, color=_WARNING_TRACK, lw=9, alpha=0.7, zorder=1.2, solid_capstyle="butt"
    )
    track.set_clip_path(wall)
    ax.plot(arc_x, arc_y, color=_WALL, lw=2, zorder=1.3)

    _add_poly(ax, seg["infield_outer"], facecolor=_DIRT, edgecolor="none", zorder=2)
    ax.plot([lx, home_x, rx], [ly, home_y, ry], color="white", lw=1.4, zorder=2.5)
    ax.plot(
        [home_x], [home_y], marker="p", color="white", markeredgecolor="#555555", ms=7, zorder=2.6
    )


# ---------------------------------------------------------------------------
# Spray chart
# ---------------------------------------------------------------------------


def _hit_color_expr() -> pl.Expr:
    """Marker color per batted-ball outcome: HR gold, other hits green,
    everything else (outs / unknown) lightcoral."""
    return (
        pl.when(pl.col("events") == "home_run")
        .then(pl.lit("gold"))
        .when(pl.col("events").is_in(["single", "double", "triple"]))
        .then(pl.lit("green"))
        .otherwise(pl.lit("lightcoral"))
    )


@overload
def spray_chart(
    df: pl.DataFrame,
    title: str = "",
    stadium_key: str = "generic",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: None = None,
) -> bytes: ...
@overload
def spray_chart(
    df: pl.DataFrame,
    title: str = "",
    stadium_key: str = "generic",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes,
) -> matplotlib.axes.Axes: ...
def spray_chart(
    df: pl.DataFrame,
    title: str = "",
    stadium_key: str = "generic",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> bytes | matplotlib.axes.Axes:
    """Batted-ball scatter overlaid on a stadium outline.

    Filters to in-play events with hc_x/hc_y coords. If a non-generic
    stadium is selected, also filters to home games at that park. The park is
    drawn from its real outline, in the same pixel grid Savant reports hit
    coordinates in, so the balls are plotted exactly as given.
    """
    needed_cols = [c for c in ("type", "hc_x", "hc_y", "events", "home_team") if c in df.columns]
    data = df.select(needed_cols)
    data = data.filter(pl.col("type") == "X").drop_nulls(subset=["hc_x", "hc_y"])
    if data.is_empty():
        raise ValueError("No batted-ball events with coordinates to plot.")

    team_code = STADIUM_TO_TEAM_CODE.get(stadium_key)
    if team_code and "home_team" in data.columns:
        # Accept any era's code for the park: pre-2025 frames carry OAK
        # where current ones carry ATH.
        codes = [team_code, *LEGACY_TEAM_CODES.get(team_code, ())]
        filtered = data.filter(pl.col("home_team").is_in(codes))
        if filtered.is_empty():
            raise ValueError(f"No batted-ball data at {stadium_key} park (team_code={team_code}).")
        data = filtered

    color_expr = _hit_color_expr() if "events" in data.columns else pl.lit("lightcoral")
    data = data.with_columns(color_expr.alias("_color"))

    def draw(ax: matplotlib.axes.Axes) -> None:
        _draw_stadium(ax, stadium_key)

        # One scatter artist per color bucket, not per batted ball —
        # league-wide frames would otherwise create one artist per pitch.
        for (color,), group in data.group_by("_color", maintain_order=True):
            ax.scatter(
                group["hc_x"].cast(pl.Float64).to_numpy(),
                group["hc_y"].cast(pl.Float64).to_numpy(),
                c=str(color),
                s=30,
                alpha=0.7,
                edgecolors="black",
                linewidths=0.3,
                zorder=4,
            )

        import matplotlib.patches as mpatches

        legend_elements = [
            mpatches.Patch(color="gold", label="HR"),
            mpatches.Patch(color="green", label="Hit"),
            mpatches.Patch(color="lightcoral", label="Out"),
        ]
        ax.legend(handles=legend_elements, loc="upper right", fontsize=9)
        _set_title(ax, title)

    return _render(draw, figsize=(8, 8), fmt=fmt, dpi=dpi, ax=ax)


# ---------------------------------------------------------------------------
# Stadium outline (no batted balls)
# ---------------------------------------------------------------------------


@overload
def stadium_outline(
    stadium_key: str,
    title: str = "",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: None = None,
) -> bytes: ...
@overload
def stadium_outline(
    stadium_key: str,
    title: str = "",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes,
) -> matplotlib.axes.Axes: ...
def stadium_outline(
    stadium_key: str,
    title: str = "",
    *,
    fmt: ImageFormat = "png",
    dpi: int | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> bytes | matplotlib.axes.Axes:
    """Standalone ballpark diagram, drawn from the park's real outline.

    With no `title`, the park's name and location are used.
    """
    meta = STADIUM_DATA.get(stadium_key)
    if meta is None:
        raise ValueError(f"Unknown stadium key: {stadium_key!r}")

    def draw(ax: matplotlib.axes.Axes) -> None:
        _draw_stadium(ax, stadium_key)
        _set_title(ax, title or f"{meta['name']} — {meta['location']}")

    return _render(draw, figsize=(8, 8), fmt=fmt, dpi=dpi, ax=ax)
