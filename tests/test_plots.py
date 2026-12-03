from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from bigleague import plots
from bigleague.stats import ZoneMetric

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _zone_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "plate_x": [-0.5, 0.0, 0.5, 0.2, -0.3],
            "plate_z": [2.0, 2.5, 3.0, 1.8, 3.2],
            "pitch_type": ["FF", "SL", "CH", "FF", "CU"],
            "zone": [4, 5, 6, 7, 2],
            "events": ["single", "field_out", "home_run", "strikeout", "double"],
        }
    )


def _spray_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "type": ["X", "X", "X", "X", "S"],
            "hc_x": [100.0, 125.0, 150.0, 110.0, None],
            "hc_y": [80.0, 90.0, 100.0, 70.0, None],
            "events": ["single", "field_out", "home_run", "double", "strikeout"],
            "home_team": ["NYY", "NYY", "NYY", "NYY", "NYY"],
        }
    )


def test_strike_zone_returns_png() -> None:
    out = plots.strike_zone(_zone_df(), "Test")
    assert out.startswith(_PNG_MAGIC)


def test_batter_zone_is_deprecated_but_still_renders() -> None:
    with pytest.warns(DeprecationWarning, match="batter_zone"):
        out = plots.batter_zone(_zone_df(), "Test")
    assert out.startswith(_PNG_MAGIC)


def test_matchup_zone_is_deprecated_but_still_renders() -> None:
    with pytest.warns(DeprecationWarning, match="matchup_zone"):
        out = plots.matchup_zone(_zone_df(), "Test")
    assert out.startswith(_PNG_MAGIC)


def test_hot_zones_returns_png_and_uses_zone_summary() -> None:
    df = _zone_df()
    with patch("bigleague.plots.zone_summary", wraps=plots.zone_summary) as m:
        out = plots.hot_zones(df, "Test")
    assert out.startswith(_PNG_MAGIC)
    m.assert_called_once_with(df, "avg")


def test_hot_zones_cold_slump_renders_but_truly_empty_raises() -> None:
    # 0-for-everything: every zone average is 0.0 but the at-bats are real —
    # this is a cold slump, not missing data, and must render.
    cold = pl.DataFrame(
        {
            "zone": [1, 5, 9],
            "events": ["field_out", "strikeout", "field_out"],
        }
    )
    out = plots.hot_zones(cold, "Cold")
    assert out.startswith(_PNG_MAGIC)

    # No AB-resolving events at all -> genuinely nothing to chart.
    empty = pl.DataFrame({"zone": [1, 5], "events": ["ball", "foul"]})
    with pytest.raises(ValueError, match="No at-bats"):
        plots.hot_zones(empty, "Empty")


def test_spray_chart_filters_to_in_play() -> None:
    out = plots.spray_chart(_spray_df(), "Test", stadium_key="yankees")
    assert out.startswith(_PNG_MAGIC)


@pytest.mark.parametrize("home_code", ["ATH", "OAK"])
def test_spray_chart_athletics_matches_both_era_codes(home_code: str) -> None:
    """Savant uses ATH from 2025 on; older frames carry OAK. The athletics
    park filter must keep rows from either era."""
    df = pl.DataFrame(
        {
            "type": ["X", "X"],
            "hc_x": [100.0, 150.0],
            "hc_y": [80.0, 100.0],
            "events": ["single", "home_run"],
            "home_team": [home_code, home_code],
        }
    )
    out = plots.spray_chart(df, "Test", stadium_key="athletics")
    assert out.startswith(_PNG_MAGIC)


def test_stadium_outline_returns_png() -> None:
    out = plots.stadium_outline("yankees")
    assert out.startswith(_PNG_MAGIC)


def test_strike_zone_empty_raises() -> None:
    df = pl.DataFrame({"plate_x": [], "plate_z": [], "pitch_type": []})
    with pytest.raises(ValueError, match="No plottable pitches"):
        plots.strike_zone(df, "Test")


def test_spray_chart_empty_raises() -> None:
    df = pl.DataFrame({"type": [], "hc_x": [], "hc_y": [], "events": [], "home_team": []})
    with pytest.raises(ValueError, match="No batted-ball events"):
        plots.spray_chart(df, "Test")


def test_stadium_outline_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown stadium"):
        plots.stadium_outline("not_a_park")


def test_gc_runs_even_when_saving_fails() -> None:
    """A figure is a web of reference cycles holding a bitmap: the collection
    in `finally` must run even if rendering blows up."""
    df = _zone_df()
    with (
        patch("bigleague.plots._save", side_effect=RuntimeError("boom")),
        patch("bigleague.plots.gc.collect") as mock_gc,
        pytest.raises(RuntimeError, match="boom"),
    ):
        plots.strike_zone(df, "Test")
    mock_gc.assert_called_once()


_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    """Run `code` in a fresh interpreter, so module state from other tests
    can't leak into what these tests assert about imports."""
    env = {**os.environ, "PYTHONPATH": _PROJECT_ROOT, "BIGLEAGUE_NO_CACHE": "1"}
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_importing_bigleague_does_not_import_matplotlib() -> None:
    """matplotlib costs ~40 MB resident; processes that never plot shouldn't pay."""
    out = _run_python(
        "import sys, bigleague\n"
        "assert 'matplotlib' not in sys.modules, 'matplotlib was imported'\n"
        "assert 'matplotlib.pyplot' not in sys.modules\n"
    )
    assert out.returncode == 0, out.stderr


def test_rendering_works_without_pyplot_and_leaves_the_backend_alone() -> None:
    out = _run_python(
        "import sys, matplotlib, polars as pl, bigleague as bl\n"
        "matplotlib.use('svg')  # the caller's choice\n"
        "df = pl.DataFrame({'plate_x': [0.0, 0.5], 'plate_z': [2.5, 3.0],\n"
        "                   'pitch_type': ['FF', 'SL']})\n"
        "png = bl.strike_zone(df, 't')\n"
        "assert png.startswith(b'\\x89PNG'), png[:8]\n"
        "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot was imported'\n"
        "assert matplotlib.get_backend() == 'svg', matplotlib.get_backend()\n"
    )
    assert out.returncode == 0, out.stderr


# --- output formats, ax=, outcome coloring, metrics, movement ------------------


def _rich_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "plate_x": [-0.5, 0.0, 0.5, 0.2, -0.3, 0.1],
            "plate_z": [2.0, 2.5, 3.0, 1.8, 3.2, 2.2],
            "pitch_type": ["FF", "SL", "CH", "FF", "CU", "FF"],
            "zone": [4, 5, 6, 7, 2, 5],
            "events": ["single", None, "home_run", "strikeout", None, None],
            "description": [
                "hit_into_play",
                "swinging_strike",
                "hit_into_play",
                "called_strike",
                "ball",
                "foul",
            ],
            "stand": ["L", "R", "R", "L", "R", "L"],
            "pfx_x": [-0.6, 0.4, -0.9, -0.5, 0.5, -0.7],
            "pfx_z": [1.3, 0.1, 0.5, 1.4, -0.8, 1.2],
            "release_speed": [96.0, 85.0, 87.0, 95.5, 79.0, 96.5],
            "woba_value": [0.9, None, 2.0, 0.0, None, None],
            "woba_denom": [1.0, None, 1.0, 1.0, None, None],
            "estimated_woba_using_speedangle": [0.6, None, 1.8, None, None, None],
        }
    )


@pytest.mark.parametrize(
    ("fmt", "magic"), [("png", _PNG_MAGIC), ("svg", b"<?xml"), ("pdf", b"%PDF")]
)
def test_renderers_support_vector_formats(fmt: plots.ImageFormat, magic: bytes) -> None:
    df = _rich_df()
    for out in (
        plots.strike_zone(df, fmt=fmt),
        plots.hot_zones(df, fmt=fmt),
        plots.movement_chart(df, fmt=fmt),
        plots.spray_chart(_spray_df(), fmt=fmt),
        plots.stadium_outline("yankees", fmt=fmt),
    ):
        assert out.startswith(magic)


def test_dpi_changes_raster_size() -> None:
    small = plots.strike_zone(_rich_df(), dpi=50)
    large = plots.strike_zone(_rich_df(), dpi=200)
    assert len(small) < len(large)


def test_bad_format_and_dpi_raise() -> None:
    with pytest.raises(ValueError, match="fmt must be"):
        plots.strike_zone(_rich_df(), fmt="jpg")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="dpi must be positive"):
        plots.strike_zone(_rich_df(), dpi=0)


def test_ax_draws_into_the_callers_figure_and_returns_it() -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(16, 8))
    left, mid, right = fig.subplots(1, 3)
    with patch("bigleague.plots.gc.collect") as mock_gc:
        assert plots.strike_zone(_rich_df(), "Zone", ax=left) is left
        assert plots.hot_zones(_rich_df(), "Hot", ax=mid) is mid
        assert plots.movement_chart(_rich_df(), "Move", ax=right) is right
    mock_gc.assert_not_called()  # the caller owns the figure
    assert left.get_title() == "Zone"
    assert len(fig.axes) == 4  # three plots + the hot-zone colorbar


def test_strike_zone_colorby_outcome_uses_outcome_legend() -> None:
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    plots.strike_zone(_rich_df(), colorby="outcome", ax=ax)
    legend = ax.get_legend()
    assert legend is not None
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["Ball", "Called strike", "Whiff", "Foul", "In play"]


def test_strike_zone_colorby_outcome_needs_description() -> None:
    with pytest.raises(ValueError, match="description"):
        plots.strike_zone(_zone_df(), colorby="outcome")


def test_strike_zone_colorby_other_column_gets_distinct_colors() -> None:
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    plots.strike_zone(_rich_df(), colorby="stand", ax=ax)
    colors = {repr(c.get_facecolor()[0]) for c in ax.collections}
    assert len(colors) == 2


def test_title_is_optional() -> None:
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    plots.strike_zone(_rich_df(), ax=ax)
    assert ax.get_title() == ""


@pytest.mark.parametrize("metric", ["avg", "woba", "xwoba", "swing", "whiff"])
def test_hot_zones_metrics_render(metric: ZoneMetric) -> None:
    assert plots.hot_zones(_rich_df(), metric=metric).startswith(_PNG_MAGIC)


def test_hot_zones_marks_zones_without_a_sample() -> None:
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    plots.hot_zones(_rich_df(), metric="whiff", ax=ax)
    texts = [t.get_text() for t in ax.texts]
    # Swings only in zones 4, 5 and 6; the rest have no sample.
    assert texts.count("—") == 6
    assert texts[3:6] == ["0%", "50%", "0%"]  # zone 5: one whiff in two swings


def test_hot_zones_unknown_metric_raises() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        plots.hot_zones(_rich_df(), metric="ops")  # ty: ignore[invalid-argument-type]


def test_movement_chart_legend_orders_by_usage_with_velocity() -> None:
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    plots.movement_chart(_rich_df(), ax=ax)
    legend = ax.get_legend()
    assert legend is not None
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels[0] == "FF 96.0 mph (n=3)"
    assert len(labels) == 4


def test_movement_chart_requires_movement_columns() -> None:
    with pytest.raises(ValueError, match="pfx_x"):
        plots.movement_chart(_zone_df())
    empty = _rich_df().with_columns(pl.lit(None, dtype=pl.Float64).alias("pfx_x"))
    with pytest.raises(ValueError, match="No pitches"):
        plots.movement_chart(empty)


def test_strike_zone_without_colorby_column_has_no_legend_or_warning() -> None:
    import warnings

    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plots.strike_zone(_zone_df().drop("pitch_type"), ax=ax)
    assert ax.get_legend() is None


def test_strike_zone_colorby_outcome_handles_all_null_description() -> None:
    df = _zone_df().with_columns(description=pl.lit(None))
    assert plots.strike_zone(df, colorby="outcome")[:4] == b"\x89PNG"
