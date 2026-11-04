"""The report's charts as SVG files, written by hand so the report needs no plotting library."""

from __future__ import annotations

import html
import math
from collections.abc import Sequence

# Categorical colours in their fixed order, from a palette validated for colour-blind readers on a
# light surface; every line is also labelled, so colour never carries identity alone.
SERIES_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
WIDTH = 860
LEFT = 230
RIGHT = 90
TOP = 62
ROW = 34
PLOT_HEIGHT = 340
LEGEND_LINE = 18
TICKS = 5


def _text(
    x: float, y: float, value: str, colour: str = TEXT, anchor: str = "start", size=13
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{colour}" font-size="{size}" '
        f'text-anchor="{anchor}">{html.escape(value)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, colour: str = GRID, width: float = 1) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{colour}" stroke-width="{width}" stroke-linecap="round"/>'
    )


def _document(height: float, title: str, note: str, body: list[str]) -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" '
        f'width="{WIDTH}" height="{height:.0f}" font-family="system-ui, sans-serif">',
        f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
        _text(16, 24, title, size=16),
        _text(16, 43, note, MUTED, size=12),
        *body,
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def nice_ticks(low: float, high: float, count: int = TICKS) -> list[float]:
    """Round tick values that cover `low` to `high`."""
    span = (high - low) or 1.0
    step = 10 ** math.floor(math.log10(span / count))
    for factor in (1, 2, 2.5, 5, 10):
        if span / (step * factor) <= count:
            step *= factor
            break
    first = math.floor(low / step)
    # Equal values still need an axis with some width.
    last = max(math.ceil(high / step), first + 1)
    return [index * step for index in range(first, last + 1)]


def _number(value: float) -> str:
    if abs(value) >= 10_000:
        return f"{value / 1000:g}K"
    return f"{value:g}"


def dot_chart(title: str, note: str, rows: Sequence[tuple[str, list[float]]]) -> str:
    """One row per model: a dot for each training seed and a bar at their mean, one shared axis."""
    values = [value for _, seeds in rows for value in seeds]
    ticks = nice_ticks(min(values), max(values))
    start, end = ticks[0], ticks[-1]

    def across(value: float) -> float:
        return LEFT + (value - start) / (end - start) * (WIDTH - LEFT - RIGHT)

    bottom = TOP + ROW * len(rows)
    body = []
    for tick in ticks:
        body.append(_line(across(tick), TOP, across(tick), bottom))
        body.append(_text(across(tick), bottom + 18, _number(tick), MUTED, "middle", 12))
    for index, (label, seeds) in enumerate(rows):
        middle = TOP + ROW * index + ROW / 2
        mean = sum(seeds) / len(seeds)
        body.append(_text(LEFT - 12, middle + 4, label, anchor="end"))
        body.append(_line(across(mean), middle - 11, across(mean), middle + 11, TEXT, 3))
        for value in seeds:
            body.append(
                f'<circle cx="{across(value):.1f}" cy="{middle:.1f}" r="5" '
                f'fill="{SERIES_COLOURS[0]}" stroke="{SURFACE}" stroke-width="2">'
                f"<title>{html.escape(label)}: {value:.1f}</title></circle>"
            )
        body.append(_text(WIDTH - RIGHT + 14, middle + 4, f"{mean:.1f}"))
    return _document(bottom + 32, title, note, body)


def line_chart(
    title: str,
    note: str,
    series: Sequence[tuple[str, Sequence[float], Sequence[float]]],
    x_label: str,
) -> str:
    """Up to five named (x, y) lines on shared axes, with a legend under the plot."""
    if len(series) > len(SERIES_COLOURS):
        raise ValueError(f"a line chart tells at most {len(SERIES_COLOURS)} series apart")
    all_x = [value for _, xs, _ in series for value in xs]
    all_y = [value for _, _, ys in series for value in ys]
    x_ticks = nice_ticks(min(all_x), max(all_x))
    y_ticks = nice_ticks(min(0.0, min(all_y)), max(all_y))
    left, right, bottom = 70, WIDTH - 30, TOP + PLOT_HEIGHT

    def across(value: float) -> float:
        return left + (value - x_ticks[0]) / (x_ticks[-1] - x_ticks[0]) * (right - left)

    def up(value: float) -> float:
        return bottom - (value - y_ticks[0]) / (y_ticks[-1] - y_ticks[0]) * PLOT_HEIGHT

    body = []
    for tick in y_ticks:
        body.append(_line(left, up(tick), right, up(tick)))
        body.append(_text(left - 10, up(tick) + 4, _number(tick), MUTED, "end", 12))
    for tick in x_ticks:
        body.append(_text(across(tick), bottom + 18, _number(tick), MUTED, "middle", 12))
    body.append(_text((left + right) / 2, bottom + 38, x_label, MUTED, "middle", 12))
    for index, (label, xs, ys) in enumerate(series):
        colour = SERIES_COLOURS[index]
        points = " ".join(f"{across(x):.1f},{up(y):.1f}" for x, y in zip(xs, ys, strict=True))
        body.append(
            f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2" '
            f'stroke-linejoin="round"><title>{html.escape(label)}</title></polyline>'
        )
        legend_y = bottom + 62 + LEGEND_LINE * index
        body.append(_line(left, legend_y - 4, left + 22, legend_y - 4, colour, 3))
        body.append(_text(left + 30, legend_y, label))
    return _document(bottom + 62 + LEGEND_LINE * len(series), title, note, body)
