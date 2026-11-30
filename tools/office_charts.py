#!/usr/bin/env python3
"""Draw the charts for the world models 105 post from the CSVs that
tools/office_fit.ts writes. Same look and helpers as heater_charts.py.

    node --no-warnings tools/office_fit.ts
    python3 tools/office_charts.py

The real room is S1 throughout, outside is secondary ink, the latent model and
its field are S4 as in the 104 charts, and the three-weight model is S2.
"""
from __future__ import annotations

import math
from datetime import date

from heater_charts import (AXIS, GRID, INK, INK2, MUTED, S1, S2, S4, SURFACE, W,
                           esc, legend, read, svg_open, text, write)


def num(v):
    return float(v) if v not in ("", "NaN") else math.nan


def chart_months():
    """Every day from 17 April to 3 November: the room's range and mean, the
    outside mean, and the three things that happened in September."""
    rows = read("office-months")
    days = [date.fromisoformat(r["day"]) for r in rows]
    d0, d1 = days[0], days[-1]
    H = 380
    L, R, T, B = 48, 24, 40, 44
    pw, ph = W - L - R, H - T - B
    vmin, vmax = 0, 32

    def X(d):
        return L + (d - d0).days / (d1 - d0).days * pw

    def Y(v):
        return T + ph - (v - vmin) / (vmax - vmin) * ph

    o = [svg_open(H, "The office, every day from 17 April to 3 November 2026",
                  "The room's daily range sits between about 20 and 27 degrees through spring and summer while the outside daily mean runs from about 9 to 28. "
                  "The weather feed is missing from 19 to 29 June. On 4 September the flood arrives; on 7 September the door is propped open and stays open until 2 November; the hub is offline from 20 to 24 September. "
                  "Through October the room runs cooler, 16 to 20 degrees, with outside between 7 and 17.")]
    # door open, 7 Sep to 2 Nov
    xa, xb = X(date(2026, 9, 7)), X(date(2026, 11, 2))
    o.append(f'<rect x="{xa:.1f}" y="{T}" width="{xb - xa:.1f}" height="{ph}" fill="{GRID}" opacity="0.6"/>')
    o.append(text((xa + xb) / 2, T + 14, "door propped open", 11, INK2, "middle"))
    for tv in range(vmin, vmax + 1, 8):
        o.append(f'<line x1="{L}" y1="{Y(tv):.1f}" x2="{L + pw}" y2="{Y(tv):.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(text(L - 8, Y(tv) + 4, f"{tv}°", 11, MUTED, "end"))
    o.append(f'<line x1="{L}" y1="{Y(vmin):.1f}" x2="{L + pw}" y2="{Y(vmin):.1f}" stroke="{AXIS}" stroke-width="1"/>')
    for m in range(5, 12):
        d = date(2026, m, 1)
        o.append(f'<line x1="{X(d):.1f}" y1="{T + ph}" x2="{X(d):.1f}" y2="{T + ph + 5}" stroke="{AXIS}" stroke-width="1"/>')
        o.append(text(X(d) + 4, T + ph + 20, d.strftime("%b"), 11, MUTED, "start"))
    # the room's daily range, drawn as one bar a day, broken where a day is missing
    for d, r in zip(days, rows):
        lo, hi = num(r["room_min_c"]), num(r["room_max_c"])
        o.append(f'<rect x="{X(d) - 0.9:.1f}" y="{Y(hi):.1f}" width="1.8" height="{max(1, Y(lo) - Y(hi)):.1f}" fill="{S1}" opacity="0.45">'
                 f'<title>{esc(f"{d:%d %b}: room {lo:.1f} to {hi:.1f}°C")}</title></rect>')
    for key, col, width in (("room_mean_c", S1, 2), ("outside_mean_c", INK2, 1.5)):
        segs, cur, prev = [], [], None
        for d, r in zip(days, rows):
            v = num(r[key])
            if math.isnan(v) or (prev and (d - prev).days > 1):
                if cur:
                    segs.append(cur)
                cur = []
            if not math.isnan(v):
                cur.append(f"{X(d):.1f},{Y(v):.1f}")
                prev = d
        if cur:
            segs.append(cur)
        for s in segs:
            o.append(f'<polyline points="{" ".join(s)}" fill="none" stroke="{col}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')
    # events
    for d, label, anchor in ((date(2026, 9, 4), "flood, 4 Sep", "end"), (date(2026, 9, 22), "hub offline", "start")):
        o.append(f'<line x1="{X(d):.1f}" y1="{T + 22}" x2="{X(d):.1f}" y2="{T + ph}" stroke="{INK2}" stroke-width="1" stroke-dasharray="3 3"/>')
        o.append(text(X(d) + (-4 if anchor == "end" else 4), Y(4), label, 11, INK, anchor, 600))
    o.append(text(X(date(2026, 6, 24)), Y(10), "no weather", 11, MUTED, "middle"))
    o.append(text(X(date(2026, 6, 24)), Y(10) + 14, "19 to 29 Jun", 11, MUTED, "middle"))
    o.append(legend(L, 18, [("Room, daily range and mean", S1), ("Outside, daily mean", INK2)]))
    write("office-months", "".join(o))


def chart_morning():
    """Mean change per hour by local hour of day, April to August against
    October, with the private field underneath."""
    rows = [r for r in read("office-morning") if not math.isnan(num(r["summer_mean_change_c"]))]
    hours = [int(r["local_hour"]) for r in rows]
    H = 440
    L, R, T, B = 56, 110, 36, 44
    strip_h, gap = 120, 40
    pw = W - L - R
    ph = H - T - B - strip_h - gap
    cmin, cmax = -0.3, 0.9
    fmin, fmax = -0.6, 0.2

    def X(h):
        return L + h / 23 * pw

    def Y(v):
        return T + ph - (v - cmin) / (cmax - cmin) * ph

    sT = T + ph + gap

    def FY(v):
        return sT + strip_h - (v - fmin) / (fmax - fmin) * strip_h

    o = [svg_open(H, "What an average hour does to the room, by time of day",
                  "Top: from midnight to 5am the room cools by about a tenth of a degree an hour. Between 7 and 9am it warms by 0.7 degrees an hour from April to August, "
                  "and by 0.85 between 8 and 9 in October, then cools again. Bottom: the latent model's private field, averaged by hour, sits near zero overnight and in the "
                  "afternoon and dips to about minus 0.5 during the morning warm-up, an hour later in October than in summer.")]
    for tv in (-0.3, 0, 0.3, 0.6, 0.9):
        o.append(f'<line x1="{L}" y1="{Y(tv):.1f}" x2="{L + pw}" y2="{Y(tv):.1f}" stroke="{AXIS if tv == 0 else GRID}" stroke-width="1"/>')
        o.append(text(L - 8, Y(tv) + 4, f"{tv:+.1f}°" if tv else "0", 11, MUTED, "end"))
    o.append(text(L, T - 8 + 0, "change in the next hour, °C", 11, INK2))
    series = (("Apr to Aug", "summer_mean_change_c", "summer_mean_field", S1), ("October", "october_mean_change_c", "october_mean_field", S2))
    for label, ck, fk, col in series:
        vals = [num(r[ck]) for r in rows]
        o.append(f'<polyline points="{" ".join(f"{X(h):.1f},{Y(v):.1f}" for h, v in zip(hours, vals))}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for h, v in zip(hours, vals):
            o.append(f'<circle cx="{X(h):.1f}" cy="{Y(v):.1f}" r="3.5" fill="{col}" stroke="{SURFACE}" stroke-width="2"><title>{esc(f"{label}, {h:02d}:00: {v:+.2f}°C in the next hour")}</title></circle>')
        o.append(text(X(hours[-1]) + 10, Y(vals[-1]) + (12 if col == S1 else -6), label, 12, INK, "start", 600))
    o.append(text(L, sT - 10, "the latent model's private field, average for that hour", 11, INK2))
    for tv in (-0.6, -0.4, -0.2, 0, 0.2):
        o.append(f'<line x1="{L}" y1="{FY(tv):.1f}" x2="{L + pw}" y2="{FY(tv):.1f}" stroke="{AXIS if tv == 0 else GRID}" stroke-width="1"/>')
        o.append(text(L - 8, FY(tv) + 4, f"{tv:g}", 11, MUTED, "end"))
    for label, ck, fk, col in series:
        vals = [num(r[fk]) for r in rows]
        o.append(f'<polyline points="{" ".join(f"{X(h):.1f},{FY(v):.1f}" for h, v in zip(hours, vals))}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{"" if col == S1 else "5 3"}"/>')
        for h, v in zip(hours, vals):
            o.append(f'<circle cx="{X(h):.1f}" cy="{FY(v):.1f}" r="3" fill="{col}" stroke="{SURFACE}" stroke-width="1.5"><title>{esc(f"{label}, {h:02d}:00: field {v:+.2f}")}</title></circle>')
        o.append(text(X(hours[-1]) + 10, FY(vals[-1]) + (-2 if col == S1 else 12), label, 12, INK, "start", 600))
    for h in range(0, 24, 3):
        o.append(text(X(h), sT + strip_h + 20, f"{h:02d}:00", 11, MUTED, "middle"))
    o.append(text(L + pw, sT + strip_h + 36, "local time at the start of the hour", 11, MUTED, "end"))
    write("office-morning", "".join(o))


def chart_days():
    """Two ordinary days, one from June and one from October: the real room, both
    models one hour ahead, and the field."""
    rows = read("office-days")
    by = {}
    for r in rows:
        by.setdefault(r["day"], []).append(r)
    H = 430
    T, B, gap, strip_h, cg = 60, 44, 34, 80, 28
    L = 44
    pw = (W - L - 16 - cg) / 2
    ph = H - T - B - strip_h - gap
    o = [svg_open(H, "One June day and one October day, an hour at a time",
                  "Left, 18 June: the room sits at 21 degrees overnight, rises to 23.6 between 7am and noon and drifts down in the evening. The three-weight model's one-hour predictions trail the room by an hour; "
                  "the latent model's catch the warm-up from its second hour, when its field drops to minus 0.7. Right, 22 October: the room sits near 17, warms by nearly two and a half degrees between 8 and 10am and cools slowly through the afternoon. "
                  "The latent model predicts a little warming all night, and its field keeps the warm-up switched on after it has eased off, so it forecasts 20.4 for a room that reached 19.5 and 20.2 for one that had dropped back to 19.0.")]
    sT = T + ph + gap
    fmin, fmax = -0.8, 0.6
    for i, (day, rs) in enumerate(by.items()):
        x0 = L + i * (pw + cg)
        hrs = [int(r["local_hour"]) for r in rs]
        real = [num(r["real_room_c"]) for r in rs]
        before = num(rs[0]["room_hour_before_c"])
        lo = math.floor(min(real + [num(r["latent_one_hour_c"]) for r in rs]) - 0.5)
        hi = lo + 8

        def X(h, x0=x0):
            return x0 + h / 24 * pw

        def Y(v, lo=lo, hi=hi):
            return T + ph - (v - lo) / (hi - lo) * ph

        def FY(v):
            return sT + strip_h - (v - fmin) / (fmax - fmin) * strip_h

        o.append(text(x0, T - 10, date.fromisoformat(day).strftime("%A %-d %B"), 12, INK, "start", 600))
        for tv in range(lo, hi + 1, 2):
            o.append(f'<line x1="{x0}" y1="{Y(tv):.1f}" x2="{x0 + pw}" y2="{Y(tv):.1f}" stroke="{GRID}" stroke-width="1"/>')
            o.append(text(x0 - 6, Y(tv) + 4, f"{tv}°", 11, MUTED, "end"))
        for key, col, label in (("three_weight_one_hour_c", S2, "three-weight"), ("latent_one_hour_c", S4, "latent")):
            vals = [num(r[key]) for r in rs]
            for h, v in zip(hrs, vals):
                o.append(f'<circle cx="{X(h):.1f}" cy="{Y(v):.1f}" r="3.5" fill="{col}" stroke="{SURFACE}" stroke-width="1.5"><title>{esc(f"{label}, predicted for {h:02d}:00: {v:.2f}°C")}</title></circle>')
        pts = [(0, before)] + list(zip(hrs, real))
        o.append(f'<polyline points="{" ".join(f"{X(h):.1f},{Y(v):.1f}" for h, v in pts)}" fill="none" stroke="{S1}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
        for h, v in zip(hrs, real):
            o.append(f'<circle cx="{X(h):.1f}" cy="{Y(v):.1f}" r="2" fill="{S1}"><title>{esc(f"real room at {h:02d}:00: {v:.2f}°C")}</title></circle>')
        for tv in (-0.5, 0, 0.5):
            o.append(f'<line x1="{x0}" y1="{FY(tv):.1f}" x2="{x0 + pw}" y2="{FY(tv):.1f}" stroke="{AXIS if tv == 0 else GRID}" stroke-width="1"/>')
            o.append(text(x0 - 6, FY(tv) + 4, f"{tv:g}", 11, MUTED, "end"))
        # the field each prediction was made with, plotted at the hour it predicts
        fv = [num(r["private_field_before"]) for r in rs]
        o.append(f'<polyline points="{" ".join(f"{X(h):.1f},{FY(v):.1f}" for h, v in zip(hrs, fv))}" fill="none" stroke="{S4}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for h, v in zip(hrs, fv):
            o.append(f'<circle cx="{X(h):.1f}" cy="{FY(v):.1f}" r="2.5" fill="{S4}" stroke="{SURFACE}" stroke-width="1"><title>{esc(f"field used for {h:02d}:00: {v:+.2f}")}</title></circle>')
        for h in range(0, 24, 6):
            o.append(text(X(h), sT + strip_h + 20, f"{h:02d}:00", 11, MUTED, "middle"))
        if i == 0:
            o.append(text(x0, sT - 8, "private field", 11, INK2))
    o.append(legend(L, 18, [("Real room", S1), ("Three-weight, one hour ahead", S2), ("Latent, one hour ahead", S4)]))
    write("office-days", "".join(o))


if __name__ == "__main__":
    chart_months()
    chart_morning()
    chart_days()
    print("wrote office-months.svg, office-morning.svg, office-days.svg")
