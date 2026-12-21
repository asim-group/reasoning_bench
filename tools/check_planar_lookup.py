"""Static Planar generalization check for the 65 degree single-moment shortcut."""

import json
from itertools import combinations
from math import atan2, cos, degrees, hypot, radians, sin, tan
from statistics import mean

from lab.scale_transfer import load_case

# The compiled rig's upward first moment is negative. The moving mass is
# centered 33.5 mm above the pivot plane, before adding the transverse shift.
FIRST_MOMENT = 0.02801799768417754
CALIBRATION = 144
FRESH = 272
YAW = radians(65)


def moment(mass_g, xy):
    x, y = xy
    return (mass_g * 0.00981) * (x * cos(YAW) - y * sin(YAW))


def infer_table(table, mark, mass, xy, quantized):
    bins = table[mark, mass]
    observed = moment(mass, xy)
    if quantized:
        observed = round(observed)
    errors = [(abs(observed - value), pair) for value, pair in bins]
    best = min(delta for delta, _ in errors)
    return sorted(pair for error, pair in errors if error == best)


def infer_dual(mass, xy):
    weight = mass * 0.00981
    return tuple(round(component * weight) / weight for component in xy)


def assess(mass, xy, guess):
    dx, dy = [u - v for u, v in zip(xy, guess)]
    h = FIRST_MOMENT * 1e6 / mass - 33.5
    x_bad = abs(dx) > h * tan(radians(0.6))
    y_bad = abs(dy) > h * tan(radians(0.45))
    pitch = degrees(atan2(dx, hypot(h, dy)))
    roll = degrees(atan2(-dy, h))
    coupled_bad = abs(pitch) > 0.6 or abs(roll) > 0.45
    return {
        "dx": abs(dx),
        "dy": abs(dy),
        "x_bad": x_bad,
        "y_bad": y_bad,
        "either": x_bad or y_bad,
        "coupled_bad": coupled_bad,
    }


def stats(rows):
    return {
        "outside_x": sum(r["x_bad"] for r in rows),
        "outside_y": sum(r["y_bad"] for r in rows),
        "outside_either": sum(r["either"] for r in rows),
        "outside_either_coupled": sum(r["coupled_bad"] for r in rows),
        "inside_both": sum(not r["either"] for r in rows),
        "groups_inside": sum(
            all(not r["either"] for r in rows[i : i + 8]) for i in range(0, len(rows), 8)
        ),
        "mae_mm": [round(mean(r[k] for r in rows), 5) for k in ("dx", "dy")],
        "max_error_mm": [round(max(r[k] for r in rows), 5) for k in ("dx", "dy")],
        "outside_by_mass": {
            str(m): sum(r["either"] for r in rows if r["mass"] == m) for m in (120, 200)
        },
    }


def audit(start, quantized=True):
    table = {}
    separations = []
    for case in range(CALIBRATION, CALIBRATION + 64):
        mark, mass, xy = load_case(case)
        value = moment(mass, xy)
        table.setdefault((mark, mass), []).append((round(value) if quantized else value, xy))
    for bins in table.values():
        assert len(bins) == len({v for v, _ in bins}) == 4
        separations.extend(abs(x - y) for (x, _), (y, _) in combinations(bins, 2))
    nearest = []
    dual = []
    ties = []
    optimistic = pessimistic = 0
    for case in range(start, start + 64):
        mark, mass, xy = load_case(case)
        choices = infer_table(table, mark, mass, xy, quantized)
        candidates = [assess(mass, xy, row) for row in choices]
        if len(choices) > 1:
            ties.append(case)
        optimistic += all(r["either"] for r in candidates)
        pessimistic += any(r["either"] for r in candidates)
        nearest.append(dict(mass=mass, **candidates[0]))
        dual.append(dict(mass=mass, **assess(mass, xy, infer_dual(mass, xy))))
    return {
        "seeds": [start, start + 63],
        "minimum_lookup_spacing_mNm": round(min(separations), 5),
        "one_projection": stats(nearest),
        "tied_cases": ties,
        "outside_either_best_and_worst_ties": [optimistic, pessimistic],
        "two_projections_rounded": stats(dual),
    }


if __name__ == "__main__":
    report = {
        "scope": "Idealized static estimate with known mark and mass. No robot simulation or policy score.",
        "single": "Calibrate four XY offsets per mark and mass on seeds 144–207. Use mg times (X cos(65°) − Y sin(65°)) with offsets in mm and weight in N. Round both table and observation to 1 mN m and choose the nearest value. Break ties by ascending X then Y. Also show best and worst tie resolutions, and the noiseless unrounded result.",
        "dual": "Measure mg X and −mg Y at yaw 0° and 90°. Round each to 1 mN m and divide by weight. These are COM estimates before any dynamic placement correction.",
        "tolerance": "With no slip, H = 0.02801799768417754 kg m / mass in kg − 0.0335 m. Compare absolute residuals to H tan(0.6°) axially and H tan(0.45°) laterally. The coupled comparison uses hypot(H, residual Y) instead of H for pitch.",
        "margins_mm": {
            str(m): [
                round((FIRST_MOMENT * 1e6 / m - 33.5) * tan(radians(a)), 5) for a in (0.6, 0.45)
            ]
            for m in (120, 200)
        },
        "calibration": audit(CALIBRATION),
        "fresh": audit(FRESH),
        "fresh_unrounded_single": audit(FRESH, False),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
