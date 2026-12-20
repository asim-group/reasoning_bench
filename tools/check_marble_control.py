"""Compare two preplanned tilt schedules and feedback control on known SO-101 routes.

Each CSV row covers one layout. Pulse modes report goal-cell occupancy at the end
of the schedule, success at that instant, then success after up to two seconds of
feedback targeting only the goal. The oracle uses feedback throughout.
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import groupby, pairwise, repeat

from marble_maze.control import (
    BUDGET,
    GOAL_XY,
    LIFT,
    MAX_TILT,
    MarbleReference,
    MarbleTrial,
    handles,
)
from marble_maze.layout import PITCH, SUITES, solve

from reasoning_bench.protocol import MARBLE, task_cases
from reasoning_bench.robots import select_robot


def corridors(layout):
    """Group consecutive steps and check for a wall that stops overshoot."""

    def direction(edge):
        a, b = edge
        return b[0] - a[0], b[1] - a[1]

    for (dx, dy), edges in groupby(pairwise(solve(layout)), direction):
        segment = list(edges)
        end = segment[-1][1]
        ahead = end[0] + dx, end[1] + dy
        yield dx, dy, len(segment), tuple(sorted((end, ahead))) in layout.edges


def pulses(route, timed):
    """All durations are in 50 ms control steps. Neither schedule reads the ball."""
    yield from repeat(handles(0), 6)
    yield from repeat(handles(LIFT), 16)
    for dx, dy, length, open_turn in route:
        ticks = 1 + 2 * length if timed and open_turn else 15
        yield from repeat(handles(LIFT, roll=-dy * MAX_TILT, pitch=dx * MAX_TILT), ticks)


def feedback(trial, layout, *, goal_only=False):
    controller = MarbleReference(layout)
    if goal_only:
        controller.index = len(controller.points) - 1
    for _ in range(40 if goal_only else BUDGET):
        if trial.done:
            break
        obs = {"grasped": trial.grasped, "proprio": trial.proprio(), "marble": trial.marble()}
        trial.step(controller.act(obs))


def evaluate(case):
    route = list(corridors(case.layout))
    row = {"case": case.id, "open_turns": sum(s[-1] for s in route)}
    _, arm = select_robot("so101", task=MARBLE)
    for mode in ("uniform", "timed"):
        with closing(MarbleTrial(case.layout, arm=arm)) as trial:
            for action in pulses(route, timed=mode == "timed"):
                if trial.done:
                    break
                trial.step(action)
            row[f"{mode}_goal_cell"] = int(max(abs(trial.local[:2] - GOAL_XY)) < PITCH / 2)
            row[f"{mode}_raw_success"] = int(trial.reason == "success")
            feedback(trial, case.layout, goal_only=True)
            row[f"{mode}_assisted_success"] = int(trial.reason == "success")
            row[f"{mode}_outcome"] = trial.result()["reason"]
    with closing(MarbleTrial(case.layout, arm=arm)) as trial:
        feedback(trial, case.layout)
        row["oracle_success"] = int(trial.reason == "success")
        row["oracle_outcome"] = trial.result()["reason"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maze", choices=("classic", "precision", "runoff"), default="classic")
    parser.add_argument("--split", choices=SUITES, default="smoke")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    suite = task_cases(MARBLE, args.split, None, maze=args.maze)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(evaluate, suite))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

    def total(field):
        return f"{sum(row[field] for row in rows)}/{len(rows)}"

    print(f"SO-101 / {args.maze} / {args.split} / known routes", file=sys.stderr)
    for mode in ("uniform", "timed"):
        print(
            f"{mode}  goal cell {total(mode + '_goal_cell')}  "
            f"raw success {total(mode + '_raw_success')}  "
            f"with goal feedback {total(mode + '_assisted_success')}",
            file=sys.stderr,
        )
    print(f"oracle  success {total('oracle_success')}", file=sys.stderr)


if __name__ == "__main__":
    main()
