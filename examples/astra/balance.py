"""One Astra decision per physical experiment, using only public observations."""

import json


def _choices(obs):
    distances = obs["distances_mm"]
    if obs["level"] != 1:
        distances = range(distances[0], distances[1] + 1)
    operations = ["probe", "place"] if obs["probes_left"] else ["place"]
    return operations, distances


def schema(obs):
    """Offer the legal probe or placement choices at this decision."""
    operations, distances = _choices(obs)
    domain = (
        {"enum": distances}
        if obs["level"] == 1
        else {"minimum": distances[0], "maximum": distances[-1]}
    )
    move = {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": operations},
            "cube": {"type": "integer", "enum": [0, 1, 2]},
            "distance_mm": {"type": "integer", **domain},
        },
        "required": ["operation", "cube", "distance_mm"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"moves": {"type": "array", "items": move, "maxItems": 1}},
        "required": ["moves"],
        "additionalProperties": False,
    }


def decode_plan(data, *, obs):
    if not isinstance(data, dict) or set(data) != {"moves"}:
        raise ValueError("Expected one moves array")
    moves = data["moves"]
    if not isinstance(moves, list) or len(moves) > 1:
        raise ValueError("Choose only one experiment or placement")
    if not moves:
        return "stop"
    move = moves[0]
    if not isinstance(move, dict) or set(move) != {"operation", "cube", "distance_mm"}:
        raise ValueError("Expected operation, cube and distance_mm")
    op, cube, mm = move["operation"], move["cube"], move["distance_mm"]
    operations, distances = _choices(obs)
    if op not in operations:
        raise ValueError("Invalid operation or probe budget exhausted")
    if type(cube) is not int or cube not in (0, 1, 2):
        raise ValueError("Expected cube 0, 1 or 2")
    if type(mm) is not int or mm not in distances:
        raise ValueError("Invalid distance for this level")
    return f"{op} {cube} {mm}"


def instructions(obs, history):
    fields = (
        "level",
        "rules",
        "distances_mm",
        "final_reference_mm",
        "probe_window_ms",
        "probes_left",
        "step",
        "remaining",
    )
    if "needle_deg" in obs:
        camera = "The attached image is the current view. Each trace follows its listed probe."
        results = [{"action": h["action"], "needle_deg": h["needle_deg"]} for h in history]
    elif history:
        camera = (
            "The images show the end of each probe in chronological order, starting at image 1. "
            "The last image is the current view. Read the red needle and beam from the images."
        )
        results = [{"action": h["action"], "image": i} for i, h in enumerate(history, start=1)]
    else:
        camera = (
            "The reference holds the beam on its left stop. You will receive images after probes."
        )
        results = []
    return f"""You operate a tabletop arm and a balance. Use only the supplied observations.
Do not use tools, files, code, web or external benchmark information.

Goal: {obs["prompt"]}
Robot interface: {obs["instructions"]}
Observation: {json.dumps({k: obs[k] for k in fields})}
{camera}
Probe results: {json.dumps(results)}

Choose one action in moves. Use operation probe to test a cube, or place to commit.
Supply its original cube index and distance_mm measured from the pivot to the right.
A probe gives fresh feedback before you choose again. A placement ends the episode.
Return an empty moves array only to give up."""


class BalanceAgent:
    def __init__(self, decide):
        self.decide = decide
        self.reset()

    def reset(self):
        self.history = []
        self.last = None

    def act(self, obs):
        if obs["task"] != "balance" or obs["track"] != "discrete" or not obs.get("rgb"):
            raise ValueError("Use --task balance --track discrete --rgb")
        if self.last is not None:
            field = "needle_deg" if "needle_deg" in obs else "rgb"
            self.history.append({"action": self.last, field: obs[field]})
        self.last = self.decide(obs, self.history.copy())
        return self.last
