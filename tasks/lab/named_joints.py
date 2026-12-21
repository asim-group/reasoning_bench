"""A lossless, field-based representation of the Panda's servo commands."""

from .agents import record


def fields(t):
    return (*t.arm.ik.names, "opening_mm", "duration_ms")


def schema(t):
    command = record(**{name: {"type": "number"} for name in fields(t)})
    return record(joints={"type": "array", "items": command})


def encode(t, vector):
    return dict(zip(fields(t), vector, strict=True))


def vectors(t, reply):
    """Unpack by name without rounding, imputing missing fields or clipping."""
    if type(reply) is not dict or set(reply) != {"joints"} or not isinstance(reply["joints"], list):
        return None
    names = fields(t)
    batch = []
    for action in reply["joints"]:
        if type(action) is not dict or action.keys() != set(names):
            return None
        batch.append([action[key] for key in names])
    return {"skills": [], "joints": batch}


ROLE = """Control a simulated Franka Panda from the supplied observations without tools.
Axes in mm are X right, Y toward the rear, Z up. Object xyz lists are centres.
Return a JSON object with one joints array. Each entry is one command. Include all seven
absolute joint angles in radians under their joint_names, opening_mm (0 to 79) and
duration_ms (100 to 5000). Repeat every field even when unchanged. The jaws initially
close along X. Each entry costs one action. Stay within the remaining budget.
Batch predictable motions. End a batch after a probe to observe its effects.
The six world-frame Jacobian rows map small joint changes to dx,dy,dz in mm and angular
displacement in radians. Joint limits and Jacobian columns follow joint_names.
pad_history gives [left, right] readings after each command.
normal_n and downward_n are the final 100 ms means in newtons. A positive downward reading
means a load pulls down on the pad. normal_impulse_ns integrates the normal force over the
entire command including settling. Return an empty joints array to stop."""
