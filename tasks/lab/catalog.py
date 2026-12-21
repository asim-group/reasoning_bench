"""Registry for the generated manipulation lab."""

from . import assembly, mechanisms, pucks

MODULES = (assembly, mechanisms, pucks)
DOCK_TASKS = ("pendulum-dock", "reversing-rail")
SERVO_TASKS = (*DOCK_TASKS, "bayonet", "flywheel", "scale-transfer")
TASKS = {slug: spec for module in MODULES for slug, spec in module.TASKS.items()}
EXPERIMENTS = {
    "scale-transfer": (
        "Scale Transfer",
        "Weigh a cube in a two-finger grip and place it on an inclined balance",
    ),
    "flywheel": (
        "Flywheel",
        "Infer rotary inertia and release a rotor so it coasts to a visible index",
    ),
    "bayonet": (
        "Bayonet",
        "Read the retaining slots, press and turn a sprung plug, then release both lugs",
    ),
    "reversing-rail": (
        "Reversing Rail",
        "Probe the hidden transmission and deliver a suspended load in one release",
    ),
    "pendulum-dock": (
        "Pendulum Dock",
        "Damp a hidden-inertia load before releasing a rail carriage",
    ),
    "moving-catch": ("Moving Catch", "Release and intercept a passively driven carriage"),
    "keyhole-track": ("Keyhole Track", "Thread a captive flange through an undercut slot"),
    "blind-brake": ("Blind Brake", "Identify hidden dynamics before a precision strike"),
    "ballast-bridge": ("Ballast Bridge", "Infer a hidden load and share it across two supports"),
    "load-share": ("Load Share", "Place a bearing to divide a hidden load in a specified ratio"),
    "offset-socket": ("Offset Socket", "Inspect a concealed pin and register a two-axis insertion"),
    "inertial-trim": (
        "Inertial Trim",
        "Redistribute a sliding payload by controlling acceleration",
    ),
}


def build(slug, seed, level, blueprint=None):
    if slug == "design":
        from . import designer

        if not isinstance(blueprint, dict) or (blueprint.get("seed"), blueprint.get("level")) != (
            seed,
            level,
        ):
            raise ValueError("The blueprint must match the requested seed and level")
        return designer.build(blueprint)
    if blueprint is not None:
        raise ValueError("Blueprints are only accepted for generated designs")
    if slug == "scale-transfer":
        from . import scale_transfer

        return scale_transfer.build(seed, level)
    if slug == "flywheel":
        from . import flywheel

        return flywheel.build(seed, level)
    if slug == "bayonet":
        from . import bayonet

        return bayonet.build(seed, level)
    if slug == "reversing-rail":
        from . import reversing_rail

        return reversing_rail.build(seed, level)
    if slug == "pendulum-dock":
        from . import pendulum_dock

        return pendulum_dock.build(slug, seed, level)
    if slug == "moving-catch":
        from . import moving_catch

        return moving_catch.build(slug, seed, level)
    if slug == "spring-latch":
        from . import keeper

        if keeper.covered(seed, level):
            return keeper.build(seed, level)
    if slug == "keyhole-track":
        from . import keyhole_track

        return keyhole_track.build(slug, seed, level)
    if slug == "inertial-trim":
        from . import inertial_trim

        return inertial_trim.build(slug, seed, level)
    if slug == "offset-socket":
        from . import offset_socket

        return offset_socket.build(slug, seed, level)
    if slug == "load-share":
        from . import load_share

        return load_share.build(slug, seed, level)
    if slug == "ballast-bridge":
        from . import ballast_bridge

        return ballast_bridge.build(slug, seed, level)
    if slug == "blind-brake":
        from . import blind_brake

        return blind_brake.build(slug, seed, level)
    if slug not in TASKS or level not in (1, 2, 3) or type(seed) is not int:
        raise ValueError("Invalid task, seed or level")
    design = next(m for m in MODULES if slug in m.TASKS).build(slug, seed, level)
    design.soft_shadows = True
    return design
