"""Registry for the generated manipulation lab."""

from . import assembly, mechanisms, pucks

MODULES = (assembly, mechanisms, pucks)
TASKS = {slug: spec for module in MODULES for slug, spec in module.TASKS.items()}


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
    if slug not in TASKS or level not in (1, 2, 3) or type(seed) is not int:
        raise ValueError("Invalid task, seed or level")
    return next(m for m in MODULES if slug in m.TASKS).build(slug, seed, level)
