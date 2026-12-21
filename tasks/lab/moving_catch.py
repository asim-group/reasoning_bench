"""Use the stop itself as cargo on a moving, passively damped carriage."""

from copy import copy
from random import Random
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from . import catch_rail, catch_transfer
from .assembly import box, lift, mm, xyz
from .ballast_bridge import reactions
from .core import Design

ASSETS = """
<material name="catch_rail" rgba=".67 .70 .74 1" specular=".7" shininess=".5"/>
<material name="catch_cup" rgba=".045 .32 .64 1" specular=".55" shininess=".49"/>
<material name="catch_latch" rgba=".91 .29 .062 1" specular=".28"/>
<material name="catch_shoe" rgba=".9 .58 .14 1" specular=".65"/>
<material name="catch_index" rgba=".94 .9 .76 1"/>
<material name="catch_stop" rgba=".08 .105 .125 1"/>
<material name="catch_finish" rgba=".87 .08 .055 1"/>
"""
CAMERAS = {
    "top": {"pos": ".050 -.61 .61", "xyaxes": "1 0 0 0 1 1", "fovy": "32"},
    "side": {"pos": ".45 -.55 .38", "xyaxes": ".76 .65 0 -.31 .36 .879", "fovy": "36"},
    "detail": {"pos": ".05 -.72 .114", "xyaxes": "1 0 0 0 .11 .994", "fovy": "39"},
}
Y = -65
GUARDED = 24
SECOND_STAGE = 48
TRANSFER = 64
CABLE = 100
CHUTE = 128
BURST = 144
# Flight times for four private feasibility runs. Every public transfer
# template uses the same duration, including between the two pairs.
_TRANSFERS = (1810, 3250, 4760, 1130)
OBSERVATION_SECONDS = 2.30
EXPOSURES = (1.240, 2.140)

# The first three direct joint commands from the published Astra run on 144.
# These move and close the hand. The agent still has to lift the latch.
GRASP = (
    (-0.15797, 0.382, 0, -2.142, 0, 2.524, 0.62743, 60, 1300),
    (-0.15797, 0.51855, 0, -2.12578, 0, 2.64433, 0.62743, 60, 650),
    (-0.15797, 0.51855, 0, -2.12578, 0, 2.64433, 0.62743, 34, 350),
)


def check_grasp(t):
    """Require bilateral load and a stationary carriage before handing over."""
    data = t.data
    pads = t.pads.history[-1]["normal_n"]
    if (
        t.error
        or min(pads) < 1
        or t.on_step.lifted
        or t.on_step.trigger is not None
        or abs(data.joint("travel").qvel[0]) > 0.001
        or abs(data.body("carriage").xpos[0] + 0.084) > 0.0001
        or np.linalg.norm(xyz(data, "latch") - [0, Y, 8]) > 0.5
    ):
        raise ValueError("Grasp did not reach a stable handoff before launch")


def chute_index(seed):
    if catch_transfer.variable(seed):
        return seed - catch_transfer.START
    for base in (CHUTE, BURST):
        if base <= seed < base + len(_TRANSFERS):
            return seed - base
    return None


# First and final total drag in N s/m, plus the private drop target in mm.
# The first quartet crosses matched lift positions with a matched later pose.
HISTORY = (
    (7.815, 9.5, 90),
    (6.1611, 15.5, 61),
    (7.815, 19.5, 43),
    (6.1611, 8.3, 111),
    (6.5863, 8.0, 99),
    (3.7631, 14.0, 68),
    (6.5026, 8.5, 94),
    (3.5396, 15.0, 64),
    (6.5436, 7.8, 102),
    (3.3296, 14.4, 67),
    (6.3121, 8.0, 101),
    (2.6815, 15.2, 66),
)


def history_case(seed):
    if catch_transfer.variable(seed):
        return catch_transfer.settings(seed)
    if (index := chute_index(seed)) is not None:
        return HISTORY[index]
    if CABLE <= seed < CABLE + len(HISTORY):
        return HISTORY[seed - CABLE]
    return None


def damping(seed):
    if case := history_case(seed):
        return case[1]
    if seed >= TRANSFER:
        # Cover the interior of the range, keeping adjacent rates separated.
        pair, order = divmod(seed - TRANSFER, 2)
        rng = Random(f"moving-catch-transfer-{pair}")
        if pair == 0:
            return (6.6, 10.3)[order]
        if pair == 1:
            return (16.0, 10.5)[order]
        slow = rng.uniform(10.3, 16)
        return round((slow / 1.55, slow)[order ^ rng.randrange(2)], 3)
    if seed >= SECOND_STAGE:
        pair, order = divmod(seed - SECOND_STAGE, 2)
        rng = Random(f"moving-catch-stage-{pair}")
        rates = (6.6, 16.0) if not pair else (rng.uniform(6.6, 8.0), rng.uniform(14.0, 16.0))
        return round(rates[order ^ rng.randrange(2)], 3)
    # Repeat the original twelve pairs with the loading guard installed.
    if seed >= GUARDED:
        seed -= GUARDED
    pair, order = divmod(seed, 2)
    rng = Random(f"moving-catch-{pair}")
    rates = (5.0, 11.0) if not pair else (rng.uniform(4.85, 6.8), rng.uniform(9.2, 13.1))
    return round(rates[order ^ rng.randrange(2)], 3)


def _track():
    parts = ""
    for sign in (-1, 1):
        y = Y + sign * 48
        parts += box(50.5, y, 4, 401, 16, 8, "catch_rail")
        parts += box(50.5, y + sign * 14, 3, 401, 12, 6, "catch_stop")
        for x in range(-140, 241, 10):
            parts += box(
                x, y + sign * 14, 6.05, 1, 10 if x % 50 == 0 else 5, 0.1, "catch_index", paint=True
            )
        parts += box(114, y + sign * 14, 6.06, 3, 12, 0.12, "catch_finish", paint=True)
        for x in (-142, 243):
            parts += box(x, y, 15, 14, 15, 14, "catch_stop")
            parts += (
                f'<geom type="cylinder" size=".0035 .0004" material="catch_rail" mass="0" '
                f'pos="{mm(x, y, 22.4)}" contype="0" conaffinity="0"/>'
            )
            parts += box(x, y, 22.85, 5, 1, 0.1, "catch_stop", paint=True)
    return f'<body name="track">{parts}</body>'


def _guard(start):
    # Open ribs leave the front carriage stripe in view. The clear slot
    # between them is too small for the 32 mm foot.
    parts = box(-131, Y, 46, 12, 160, 6, "catch_rail")
    for sign in (-1, 1):
        y = Y + sign * 74
        parts += box(-131, y, 21.5, 12, 12, 43, "catch_stop")
        parts += box(-78.5, Y + sign * 14, 46, 93, 10, 6, "catch_rail")
        parts += box(-35, Y + sign * 14, 49.05, 6, 10, 0.1, "catch_shoe", paint=True)
        parts += box(start, Y + sign * 62, 6.06, 3, 12, 0.12, "teal", paint=True)
        parts += (
            f'<geom type="cylinder" size=".0035 .0004" material="catch_stop" mass="0" '
            f'pos="{mm(-131, y, 49.4)}" contype="0" conaffinity="0"/>'
        )
    return f'<body name="loading_guard">{parts}</body>'


def _shoe(cable):
    return catch_rail.shoe() if cable else box(0, 0, 15.15, 14, 15, 13.7, "catch_stop", 0.08)


def _loss(resistance, slide):
    return f' frictionloss="{catch_transfer.SLIDE_LOSS[slide]}"' if resistance else ""


def _second_shoe(drag, first, cable, *, resistance=False):
    return (
        f'<body name="second_damper" pos="{mm(31, Y + 48, 0)}">'
        f'<joint name="second_dashpot" type="slide" axis="1 0 0" range="0 .198" '
        f'damping="{drag - first:.4f}"{_loss(resistance, 2)}/>'
        f"{_shoe(cable)}</body>"
    )


def _cart(width, drag, attachment, *, resistance=False):
    # The carriage hits a separate dashpot shoe after 6 mm of free travel.
    # While parked, neither its pose nor its contact forces depend on the damper.
    # Model the receiving face separately from the rigid base. Approximately
    # 1 mm of solver compression on landing stays inside the 3 mm liner.
    parts = box(0, 0, 20.5, 76, 80, 3, "catch_stop", 0.018).replace(
        "<geom ", '<geom name="deck_liner" '
    )
    parts += box(0, 0, 15.5, 76, 80, 7, "catch_cup", 0.157)
    parts += box(48, 0, 9, 40, 20, 8, "catch_stop", 0.013)
    for s in (-1, 1):
        parts += box(0, s * 48, 15.15, 68, 16, 13.7, "catch_cup", 0.057)
        parts += box(0, s * 48, 22.1, 3, 15, 0.2, "catch_index", paint=True)
        parts += box(s * (width + 6) / 2, 0, 31, 6, width + 12, 18, "catch_cup", 0.0245)
        parts += box(0, s * (width + 6) / 2, 31, width, 6, 18, "catch_cup", 0.0245)
    spring = "" if attachment else 'stiffness=".85" springref=".45" '
    return (
        f'<body name="carriage" pos="{mm(-84, Y, 0)}">'
        '<joint name="travel" type="slide" axis="1 0 0" range="0 .265" '
        f'{spring}damping="1"{_loss(resistance, 0)}/>'
        f'{parts}{attachment}</body><body name="damper" pos="{mm(-37, Y - 48, 0)}">'
        f'<joint name="dashpot" type="slide" axis="1 0 0" range="0 .266" '
        f'damping="{drag - 1:.4f}"{_loss(resistance, 1)}/>'
        f"{_shoe(bool(attachment))}</body>"
    )


def _latch():
    pieces = box(0, 0, 0, 32, 32, 16, "catch_shoe", 0.135)
    pieces += box(0, 0, 25, 16, 16, 34, "catch_shoe", 0.042)
    pieces += box(0, 0, 60, 40, 30, 36, "catch_latch", 0.039)
    pieces += box(0, 0, 78.1, 36, 26, 0.2, "catch_stop", paint=True)
    return f'<body name="latch" pos="{mm(0, Y, 8)}"><freejoint name="payload"/>{pieces}</body>'


class Ride:
    """Observe the physical release, entry and deck contact between motor commands."""

    def __init__(self, trial, level, observer):
        d = trial.data
        self.payload = d.body("latch")
        self.cup = d.body("carriage")
        self.speed = d.joint("travel").qvel
        self.shoe = d.body("damper").id
        self.floor = trial.model.geom("deck_liner").id
        # The scoring gate coincides with the painted marks on this rig.
        m = trial.model
        guard = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "loading_guard")
        self.chute = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "chute")
        self.trigger = None
        self.shutter_closed = False
        self.frames = []
        self.exposure_ticks = tuple(round(s / trial.dt) for s in trial.design.exposure_times)
        self.start = -np.inf
        if guard >= 0:
            marks = (m.geom_bodyid == guard) & (m.geom_matid == m.material("teal").id)
            self.start = float(m.geom_pos[marks, 0].item(0) * 1000)
        rear = mj.mj_name2id(trial.model, mj.mjtObj.mjOBJ_BODY, "second_damper")
        self.moving = (self.cup.id, self.shoe, rear)
        self.clearance = (32, 28, 24)[level - 1]
        if self.chute >= 0:
            self.clearance = (28, 24, 20)[level - 1]
        self.observer = observer
        self.force = np.zeros(6)
        self.lifted = False
        self.above = False
        self.entry = self.landing = None
        self.peak = 0.0
        self.positions = []

    def sample(self):
        self.positions.append(round(float(self.cup.xpos[0] * 1000), 3))

    def __call__(self, trial):
        m, d = trial.model, trial.data
        x = self.cup.xpos[0] * 1000
        rot = self.payload.xmat.reshape(3, 3)
        extent = abs(rot) @ [16, 16, 8]
        bottom = self.payload.xpos[2] * 1000 - extent[2]
        if self.chute >= 0:
            # Trigger on stop displacement, independently of carriage speed.
            if self.trigger is None and (
                bottom > 13 or np.linalg.norm(self.payload.xpos[:2] * 1000 - [0, Y]) > 3
            ):
                self.trigger = trial.ticks
            if self.trigger is not None:
                self.shutter_closed = (trial.ticks - self.trigger) * trial.dt >= OBSERVATION_SECONDS
                # Sample the simulator clock even inside a batched command.
                # Render copies only when the policy next requests images.
                elapsed = trial.ticks - self.trigger
                if elapsed in self.exposure_ticks:
                    frame = SimpleNamespace(
                        model=m,
                        design=trial.design,
                        data=copy(d),
                        used=trial.used,
                        ticks=trial.ticks,
                    )
                    self.frames.append(frame)
        self.lifted |= bool(bottom > 15)
        # A finger touching a stationary rail is independent of the load.
        held = 0.0
        if trial.force > 0.05:
            for i, (a, b) in enumerate(d.contact.geom):
                if self.payload.id not in (m.geom_bodyid[a], m.geom_bodyid[b]):
                    continue
                if m.geom_contype[a] == 16 or m.geom_contype[b] == 16:
                    mj.mj_contactForce(m, d, i, self.force)
                    held += self.force[0]
        if self.above and bottom <= 40:
            dx = (self.payload.xpos - self.cup.xpos)[:2] * 1000
            margin = self.clearance - np.max(abs(dx) + extent[:2])
            if x < self.start:
                trial.error = trial.error or "early_catch"
            elif self.entry is not None or held > 0.05 or margin < 0 or self.speed[0] < 0.01:
                trial.error = trial.error or "missed_cup"
            else:
                self.entry = {
                    "command": trial.used,
                    "cup_x_mm": round(float(x), 3),
                    "margin_mm": round(float(margin), 3),
                    "speed_mm_s": round(float(self.speed[0] * 1000), 3),
                }
        self.above = bool(bottom > 40)
        floor_n = 0.0
        for i, (a, b) in enumerate(d.contact.geom):
            left, right = m.geom_bodyid[a], m.geom_bodyid[b]
            if self.chute >= 0 and self.chute in (left, right):
                trial.error = trial.error or "chute_contact"
            if left not in self.moving and right not in self.moving:
                continue
            if m.geom_contype[a] == 16 or m.geom_contype[b] == 16:
                trial.error = trial.error or "hand_on_carriage"
            if self.payload.id not in (left, right):
                continue
            mj.mj_contactForce(m, d, i, self.force)
            if (
                (self.lifted or x > -82)
                and self.force[0] > 0.05
                and (held > 0.05 or self.entry is None)
            ):
                trial.error = trial.error or "blocked_carriage"
            if self.floor in (a, b):
                floor_n += self.force[0]
        self.peak = max(self.peak, floor_n)
        if self.landing is None:
            if x > 114:
                trial.error = trial.error or "late_catch"
            elif self.entry is not None and floor_n > 0.1:
                self.landing = {"command": trial.used, "cup_x_mm": round(float(x), 3)}
        if self.observer:
            self.observer(trial)

    def result(self):
        return {
            "cup_after_command_mm": self.positions,
            "entry": self.entry,
            "landing": self.landing,
            "peak_deck_n": round(float(self.peak), 4),
        }


def build(slug, seed, level):
    if (
        slug != "moving-catch"
        or type(seed) is not int
        or seed < 0
        or type(level) is not int
        or level not in (1, 2, 3)
    ):
        raise ValueError("Invalid task, seed or level")
    index = chute_index(seed)
    chute = index is not None
    burst = chute and seed >= BURST
    width = ((56, 48, 40) if chute else (64, 56, 48))[level - 1]
    drag = damping(seed)
    staged = seed >= SECOND_STAGE
    cable = seed >= CABLE
    case = history_case(seed)
    variable = catch_transfer.variable(seed)
    resistance = catch_transfer.resistance(seed)
    port = case[2] if variable else 74
    first = case[0] if case else 6.5 if staged else drag
    start = 28 if seed >= TRANSFER else 20 if staged else -15
    duration = 900
    if case:
        start, duration = (40, 2450) if seed < CABLE + 4 else (58, 2000)
    guides, attachment, tendons = catch_rail.returns(Y) if cable else ("", "", "")
    world = _track() + _cart(width, first, attachment, resistance=resistance) + _latch() + guides
    if seed >= GUARDED:
        world += _guard(start)
    if staged:
        world += _second_shoe(drag, first, cable, resistance=resistance)
    if chute:
        world += catch_rail.chute(Y, high_contrast=burst, port=port if variable else None)
    skills = {"lift": lift(0, Y, 68)}
    for x in range(-80, 121, 20):
        skills[f"drop{x}"] = [
            (x, Y, 120, 34, duration),
            (x, Y, 120, 68, 310),
            (x, Y, 195, 68, 1000),
        ]
    target = round(-84 + 450 * (1 - np.exp(-0.85 * 2.6 / drag)) + 2)
    route = [(target, Y, 120, 34, duration), (target, Y, 120, 68, 310), (target, Y, 195, 68, 1000)]
    if staged:
        target = case[2] if case else round(366 - 376 * np.exp(-0.85 * 2.12 / drag))
        route = [(0, Y, 195, 34, 600)] + [(target, *p[1:]) for p in route]
    if chute:
        ms = (
            catch_transfer.reference_ms(*case, resistance=resistance)
            if variable
            else _TRANSFERS[index]
        )
        route = [
            route[0],
            (port, Y, 120, 34, ms),
            (port, Y, 120, 68, 310),
            (port, Y, 195, 68, 1000),
        ]

    def observe(d):
        return {
            "handle": (xyz(d, "latch") + 60 * d.body("latch").xmat[2::3]).round(1).tolist(),
            "cup_x_mm": round(float(xyz(d, "carriage")[0]), 1),
        }

    def grade(d):
        latch = d.body("latch")
        rotation = latch.xmat.reshape(3, 3)
        rel = xyz(d, "latch") - xyz(d, "carriage")
        extent = abs(rotation[:2]) @ [16, 16, 8]
        speed = float(d.joint("travel").qvel[0])
        if (
            speed < 0.01
            or np.max(abs(rel[:2]) + extent) > width / 2 + 0.05
            or abs(rel[2] - 30) > 0.25
            or rotation[2, 2] < 0.999
            or np.linalg.norm(d.joint("payload").qvel[:3] - [speed, 0, 0]) > 0.004
            or np.linalg.norm(d.joint("payload").qvel[3:]) > 0.08
        ):
            return False
        load = reactions(d, "latch", ("carriage",), face="catch_shoe")["carriage"]
        return abs(load / (-d.model.opt.gravity[2] * d.model.body("latch").mass[0]) - 1) < 0.02

    dynamics = (
        "rest X=366. Total drag after the first shoe engages is 6.5 N s/m. A second dashpot "
        "with an 80 g shoe engages on the far rail when the cup reaches X=-10. Total drag then "
        "changes to an unknown 6.6 to 16 N s/m. Observe motion after this second engagement. "
        if staged
        else "rest X=366, total drag 4.85 to 13.1 N s/m after engagement. "
    )
    if case:
        dynamics = (
            "rest X=366. Two cables supply the spring force. Total drag after the first shoe "
            "engages is unknown between 2.6 and 8 N s/m. A second dashpot with an 80 g shoe "
            "engages at cup X=-10. Total drag then increases to between 7.8 and 19.5 N s/m. "
            "The same location can correspond to different speeds. Estimate motion over time. "
        )
    if variable:
        dynamics = (
            "rest X=366. Two cables supply the spring force. Total drag after the first shoe "
            "engages is between 5 and 7.5 N s/m. A second 80 g shoe engages at cup X=-10. "
            "Total drag then increases to between 8 and 17 N s/m. Estimate motion over time. "
        )
    if resistance:
        dynamics += (
            "The carriage also has 10 mN of dry sliding resistance. "
            "Each shoe adds 2 mN of dry resistance once engaged. "
        )
    prompt = (
        "Lift the orange stop and drop it upright into the moving blue cup. Units mm. "
        "Grip at (0,-65,68). The 32 x 32 x 16 brass foot rests on the table and blocks a "
        "spring carriage. When the foot clears Z=13 the cup starts moving from X=-84 "
        "toward +X at Y=-65. A hidden dashpot engages after 6 mm. Measure its motion after lifting. "
        "The empty carriage is 400 g and the damper shoe 80 g. Spring stiffness 0.85 N/m, "
        f"{dynamics}"
        f"The cup has a {width} mm square opening, floor Z=22 and rim Z=40. "
        "Release above the rim with the entire foot inside the opening on descent. Land on the "
        "liner before the cup center passes the red marks at X=114. Do not touch the carriage with the hand "
        "or brake it with the stop. Withdraw and let the cup carry the stop for 250 ms at >=10 mm/s. "
        "Every command includes an extra 300 ms hold. Simulation pauses during decisions. "
        "The first view looks down at 45 degrees from (50,-610,610) with a 32 degree vertical field. "
        "Front view at (50,-720,114) looks along (0,.994,-.11) with 39 degree vertical field of view, +X right. "
        "White stripes mark cup center. Ruler ticks are 10 mm apart, long every 50 mm."
    )
    if seed >= GUARDED:
        prompt += (
            " A fixed metal guard covers the start up to X=-32 at Z=43 to 49. "
            "The foot may only descend through rim height after the cup center reaches "
            f"the green marks at X={start}."
        )
    if chute:
        location = (
            "on Y=-65. Read its X from the two dark center lines on the lid, "
            "between X=68 and 88. The first long tick on the lid is X=50"
            if variable
            else "centered at (74,-65)"
        )
        prompt += (
            " A fixed metal lid spans X=42 to 212, Z=43 to 49. Drop vertically through"
            f" the 36 mm square port {location}. The shaft exits along a 22 mm slot."
            " Any contact with the lid fails. All cameras stop updating 2.30 s after the foot"
            " clears Z=13 or moves laterally by 3 mm, whichever comes first. After that,"
            " estimate arrival from earlier images. Joint and finger sensors stay live."
        )
    if burst:
        prompt += (
            " The trigger switches all cameras from live view to exactly two exposures at"
            " 1240 and 2140 ms after trigger. You may receive these later. Extra commands"
            " cannot request intermediate pictures. Use the timestamps to predict the drop."
        )
    return Design(
        prompt,
        world,
        skills,
        ["lift", "intercept"],
        observe,
        grade,
        3,
        assets=ASSETS,
        substeps=4,
        reference_skills={**skills, "intercept": route},
        cameras=CAMERAS,
        tendons=tendons,
        remember_inspection=bool(case),
        warmup_fill=bool(case),
        exposure_times=EXPOSURES if burst else (),
        template_hint="Drop templates span X in 20 mm steps. Adjust position and timing.",
    )
