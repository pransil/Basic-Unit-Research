"""World tiers as MJCF, loaded identically by MuJoCo and Genesis.

T1 table-v2 : 10 mixed objects, 1 arm (6 hinges), walls            -- next world version
T2 room     : 40 objects, 2 towers of 4, 2 arms                     -- unknown actors + stacking
T3 stress   : 120 objects, 4 towers of 5, 4 arms                    -- headroom
"""

import numpy as np

TIERS = {
    "T1": dict(n=10, towers=0, tower_h=0, arms=1, half=0.6),
    "T2": dict(n=40, towers=2, tower_h=4, arms=2, half=1.0),
    "T3": dict(n=120, towers=4, tower_h=5, arms=4, half=1.6),
}
SHAPES = [
    'type="box" size=".03 .03 .03"',
    'type="sphere" size=".035"',
    'type="capsule" size=".025 .03"',
    'type="cylinder" size=".035 .03"',
]


def arm(i, x, y):
    """6-hinge arm on a fixed base: capsule links, position actuators."""
    links, close = "", ""
    axes = ["0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "0 0 1"]
    for j, ax in enumerate(axes):
        z = 0.12 if j == 0 else 0.1
        links += (
            f'<body name="a{i}l{j}" pos="0 0 {z}"><joint name="a{i}j{j}" type="hinge" axis="{ax}" range="-2 2" damping="0.5"/>'
            f'<geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.02" mass="0.3"/>'
        )
        close += "</body>"
    return f'<body name="arm{i}" pos="{x} {y} 0"><geom type="cylinder" size=".05 .02" pos="0 0 .02"/>{links}{close}</body>'


def mjcf(tier, seed=0):
    c = TIERS[tier]
    rng = np.random.default_rng(seed)
    h = c["half"]
    bodies, k = [], 0
    side = int(np.ceil(np.sqrt(c["n"])))
    g = np.linspace(-h + 0.15, h - 0.15, side)
    for i in range(c["n"]):
        x, y = g[i % side] + rng.uniform(-0.02, 0.02), g[i // side] + rng.uniform(-0.02, 0.02)
        bodies.append(
            f'<body name="o{k}" pos="{x:.3f} {y:.3f} 0.045"><freejoint/><geom {SHAPES[i % 4]} mass="{rng.uniform(0.12, 0.3):.3f}" friction="{rng.uniform(0.05, 0.3):.3f} 0.005 0.0001"/></body>'
        )
        k += 1
    for _ in range(c["towers"]):
        x, y = rng.uniform(-h + 0.2, h - 0.2, 2)
        for lvl in range(c["tower_h"]):
            bodies.append(
                f'<body name="o{k}" pos="{x:.3f} {y:.3f} {0.031 + 0.0605 * lvl:.4f}"><freejoint/><geom type="box" size=".03 .03 .03" mass="0.2" friction="0.4 0.005 0.0001"/></body>'
            )
            k += 1
    arms_xy = [(h - 0.1, 0), (-h + 0.1, 0), (0, h - 0.1), (0, -h + 0.1)][: c["arms"]]
    arms = "".join(arm(i, x, y) for i, (x, y) in enumerate(arms_xy))
    acts = "".join(
        f'<position joint="a{i}j{j}" kp="20"/>' for i in range(c["arms"]) for j in range(6)
    )
    walls = "".join(
        f'<geom type="box" pos="{x} {y} .05" size="{sx} {sy} .05"/>'
        for x, y, sx, sy in [
            (h + 0.02, 0, 0.02, h),
            (-h - 0.02, 0, 0.02, h),
            (0, h + 0.02, h, 0.02),
            (0, -h - 0.02, h, 0.02),
        ]
    )
    return (
        f'<mujoco model="{tier}"><option timestep="0.002" cone="elliptic"/>'
        f'<default><geom friction="0.01 0.005 0.0001"/></default>'
        f'<worldbody><geom type="plane" size="{h + 0.2} {h + 0.2} .1"/>{walls}{arms}{"".join(bodies)}</worldbody>'
        f"<actuator>{acts}</actuator></mujoco>"
    )


def controls(tier, t):
    """Arm joint targets at world time t (s): smooth sweeps, different per joint."""
    nu = TIERS[tier]["arms"] * 6
    j = np.arange(nu)
    return (1.2 * np.sin(0.7 * t * (1 + 0.3 * (j % 6)) + j)).astype(np.float32)


if __name__ == "__main__":
    import sys

    for t in TIERS:
        open(f"{sys.argv[1]}/{t}.xml", "w").write(mjcf(t))
