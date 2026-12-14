"""Interactive free-body placement from a repeatable, pre-settled scene."""

import time
from copy import copy

import mujoco as mj
import numpy as np

H = 2**-0.5
UP = (1, 0, 0, 0)
DISH = ("kitchen-plate", (0.5, -0.5, 0.5, 0.5), 0.05)
BOOK = ("book1", UP, 0.01)
SNACK = ("pringles", (H, H, 0, 0), 0.07)
# Body, release orientation (wxyz), extra height in meters.
DROPS = {
    "White rack": ("kitchen-plate", (H, 0, H, 0), 0.01),
    "Black rack": DISH,
    "Small rack": DISH,
    "Bookshelf": BOOK,
    "Dense bookshelf": BOOK,
    "Small bookshelf": BOOK,
    "Books by genre": ("book1", UP, 0.04),
    "Books and glass": ("book1", UP, 0.04),
    "Category shelf": SNACK,
    "Category trays": SNACK,
    "Fruit": ("ycb-apple", UP, 0.08),
    "Can and trays": ("pr_cokeCan", (0.5, 0.5, 0.5, 0.5), 0.08),
}


class Placement:
    def __init__(self, name, model, data):
        self.model = model
        target, self.quat, self.lift = DROPS[name]
        self.body = model.body(target).id
        joint = model.body(target).jntadr[0]
        assert model.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE
        self.q = model.jnt_qposadr[joint]
        self.v = model.jnt_dofadr[joint]
        self.base = copy(data)
        self.base.ctrl[:6] = data.qpos[:6]
        # Keep the release object clear of the props while they settle.
        self.base.qpos[self.q : self.q + 3] = [-10, -10, 50]
        if name == "Books by genre":
            # The recorded glasses overlap on the top tier. Stand them on
            # the unused middle shelf, leaving the book targets clear.
            shelf = self.base.xpos[model.body("shelf_row2").id]
            for glass, dy in [("obj_wine_01", -0.175), ("obj_wine_02", -0.05)]:
                q = model.jnt_qposadr[model.body(glass).jntadr[0]]
                # Shelf half thickness 5 mm, glass origin 91.1 mm above foot.
                self.base.qpos[q : q + 3] = shelf + [0, dy, 0.0965]
                self.base.qpos[q + 3 : q + 7] = UP
        seconds = 20 if name == "Books by genre" else 2
        mj.mj_step(model, self.base, nstep=round(seconds / model.opt.timestep))
        self.steps = round(1 / 30 / model.opt.timestep)

    def release(self, xyz):
        m = self.model
        d = copy(self.base)
        d.qpos[self.q : self.q + 3] = xyz + [0, 0, self.lift]
        d.qpos[self.q + 3 : self.q + 7] = self.quat
        d.qvel[self.v : self.v + 6] = 0
        d.qacc_warmstart[:] = 0
        mj.mj_forward(m, d)
        return d

    def clear(self, xyz):
        d = self.release(xyz)
        hits = (self.model.geom_bodyid[d.contact.geom] == self.body).any(axis=1)
        return not np.any(hits & (d.contact.dist < -1e-5))

    def drop(self, xyz, show=None, *, pace=True):
        m = self.model
        d = self.release(xyz)
        start = time.monotonic()
        if show:
            show(d)
        still = 0
        for frame in range(150):
            mj.mj_step(m, d, nstep=self.steps)
            mj.mj_forward(m, d)
            if show:
                # Slow the initial fall to make first contact visible.
                elapsed = (
                    (frame + 1 + min(frame + 1, 12) * 2) * self.steps * m.opt.timestep
                )
                if pace:
                    time.sleep(max(0, start + elapsed - time.monotonic()))
                show(d)
            v = d.qvel[self.v : self.v + 6]
            touching = np.any(
                (m.geom_bodyid[d.contact.geom] == self.body).any(axis=1)
                & (d.contact.efc_address >= 0)
            )
            quiet = np.linalg.norm(v[:3]) < 0.01 and np.linalg.norm(v[3:]) < 0.1
            still = (
                still + 1 if touching and quiet and d.xpos[self.body, 2] > 0.70 else 0
            )
            if still >= 10 and frame >= 29:
                return d, True
        return d, False
