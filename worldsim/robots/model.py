"""MuJoCo robot models: loading (robot only, the maker's floor and lights stripped), a standing pose, forward kinematics
and damped-least-squares inverse kinematics with joint limits.
"""
import functools
import json
import os

import mujoco
import numpy as np

from .registry import load_registry, robot_path


def load_spec(rid, which="visual"):
    """MjSpec of the robot alone: the world-body geoms (floor planes), lights and cameras of the maker's file go."""
    path = robot_path(rid, which)
    spec = mujoco.MjSpec.from_file(path)
    # absolute asset paths, so the spec still compiles once attached to a scene or written out with to_xml()
    base = spec.modelfiledir or os.path.dirname(path)
    for items, sub in ((spec.meshes, spec.meshdir), (spec.textures, spec.texturedir), (spec.hfields, "")):
        for it in items:
            if it.file and not os.path.isabs(it.file):
                it.file = os.path.normpath(os.path.join(base, sub or "", it.file))
    spec.meshdir = spec.texturedir = ""
    spec.option.timestep = 0.002  # the scenes' rate; avoids attach conflicts with makers' files (X1 uses 0.001)
    wb = spec.worldbody
    for g in list(wb.geoms):
        spec.delete(g)
    for li in list(wb.lights):
        spec.delete(li)
    return spec


def _locomotion_default(rid):
    """Default joint angles of a maker's walking policy (joint order of the physics model)."""
    r = load_registry()[rid]
    if r["locomotion"].get("type") != "unitree_rl_gym":
        return None
    import yaml
    with open(robot_path(rid, r["locomotion"]["config"])) as f:
        return np.array(yaml.safe_load(f)["default_angles"], dtype=float)


class RobotModel:
    """One robot, base fixed or free. Joint-space helpers work on the actuated hinge/slide joints."""

    def __init__(self, rid, which="visual"):
        self.rid = rid
        self.entry = load_registry()[rid]
        self.spec = load_spec(rid, which)
        self.m = self.spec.compile()
        self.d = mujoco.MjData(self.m)
        self.free = self.m.njnt > 0 and int(self.m.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
        moving = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        self.joints = [j for j in range(self.m.njnt) if int(self.m.jnt_type[j]) in moving]
        self.joint_names = [self.m.joint(j).name for j in self.joints]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.joints])
        self.dadr = np.array([self.m.jnt_dofadr[j] for j in self.joints])
        lim = self.m.jnt_limited[self.joints].astype(bool)
        rng = self.m.jnt_range[self.joints]
        self.lo = np.where(lim, rng[:, 0], -np.inf)
        self.hi = np.where(lim, rng[:, 1], np.inf)

    # ------------------------------------------------------------------ poses
    def home(self):
        """qpos of a standing pose with the lowest foot point on z = 0, facing +x, at the origin."""
        m, d = self.m, self.d
        names = [m.key(i).name for i in range(m.nkey)]
        key = next((n for n in ("home", "home_default", "stand") if n in names), None)
        if key is not None:
            q = m.key(key).qpos.copy()
        else:
            q = m.qpos0.copy()
            dflt = _locomotion_default(self.rid) if m.nu == len(self.joints) else None
            if dflt is not None and len(dflt) == len(self.joints):
                q[self.qadr] = dflt
            elif dflt is not None:  # visual model with more joints: match the leg joints by name
                phys = RobotModel(self.rid, "physics")
                for n, v in zip(phys.joint_names, dflt):
                    if n in self.joint_names:
                        q[self.qadr[self.joint_names.index(n)]] = v
        if self.free:
            q[0:2] = 0.0
            q[3:7] = [1, 0, 0, 0]
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            q[2] -= self.lowest_point()
        return q

    def lowest_point(self):
        """Lowest z of any robot geom (bounding spheres of meshes refined by their vertices)."""
        m, d = self.m, self.d
        z = np.inf
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0:
                continue
            if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                z = min(z, w[:, 2].min())
            else:
                aabb = m.geom_aabb[g].reshape(2, 3)  # center, half-size in the geom frame
                R = d.geom_xmat[g].reshape(3, 3)
                c = d.geom_xpos[g] + R @ aabb[0]
                z = min(z, c[2] - np.abs(R[2]) @ aabb[1])
        return float(z)

    def height(self):
        """Standing height [m]: top of the highest geom with the home pose on the floor."""
        m, d = self.m, self.d
        d.qpos[:] = self.home()
        mujoco.mj_forward(m, d)
        top = -np.inf
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0:
                continue
            aabb = m.geom_aabb[g].reshape(2, 3)
            R = d.geom_xmat[g].reshape(3, 3)
            c = d.geom_xpos[g] + R @ aabb[0]
            top = max(top, c[2] + np.abs(R[2]) @ aabb[1])
        return float(top)

    def mass(self):
        return float(self.m.body_subtreemass[1])

    # ------------------------------------------------------------------ kinematics
    def fk(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d

    def body_pose(self, name, qpos=None):
        if qpos is not None:
            self.fk(qpos)
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xquat[b].copy()

    def tool_offset(self, body, qpos=None):
        """A hand's working point in `body`'s frame: the centre of the geoms of the body and everything below it
        (the palm/fingers), so IK puts the middle of the hand -- not the wrist joint -- on a target."""
        m, d = self.m, self.d
        self.fk(self.home() if qpos is None else qpos)
        mujoco.mj_forward(m, d)
        b = m.body(body).id
        sub = {b}
        for i in range(b + 1, m.nbody):
            if m.body_parentid[i] in sub:
                sub.add(i)
        pts = [d.geom_xpos[g] for g in range(m.ngeom) if m.geom_bodyid[g] in sub]
        if not pts:
            return np.zeros(3)
        R = d.xmat[b].reshape(3, 3)
        return R.T @ (np.mean(pts, 0) - d.xpos[b])

    def point(self, body, offset):
        b = self.m.body(body).id
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(offset)

    def ik(self, targets, qpos, joints=None, iters=100, damping=1e-2, tol=2e-3, rot_weight=0.3, step=0.8,
           offsets=None):
        """Damped least squares. targets: {body: (pos[3], quat_wxyz[4] or None)} in world coordinates; offsets:
        {body: point in the body frame} to put on the target instead of the body origin (see tool_offset).
        joints: names of the joints IK may move (default: every non-root joint). The base stays where qpos puts it.
        Returns (qpos, max position error [m])."""
        m, d = self.m, self.d
        offsets = offsets or {}
        q = qpos.copy()
        sel = np.arange(len(self.joints)) if joints is None else np.array([self.joint_names.index(j) for j in joints])
        cols, qa = self.dadr[sel], self.qadr[sel]
        lo, hi = self.lo[sel], self.hi[sel]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        err = np.inf
        for _ in range(iters):
            self.fk(q)
            rows, es, perr = [], [], 0.0
            for name, (p, quat) in targets.items():
                b = m.body(name).id
                pt = self.point(name, offsets.get(name, np.zeros(3)))
                mujoco.mj_jac(m, d, jp, jr, pt, b)
                e = np.asarray(p) - pt
                perr = max(perr, float(np.linalg.norm(e)))
                rows.append(jp[:, cols].copy())
                es.append(e)
                if quat is not None:
                    dq = np.zeros(3)
                    qc = np.zeros(4)
                    mujoco.mju_negQuat(qc, d.xquat[b])
                    qe = np.zeros(4)
                    mujoco.mju_mulQuat(qe, np.asarray(quat, dtype=float), qc)
                    mujoco.mju_quat2Vel(dq, qe, 1.0)
                    rows.append(rot_weight * jr[:, cols].copy())
                    es.append(rot_weight * dq)
            err = perr
            if err < tol:
                break
            J, e = np.vstack(rows), np.concatenate(es)
            dqv = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(J.shape[0]), e)
            q[qa] = np.clip(q[qa] + step * dqv, lo, hi)
        return q, err


@functools.lru_cache(maxsize=None)
def robot_model(rid, which="visual"):
    return RobotModel(rid, which)


def summary(rid):
    """Height, mass and joint count of both models, for tests and the README table."""
    out = {}
    for which in ("physics", "visual"):
        rm = RobotModel(rid, which)
        out[which] = {"height": round(rm.height(), 3), "mass": round(rm.mass(), 1), "joints": len(rm.joints)}
    return out


if __name__ == "__main__":
    from .registry import available
    print(json.dumps({rid: summary(rid) for rid in available()}, indent=1))
