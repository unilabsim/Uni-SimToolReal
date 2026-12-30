"""UniLab configuration and MJWarp model checks shared by training and validation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from threading import RLock, get_ident

import mujoco as mj
import numpy as np
from unilab.base.entity import EntityCfg
from unilab.base.scene import SceneCfg

from .catalog import DT, OBJECT, ROBOT_ROOT, TABLE, TIPS, TRACK, Bucket, Catalog

_build_lock = RLock()


@contextmanager
def model_options():
    """Keep graph ownership in the task for the lifetime of these backends.

    UniLab 1.8.1 does not forward the graph switch to UniSim. Scope the
    adapter to the construction thread and restore it on every exit.
    """
    from unilab.base import backend_factory

    with _build_lock:
        owner = get_ident()
        upstream = backend_factory.unisim

        class EagerBackend:
            def __getattr__(self, key):
                return getattr(upstream, key)

            def create_backend(self, name, *args, **kwargs):
                if get_ident() != owner or name != "mjwarp":
                    return upstream.create_backend(name, *args, **kwargs)
                kwargs.update(
                    mjwarp_enable_internal_cuda_graphs=False, mjwarp_skip_intermediate_sensors=False
                )
                sim = upstream.create_backend(name, *args, **kwargs)
                try:
                    flags = sim.get_tensor_runtime_diagnostics()["cuda_graph"]
                    if flags.requested or flags.enabled:
                        raise RuntimeError("Expected a backend without nested graphs")
                    return sim
                except BaseException:
                    sim.close()
                    raise

        backend_factory.unisim = EagerBackend()
        try:
            yield
        finally:
            backend_factory.unisim = upstream


@dataclass(frozen=True)
class Capacity:
    contacts: int = 256
    constraints: int = 768
    ccd: int | None = 160
    sparse: int | None = 12288
    epa_horizon: int = 48

    def __post_init__(self):
        if min(self.metadata().values()) <= 0:
            raise ValueError("Solver capacities must be positive")
        if self.ccd is not None and self.ccd > self.contacts:
            raise ValueError("The CCD pool cannot exceed the contact pool")

    def metadata(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    @contextmanager
    def bind(self):
        """Supply two MJWarp 4.2 make_data options missing in UniSim 2.13.

        Only the constructing thread sees the extra keywords. No tensor is
        replaced after creation or resized while a graph holds its address.
        """
        if self.ccd is None and self.sparse is None:
            yield
            return
        import mujoco_warp as mjw

        with _build_lock:
            owner = get_ident()
            make_data = mjw.make_data
            called = False

            def allocate(*args, **kwargs):
                nonlocal called
                if get_ident() != owner:
                    return make_data(*args, **kwargs)
                if (kwargs.get("nconmax"), kwargs.get("njmax")) != (
                    self.contacts,
                    self.constraints,
                ):
                    raise RuntimeError("Unexpected MJWarp allocation contract")
                data = make_data(*args, nccdmax=self.ccd, njmax_nnz=self.sparse, **kwargs)
                if (self.ccd and data.naccdmax != data.nworld * self.ccd) or (
                    self.sparse and data.njmax_nnz != self.sparse
                ):
                    raise RuntimeError("MJWarp ignored the requested storage limits")
                called = True
                return data

            mjw.make_data = allocate
            try:
                yield
                if not called:
                    raise RuntimeError("UniSim did not use the expected make_data entry point")
            finally:
                mjw.make_data = make_data

    def kwargs(self):
        return dict(
            mjwarp_nconmax=self.contacts,
            mjwarp_njmax=self.constraints,
            mjwarp_overflow_check_interval=1,
        )


def scene(catalog: Catalog, bucket: Bucket) -> SceneCfg:
    joints = tuple(catalog.robot["joints"])
    names = tuple(catalog.robot["properties"][j]["actuator"] for j in joints)
    entities = {
        "robot": EntityCfg(
            root_body_name=ROBOT_ROOT,
            body_names=TRACK[:-1],
            joint_names=joints,
            actuator_names=names,
        ),
        "object": EntityCfg(
            root_body_name=OBJECT, body_names=(OBJECT,), joint_names=(), actuator_names=()
        ),
        "table": EntityCfg(body_names=(TABLE,)),
    }
    return SceneCfg(
        model_file=str(bucket.sources[0]),
        default_keyframe_name="dextoolbench_home" if bucket.name == "mesh" else "home",
        fixed_variant_plan=bucket.plan() if bucket.name != "mesh" else None,
        entities=entities,
        tracked_body_names=(ROBOT_ROOT, *TRACK, TABLE),
    )


def set_convex_block(sim):
    """Set the per-model launch dimension before whole-step capture."""
    graph = sim.get_tensor_runtime_diagnostics()["cuda_graph"]
    m = sim.mjwarp_native_handles().device_model
    if graph.enabled or graph.requested or m.block_dim.convex_ccd != 64:
        raise ValueError("Set the 32-thread option once, before any internal graph capture")
    m.block_dim = replace(m.block_dim, convex_ccd=32)


def verify_robot(model: mj.MjModel, catalog: Catalog, *, evaluation=False):
    if (model.nq, model.nv, model.nu, model.nexclude, model.nmocap) != (
        36,
        35,
        29,
        35,
        int(not evaluation),
    ):
        raise ValueError("Unexpected scene layout")
    if model.joint("object_root_joint").qposadr[0] != 29:
        raise ValueError("Expected a trailing object free joint")
    if (
        model.opt.timestep,
        model.opt.iterations,
        model.opt.ls_iterations,
        model.opt.solver,
        model.opt.cone,
        model.opt.integrator,
        model.opt.impratio,
    ) != (
        DT,
        100,
        50,
        mj.mjtSolver.mjSOL_NEWTON,
        mj.mjtCone.mjCONE_ELLIPTIC,
        mj.mjtIntegrator.mjINT_IMPLICITFAST,
        10,
    ):
        raise ValueError("Physical settings differ from the validated MJWarp setup")
    np.testing.assert_array_equal(model.opt.gravity, [0, 0, -9.81])
    np.testing.assert_array_equal(model.body(ROBOT_ROOT).pos, [0, 0.8, 0])
    home = np.array(catalog.robot["home"])
    if evaluation:
        home[[1, 3]] += np.deg2rad([-10, 10])
    np.testing.assert_allclose(model.key_qpos[0, :29], home, rtol=0, atol=1e-8 if evaluation else 0)
    np.testing.assert_array_equal(model.geom("table_box").size, [0.2375, 0.2, 0.15])
    for i, name in enumerate(catalog.robot["joints"]):
        info = catalog.robot["properties"][name]
        if (
            model.joint(name).id != i
            or model.actuator(info["actuator"]).id != i
            or model.actuator_trnid[i, 0] != i
        ):
            raise ValueError(f"Joint or actuator order mismatch at {name}")
        for actual, expected in (
            (model.jnt_range[i], info["range"]),
            (model.actuator_ctrlrange[i], info["range"]),
            (model.actuator_forcerange[i], info["force"]),
            (model.actuator_gainprm[i, 0], info["kp"]),
            (model.actuator_biasprm[i, 1:3], [-info["kp"], -info["kd"]]),
            (model.dof_armature[i], info["armature"]),
            (model.dof_frictionloss[i], 0.0),
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15, err_msg=name)
    robot_geoms = 0
    for i in np.flatnonzero(model.geom_contype):
        body_id = model.geom_bodyid[i]
        body = model.body(body_id)
        if body.name not in (TABLE, OBJECT, "floor", "world"):
            robot_geoms += 1
            if model.body_gravcomp[body_id] != 1:
                raise ValueError(f"Missing gravity compensation for {body.name}")
        friction = 1.0 if body.name in ("floor", "world") else 1.5 if body.name in TIPS else 0.5
        np.testing.assert_array_equal(model.geom_friction[i, 0], friction)
    if robot_geoms != 34:
        raise ValueError("Robot collision geometry mismatch")


def verify_layout(m, tools: list[dict]):
    """Changing the primitive set can change both CCD dispatch and the sparse inertia."""
    topology = tools[0]["topology"]
    if any(t["topology"] != topology for t in tools):
        raise ValueError("Mixed tool topologies in one physical group")
    if topology == "mesh":
        return
    simple = topology == "box_only"
    if m.nC != (248 if simple else 263) or m.body_simple[m.body(OBJECT).id] != int(simple):
        raise ValueError("Unexpected sparse tool inertia layout")
    np.testing.assert_array_equal(
        m.dof_simplenum[-6:], np.arange(6, 0, -1) if simple else np.zeros(6, dtype=int)
    )


def verify_worlds(handles, tools: list[dict], catalog: Catalog):
    """Read the actual device rows at startup. The CPU model represents only one variant."""
    m = handles.cpu_model
    model = handles.device_model
    verify_robot(m, catalog, evaluation=tools[0]["topology"] == "mesh")
    verify_layout(m, tools)
    obj = m.body(OBJECT).id
    for field, key in (("body_mass", "mass"), ("body_ipos", "com")):
        values = getattr(model, field).numpy()[:, obj]
        expected = np.array([t[key] for t in tools], np.float32)
        np.testing.assert_array_equal(
            np.broadcast_to(values, expected.shape), expected, err_msg=field
        )
    if tools[0]["topology"] == "mesh":
        count = np.count_nonzero((m.geom_bodyid == obj) & (m.geom_contype != 0))
        if count != tools[0]["collisions"]:
            raise ValueError(f"Missing mesh parts {count}")
        return
    inertia = np.array([t["inertia"] for t in tools], np.float32)
    np.testing.assert_array_equal(model.body_inertia.numpy()[:, obj], inertia)
    if np.count_nonzero((m.geom_bodyid == obj) & (m.geom_contype != 0)) != len(tools[0]["parts"]):
        raise ValueError("Unexpected tool collision count")
    for j, part in enumerate(tools[0]["parts"]):
        gid = m.geom("object_" + part["label"] + "_col").id
        kind = mj.mjtGeom.mjGEOM_BOX if part["kind"] == "box" else mj.mjtGeom.mjGEOM_CAPSULE
        if m.geom_type[gid] != kind or m.geom_contype[gid] != 1 or m.geom_conaffinity[gid] != 1:
            raise ValueError("Incorrect tool geometry or contact masks")
        for attr in ("size", "pos", "quat"):
            expected = np.asarray([t["parts"][j][attr] for t in tools], np.float32)
            actual = getattr(model, "geom_" + attr).numpy()[:, gid, : expected.shape[1]]
            np.testing.assert_array_equal(actual, expected, err_msg=attr)
    for field in ("jnt_range", "dof_armature", "geom_friction", "geom_solimp", "geom_solref"):
        actual = getattr(model, field).numpy()
        reference = np.asarray(getattr(m, field), np.float32)
        np.testing.assert_array_equal(
            actual, np.broadcast_to(reference, actual.shape), err_msg=field
        )


def bind_table_height(sim):
    """Give the single, z-only mocap body to the device reset event.

    UniSim 2.13 restores model defaults before refreshing masked kinematics.
    Opt this instance out of that one optional write. The event writes *before*
    commit, so the ordinary masked refresh sees the new height, and UniSim
    still invalidates host playback caches. No model or Warp code is patched.
    """
    import warp as wp

    h = sim.mjwarp_native_handles()
    m = h.cpu_model
    table = m.body(TABLE)
    if (
        m.nmocap != 1
        or m.body_mocapid[table.id] != 0
        or getattr(sim, "_default_mocap_pos_device", None) is None
    ):
        raise RuntimeError("Device table reset needs exactly one UniSim mocap table")
    np.testing.assert_array_equal(table.pos, [0, 0, 0.38])
    np.testing.assert_array_equal(table.quat, [1, 0, 0, 0])
    sim._default_mocap_pos_device = None
    return wp.to_torch(h.device_data.mocap_pos)[:, 0, 2]


@contextmanager
def epa_workspace(model, width: int, *, required=True):
    """Bind the 4.2 convex EPA edge table for warmup and control graph capture.

    MJWarp imports prepare_convex_context into the driver and also calls it
    lazily in the narrow phase. Match the model and host thread at both sites.
    The kernel checks the actual array width. Contact and CCD counts, solver
    iterations, warning flags and all other scratch allocations stay native.
    """
    import mujoco_warp as mjw
    from mujoco_warp._src import collision_convex as convex
    from mujoco_warp._src import collision_driver as driver

    if mjw.__version__ != "4.2.0" or model.nflex or width != 48:
        raise ValueError("Expected MJWarp 4.2.0 rigid geometry and a 48-edge EPA table")
    with _build_lock:
        owner = get_ident()
        prepare = convex.prepare_convex_context
        original = convex.epa_horizon_size
        if driver.prepare_convex_context is not prepare or original(35) != 24:
            raise RuntimeError("MJWarp convex allocation contract changed")
        shapes = []

        def allocate(m, d, ctx, collision_table):
            if m is not model or get_ident() != owner:
                return prepare(m, d, ctx, collision_table)

            def horizon_size(iterations):
                native = original(iterations)
                if get_ident() != owner:
                    return native
                if native > width:
                    raise ValueError("Refusing to reduce the native EPA edge capacity")
                return width

            convex.epa_horizon_size = horizon_size
            try:
                result = prepare(m, d, ctx, collision_table)
            finally:
                convex.epa_horizon_size = original
            if ctx.epa_horizon is not None:
                shape = tuple(ctx.epa_horizon.shape)
                if shape[1] != width or shape[0] <= 0:
                    raise RuntimeError(f"Unexpected MJWarp EPA table shape {shape}")
                shapes.append(shape)
            return result

        convex.prepare_convex_context = driver.prepare_convex_context = allocate
        try:
            yield shapes
            if required and not shapes:
                raise RuntimeError("MJWarp did not allocate the expected convex EPA workspace")
        finally:
            convex.prepare_convex_context = driver.prepare_convex_context = prepare
