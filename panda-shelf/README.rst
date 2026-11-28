Dual-Panda shelf benchmark adapter
=================================

Run from the repository root in the independent environment::

    PYTHONPATH='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        .venv/bin/python panda-shelf/benchmark_shelf.py --timeout 10 --repeat 3

The runner imports ``iiwa-bimanual/src/rrt.py`` and ``shortcut.py`` directly.
Those core files are unchanged. ``task_shelf.py`` supplies the Panda model and an
8-D analytic chart: seven controlled joints plus one locked subordinate joint.
EAIK solves the other six joints analytically; no numerical projection is used.
One root, free joint, and controlled arm are fixed per task. A setup exclusion is
recorded if the supplied endpoints cannot share a valid chart.

Drake supplies forward kinematics and SceneGraph mesh collisions, including
intra-arm checks. The six shelf boxes and static endpoints come from the bundled
JSON. No BiTrajOpt Python module or collision-sphere/SDF code is imported.

The Panda model is a static copy of the benchmark URDF. Its fingers are fixed at
neutral (zero); STL collision surfaces are converted to OBJ for Drake. Since the
source URDF references a missing finger.stl, finger.obj comes from its visual DAE.
Visual tags and unsupported safety-controller tags are omitted. Joint transforms
and arm limits are preserved. Geometry inherits its original Franka model terms.

Planning times exclude scene/chart setup and post-search checks. Returned RRT
edges are checked in chart coordinates; SQP results in the comparison use only
its discrete waypoints, with no interpolation, as requested. The two methods use
different collision models, so their absolute timings are implementation comparisons.
Original approximate IK endpoints may differ slightly from exact chart endpoints;
the reconstruction errors are saved per task. Unsupported tasks are never counted
as zero-second search failures.

Results go to ``scratch/panda_shelf/results.json``. The input bundle is self-contained.
