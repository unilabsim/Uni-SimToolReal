# Dependency provenance

The root project directly pins the released contracts and the three SimToolReal fork
sources. Git dependencies are selected by full SHA in `pyproject.toml` and must remain
the same in `uv.lock` until an explicit compatibility review updates them.

| package | version | source revision |
| --- | --- | --- |
| unilab | 1.1.0 | PyPI |
| unilab-rl | 1.0.0 | PyPI |
| unisim-core | 1.1.3+simtoolreal.1 | b7522885caa6aa1c6763e56f8303365958e225d3 |
| mujoco-uni-runtime | 0.5.0+simtoolreal.1 | 06359b9ac5d73d83ea22e72278d612b447406701 |
| unilab-simtoolreal-rl-games | 1.6.1+simtoolreal.2a991753.compat3 | 12c1d29c94055eab2a39d64b39304a51be4ef944 |

Runtime binary assets are resolved from the public dataset
`unilabsim/unilab-robots` at revision
`89d1df833d9068c8d48a54cc29a2e2617e508f59`. The resolver downloads only the
task-owned `robots/kuka_sharpa/**` and `dexbench/**` subtrees into the XDG/
`SIMTOOLREAL_CACHE_DIR` cache; XML, license and provenance notices remain in the
package or cache and no asset binaries are tracked in Git.
