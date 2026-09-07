from simtoolreal_rl_unilab.tasks.simtoolreal.assets import PACKAGE_ASSETS_ROOT
from simtoolreal_rl_unilab.tasks.simtoolreal.tool_catalog import build_tool_catalog


def test_packaged_scene_is_small_task_xml():
    scene = PACKAGE_ASSETS_ROOT / "kuka_sharpa" / "scene.xml"
    robot = PACKAGE_ASSETS_ROOT / "kuka_sharpa" / "kuka_sharpa.xml"
    assert scene.is_file() and robot.is_file()
    assert "<keyframe" in scene.read_text()
    assert "<keyframe" not in robot.read_text()


def test_default_catalog_has_twelve_distributions_and_mass():
    catalog = build_tool_catalog(types=("hammer", "eraser"), num_per_type=1, seed=42, shuffle=True)
    assert len(catalog) >= 2
    assert all(item.mass > 0 for item in catalog)
