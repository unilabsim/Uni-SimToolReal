from importlib.metadata import entry_points


def test_package_import_is_lightweight():
    import simtoolreal_rl_unilab

    assert simtoolreal_rl_unilab.__version__ == "0.1.0"


def test_unilab_task_entry_point_is_declared():
    matches = [ep for ep in entry_points(group="unilab.tasks") if ep.name == "simtoolreal"]
    assert matches
    assert matches[0].value == "simtoolreal_rl_unilab.tasks"
