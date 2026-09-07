from pathlib import Path


def test_cli_metadata_points_to_external_routes():
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert 'simtoolreal-train = "simtoolreal_rl_unilab.cli:train_main"' in text
    assert 'simtoolreal-eval = "simtoolreal_rl_unilab.cli:eval_main"' in text
    assert 'simtoolreal-dexbench = "simtoolreal_rl_unilab.entrypoints.dexbench:main"' in text
