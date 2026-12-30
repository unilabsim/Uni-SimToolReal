"""Keep bytecode out of the immutable vendor inventory, including on collection."""

import sys

import pytest

sys.dont_write_bytecode = True


@pytest.fixture(scope="session")
def training_catalog(tmp_path_factory):
    from simtoolreal_unilab.mjwarp.catalog import Catalog

    return Catalog(tmp_path_factory.mktemp("training_catalog"))
