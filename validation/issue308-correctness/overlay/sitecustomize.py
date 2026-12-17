"""Expose only the uninstalled tests; never redirect production imports.

Do not import psana here: byhand tests must start mpirun before MPI_Init.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys


class TestPackage(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "psana.tests":
            tests = Path(os.environ["ISSUE308_TEST_SOURCE"]) / "psana/psana/tests"
            spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
            spec.submodule_search_locations = [str(tests)]
            return spec


sys.meta_path.insert(0, TestPackage())
