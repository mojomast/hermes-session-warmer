from pathlib import Path

import _pytest.python


def pytest_configure(config):
    # Hermes loads this repository as a named package. Pytest would otherwise
    # import its root __init__.py as a standalone module before running tests.
    root = Path(__file__).resolve().parent
    original = _pytest.python.Package.setup

    def setup(self):
        if self.path.resolve() == root:
            return None
        return original(self)

    _pytest.python.Package.setup = setup
    config._warmer_restore_package_setup = original


def pytest_unconfigure(config):
    original = getattr(config, "_warmer_restore_package_setup", None)
    if original is not None:
        _pytest.python.Package.setup = original
