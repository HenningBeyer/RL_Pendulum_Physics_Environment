"""Lightweight smoke tests verifying package layout and Python syntax."""

from pathlib import Path
import py_compile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "rl_pendulum"


class TestPackageSmoke(unittest.TestCase):
    def test_package_layout_exists(self) -> None:
        self.assertTrue((PKG_ROOT / "__init__.py").is_file())
        self.assertTrue((PKG_ROOT / "envs" / "cart_pendulum" / "env.py").is_file())
        self.assertTrue((PKG_ROOT / "envs" / "rl_cart_pendulum" / "env.py").is_file())
        self.assertTrue((PKG_ROOT / "ui" / "ui.py").is_file())

    def test_all_python_modules_compile(self) -> None:
        py_files = sorted(PKG_ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)


if __name__ == "__main__":
    unittest.main()
