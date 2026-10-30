"""install/paths.py: where a source checkout and a packaged install keep their
data, the directory SPLASH_DATA_DIR names for the models and the key of both,
and the runtime directory of the servers' locks, which it never moves, as a
program started in a given environment reads them. The interpreter a release's
launcher runs its children on is read from the same module."""

import importlib.util
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from install import paths

REPO = Path(__file__).resolve().parents[3]
READ = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from install import paths\n"
    "print(json.dumps({name: str(getattr(paths, name))"
    " for name in ('DATA', 'MODELS', 'RUNTIME', 'PIN_OWNERS')}))\n"
)


def _load_packaged_paths(root: Path):
    """The same module, beside a release.json, as a packaged release has it."""
    spec = importlib.util.spec_from_file_location(
        "packaged_paths", root / "install" / "paths.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PathsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        # Resolved, as paths.py resolves the tree it is in.
        self.root = Path(temporary.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()

    def tree(self, packaged):
        """A tree of install/paths.py, a packaged install's or a checkout's."""
        tree = self.root / ("release" if packaged else "checkout")
        if not tree.exists():
            (tree / "install").mkdir(parents=True)
            shutil.copy(REPO / "install/paths.py", tree / "install/paths.py")
            if packaged:
                (tree / "release.json").write_text("{}")
        return tree

    def run_paths(self, packaged, data_dir=None):
        """paths.py as a program reads it whose HOME is the test's and whose
        SPLASH_DATA_DIR is `data_dir`, None leaving it out: none of this
        account's data, and none of the variable the tests run with."""
        environment = {"HOME": str(self.home)}
        if data_dir is not None:
            environment["SPLASH_DATA_DIR"] = data_dir
        return subprocess.run(
            [sys.executable, "-I", "-c", READ, str(self.tree(packaged))],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def paths(self, packaged, data_dir=None):
        result = self.run_paths(packaged, data_dir)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {name: Path(path) for name, path in json.loads(result.stdout).items()}

    def test_a_checkout_keeps_models_and_locks_in_its_tree(self):
        tree = self.tree(packaged=False)
        support = self.home / "Library/Application Support/Splash"
        for data_dir in (None, ""):
            with self.subTest(data_dir=data_dir):
                self.assertEqual(
                    self.paths(False, data_dir),
                    {
                        "DATA": support,
                        "MODELS": tree / "install/models",
                        "RUNTIME": tree / "build/runtime",
                        "PIN_OWNERS": support / "pin-owners",
                    },
                )

    def test_a_packaged_install_keeps_its_data_in_application_support(self):
        support = self.home / "Library/Application Support/Splash"
        for data_dir in (None, ""):
            with self.subTest(data_dir=data_dir):
                self.assertEqual(
                    self.paths(True, data_dir),
                    {
                        "DATA": support,
                        "MODELS": support / "models",
                        "RUNTIME": support / "runtime",
                        "PIN_OWNERS": support / "pin-owners",
                    },
                )

    def test_splash_data_dir_holds_the_models_and_key_not_the_runtime(self):
        # The servers' locks and serve records stay where they are without
        # it: every server, an upgrade and a build see them all; so do the
        # records of whose each Hub cache pin is, for every models root.
        nobody = Path(pwd.getpwnam("nobody").pw_dir)
        support = self.home / "Library/Application Support/Splash"
        runtime = {
            False: self.tree(packaged=False) / "build/runtime",
            True: support / "runtime",
        }
        for data_dir, named in (
            (str(self.root / "data"), self.root / "data"),
            ("~/data", self.home / "data"),
            ("~", self.home),
            ("~nobody/data", nobody / "data"),
        ):
            for packaged in (False, True):
                with self.subTest(data_dir=data_dir, packaged=packaged):
                    self.assertEqual(
                        self.paths(packaged, data_dir),
                        {
                            "DATA": named,
                            "MODELS": named / "models",
                            "RUNTIME": runtime[packaged],
                            "PIN_OWNERS": support / "pin-owners",
                        },
                    )

    def test_a_relative_splash_data_dir_is_refused(self):
        # Relative, it would move with each program's working directory; a
        # user without a home leaves it relative.
        for data_dir in ("data", "./data", "data/splash", "~nosuchuser-splash/x"):
            for packaged in (False, True):
                with self.subTest(data_dir=data_dir, packaged=packaged):
                    result = self.run_paths(packaged, data_dir)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")
                    self.assertEqual(
                        result.stderr,
                        "error: SPLASH_DATA_DIR must be an absolute path, "
                        f"not {data_dir!r}\n",
                    )

    def test_splash_refuses_a_relative_splash_data_dir_before_anything(self):
        result = subprocess.run(
            [sys.executable, "-I", str(REPO / "install/launcher.py"), "--help"],
            env={**os.environ, "HOME": str(self.home), "SPLASH_DATA_DIR": "data"},
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            "error: SPLASH_DATA_DIR must be an absolute path, not 'data'\n",
        )
        self.assertEqual(list(self.root.iterdir()), [self.home])

    def test_a_packaged_runtime_runs_its_children_on_its_own_interpreter(self):
        """A release supplied with an interpreter uses that one for its children.

        ``install/launcher.py`` starts both the model preparation and the
        server with ``paths.PYTHON``. A release launched from the app's shared
        interpreter must therefore hand that same interpreter to its children,
        not a python path inside the release that the app does not carry.
        """
        packaged = _load_packaged_paths(self.tree(packaged=True))
        self.assertTrue(packaged.PACKAGED)
        self.assertEqual(packaged.PYTHON, Path(sys.executable))

    def test_a_source_checkout_keeps_its_venv(self):
        self.assertFalse(paths.PACKAGED)
        self.assertEqual(paths.PYTHON, paths.ROOT / ".venv" / "bin" / "python")


if __name__ == "__main__":
    unittest.main()
