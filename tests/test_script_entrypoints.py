import importlib
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ScriptEntrypointTests(unittest.TestCase):
    def test_every_script_imports_and_exposes_main(self):
        names = sorted(path.stem for path in (ROOT / "scripts").glob("*.py"))
        self.assertGreater(len(names), 20)
        for name in names:
            with self.subTest(script=name):
                module = importlib.import_module(f"scripts.{name}")
                self.assertTrue(callable(getattr(module, "main", None)))

    def test_the_index_lists_every_script(self):
        index = (ROOT / "scripts" / "README.md").read_text(encoding="utf-8")
        listed = set(re.findall(r"^\| `(\w+)` \|", index, re.M))
        self.assertEqual(listed, {path.stem for path in (ROOT / "scripts").glob("*.py")})

    def test_documented_commands_run_scripts_as_modules(self):
        # Running a script by path puts scripts/ on sys.path instead of the repository
        # root, so imports of `benchmarks` and `scripts` fail.
        documents = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *ROOT.glob("*/README.md")]
        for document in documents:
            with self.subTest(document=document.relative_to(ROOT).as_posix()):
                self.assertNotRegex(document.read_text(encoding="utf-8"),
                                    r"python(\.exe)?\s+scripts[/\\]\w+\.py")


if __name__ == "__main__":
    unittest.main()
