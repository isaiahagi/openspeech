import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("openspeech", "benchmarks", "scripts", "playground")
DISTRIBUTIONS = {"PIL": "pillow", "yaml": "pyyaml", "espeakng_loader": "espeakng-loader"}
# Competitor systems are installed in their own environments (benchmarks/README.md).
BENCHMARK_ONLY = {"kokoro", "piper", "onnx", "onnxruntime", "pocket_tts"}


def imported_modules(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


class DependencyTests(unittest.TestCase):
    def test_every_third_party_import_is_declared(self):
        project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        declared = {name.lower() for name in re.findall(r'^\s+"([A-Za-z0-9_.-]+)\s*[<>=]', project, re.M)}
        used = set()
        for package in PACKAGES:
            for path in (ROOT / package).rglob("*.py"):
                used |= imported_modules(path)
        external = used - set(PACKAGES) - set(sys.stdlib_module_names) - BENCHMARK_ONLY
        missing = sorted(name for name in external if DISTRIBUTIONS.get(name, name).lower() not in declared)
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
