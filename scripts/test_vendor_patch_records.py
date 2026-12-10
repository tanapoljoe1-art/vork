import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class VendorPatchRecords(unittest.TestCase):
    def test_referenced_rust_test_modules_exist(self):
        vendor = ROOT / "vendor"
        records = [vendor / "PATCHES.md", *vendor.glob("*/PROVENANCE.md")]
        references = {
            record: set(re.findall(r"\b\w+_tests\b", record.read_text()))
            for record in records
        }
        modules = set()
        for directory in [ROOT / "crates", vendor]:
            for source in directory.rglob("*.rs"):
                modules.add(source.stem)
                modules.update(re.findall(r"\bmod\s+(\w+_tests)\b", source.read_text()))
        for record, names in references.items():
            with self.subTest(record=record.relative_to(ROOT)):
                self.assertEqual(names - modules, set())


if __name__ == "__main__":
    unittest.main()
