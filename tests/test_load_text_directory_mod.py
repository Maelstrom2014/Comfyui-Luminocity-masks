import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_text_directory_mod import LoadTextDirectoryMOD


class LoadTextDirectoryMODTest(unittest.TestCase):
    def test_increment_wrap_list_count_and_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "b.md").write_text("B", encoding="utf-8")
            (path / "a.txt").write_text("A", encoding="utf-8")
            (path / "ignored.json").write_text("{}", encoding="utf-8")
            node = LoadTextDirectoryMOD()
            results = [node.load_text_directory(directory, mode="incremental_file", index=1) for _ in range(3)]
            self.assertEqual([result[:2] for result in results], [("B", "b.md"), ("A", "a.txt"), ("B", "b.md")])
            self.assertEqual(results[0][2:], (2, ["A", "B"], "b", str(path / "b.md")))
            self.assertEqual(results[1][4:], ("a", str(path / "a.txt")))
            self.assertEqual(node.load_text_directory(directory, mode="incremental_file", index=0)[0], "A")
            self.assertTrue(math.isnan(node.IS_CHANGED()))
            self.assertEqual(node.OUTPUT_IS_LIST, (False, False, False, True, False, False))

    def test_modes_and_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            node = LoadTextDirectoryMOD()
            with self.assertRaisesRegex(ValueError, "No text files"):
                node.load_text_directory(directory)
            (Path(directory) / "one.txt").write_text("hello", encoding="utf-8")
            self.assertEqual(node.load_text_directory(directory, mode="random")[0], "hello")
            with self.assertRaisesRegex(ValueError, "index"):
                node.load_text_directory(directory, index=2)


if __name__ == "__main__": unittest.main()
