import asyncio
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
server = types.ModuleType("server")
server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(
    routes=types.SimpleNamespace(post=lambda path: lambda function: function)))
package = types.ModuleType("tree_storage_test")
package.__path__ = [str(root)]
with patch.dict(sys.modules, {"server": server, "tree_storage_test": package}):
    spec = importlib.util.spec_from_file_location("tree_storage_test.json_tree_storage", root / "json_tree_storage.py")
    storage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(storage)


class Request:
    def __init__(self, body): self.body = body
    async def json(self): return self.body


class JSONTreeStorageTest(unittest.TestCase):
    def test_default_and_imports(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, "TREE_DIR", Path(directory)):
            def call(**body):
                result = asyncio.run(storage.json_tree_file(Request(body)))
                return result.status, json.loads(result.text)
            self.assertEqual(call(action="load_default"), (200, {}))
            self.assertEqual(call(action="save", filename="default.json", data={"a": 1})[0], 200)
            self.assertEqual(call(action="save", filename="default.json", data={"a": 2})[1]["filename"], "default_1.json")
            self.assertEqual(call(action="load_default")[1], {"filename": "default_1.json", "data": {"a": 2}})
            self.assertEqual(json.loads((Path(directory) / "imports" / "default.json").read_text()), {"a": 1})
            self.assertEqual(call(action="save", filename="../bad.json", data={})[0], 400)


if __name__ == "__main__": unittest.main()
