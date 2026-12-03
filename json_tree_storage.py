"""Server-side storage for JSON Tree Selector imports."""
import json
import os
import tempfile
from pathlib import Path

from aiohttp import web
from server import PromptServer

TREE_DIR = Path(__file__).resolve().parent / "json_tree_files"


def store_copy(path, value):
    original = path
    suffix = 1
    while True:
        try:
            with path.open("x", encoding="utf-8", newline="\n") as file:
                json.dump(value, file, ensure_ascii=False, indent=2)
                file.write("\n")
            return path.name
        except FileExistsError:
            try:
                with path.open(encoding="utf-8-sig") as file:
                    if json.load(file) == value:
                        return path.name
            except (OSError, ValueError):
                pass
            path = original.with_name(f"{original.stem}_{suffix}{original.suffix}")
            suffix += 1


def store_default(filename, data):
    if not isinstance(filename, str) or not filename or filename in (".", ".."):
        raise ValueError("Invalid JSON filename.")
    if Path(filename).name != filename or any(c in filename for c in "/\\:"):
        raise ValueError("Use a filename without a path.")
    if not filename.lower().endswith(".json"):
        filename += ".json"
    imports_dir = TREE_DIR / "imports"
    imports_dir.mkdir(parents=True, exist_ok=True)
    filename = store_copy(imports_dir / filename, data)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=TREE_DIR, delete=False) as file:
            temporary = file.name
            json.dump({"filename": filename, "data": data}, file, ensure_ascii=False)
        os.replace(temporary, TREE_DIR / "default.json")
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return filename


@PromptServer.instance.routes.post('/maelstrom/json-tree')
async def json_tree_file(request):
    try:
        body = await request.json()
        if body.get("action") == "save":
            if "data" not in body:
                raise ValueError("Missing JSON data.")
            return web.json_response({"filename": store_default(body.get("filename"), body["data"])})
        if body.get("action") == "load_default":
            path = TREE_DIR / "default.json"
            if not path.exists():
                return web.json_response({})
            return web.json_response(json.loads(path.read_text(encoding="utf-8")))
        raise ValueError("Unknown action.")
    except (ValueError, TypeError, OSError) as exc:
        return web.json_response({"error": str(exc)}, status=400)
