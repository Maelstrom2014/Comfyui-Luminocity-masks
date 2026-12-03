"""Select values from arbitrary JSON trees."""
import json
import random


class JSONTreeSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "tree_state": ("STRING", {"default": "{}"}),
            "separator": ("STRING", {"default": ", "}),
        }, "optional": {
            "json_input": ("STRING", {"forceInput": True, "tooltip": "JSON text from another node; overrides the loaded JSON."}),
            "include_category_names": ("BOOLEAN", {"default": False, "tooltip": "Group text values under their nested category names."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "selected_tree")
    FUNCTION = "output"
    CATEGORY = "Maelstrom Tools"
    DESCRIPTION = "Select JSON branches and choose all, random, or incremental for each branch. A connected JSON input overrides the loaded file and appears in the tree after execution. The selected_tree output is JSON text containing the selected structure after applying the modes. Incremental cycles and resets when the server restarts."

    def __init__(self):
        self.positions = {}

    @classmethod
    def IS_CHANGED(cls, tree_state, **kwargs):
        state = json.loads(tree_state or "{}")
        if any(mode in ("random", "incremental") for mode in state.get("modes", {}).values()):
            return float("nan")
        return tree_state

    def output(self, tree_state, separator=", ", json_input=None, include_category_names=False):
        state = json.loads(tree_state or "{}")
        if json_input is not None:
            try:
                data = json.loads(json_input.lstrip("\ufeff"))
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid JSON input: {exc}") from exc
        else:
            data = state.get("data")
        selected = {tuple(path) for path in state.get("selected", [])}
        if json_input is not None and "data" not in state and "selected" not in state:
            selected.add(())
        modes = state.get("modes", {})
        values = []
        missing = object()

        def walk(value, path, active=False):
            active = active or path in selected
            if isinstance(value, (dict, list)):
                children = list(value.items()) if isinstance(value, dict) else list(enumerate(value))
                children = [(key, child) for key, child in children if active or
                            any(p[:len(path) + 1] == path + (key,) for p in selected)]
                mode_key = json.dumps(path, ensure_ascii=False, separators=(",", ":"))
                mode = modes.get(mode_key, "all")
                if children and mode == "random":
                    children = [random.choice(children)]
                elif children and mode == "incremental":
                    index = self.positions.get(path, 0)
                    self.positions[path] = index + 1
                    children = [children[index % len(children)]]
                result = [(key, walk(child, path + (key,), active)) for key, child in children]
                result = [(key, child) for key, child in result if child is not missing]
                if not result and not active:
                    return missing
                return dict(result) if isinstance(value, dict) else [child for _, child in result]
            if active:
                if value is not None:
                    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                    values.append(text)
                return value
            return missing

        tree = walk(data, ())
        if tree is missing:
            tree = [] if isinstance(data, list) else {}
        def format_categories(value):
            if isinstance(value, dict):
                parts = []
                for key, child in value.items():
                    text = format_categories(child)
                    if text:
                        parts.append(f"{key}: ({text})" if isinstance(child, (dict, list)) else f"{key}: {text}")
                return separator.join(parts)
            if isinstance(value, list):
                return separator.join(text for child in value if (text := format_categories(child)))
            if value is None:
                return ""
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

        text = format_categories(tree) if include_category_names else separator.join(values)
        result = (text, json.dumps(tree, ensure_ascii=False, indent=2))
        if json_input is not None:
            return {"ui": {"json_tree_input": [json_input]}, "result": result}
        return result


NODE_CLASS_MAPPINGS = {"JSONTreeSelector": JSONTreeSelector}
NODE_DISPLAY_NAME_MAPPINGS = {"JSONTreeSelector": "JSON Tree Selector"}
