"""Select values from arbitrary JSON trees."""
import json
import random


class JSONTreeSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "tree_state": ("STRING", {"default": "{}"}),
            "separator": ("STRING", {"default": ", "}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "output"
    CATEGORY = "Maelstrom Tools"
    DESCRIPTION = "Select JSON branches and choose all, random, or incremental for each branch. Random and incremental choose one selected immediate child per execution. Incremental cycles and resets when the server restarts."

    def __init__(self):
        self.positions = {}

    @classmethod
    def IS_CHANGED(cls, tree_state, **kwargs):
        state = json.loads(tree_state or "{}")
        if any(mode in ("random", "incremental") for mode in state.get("modes", {}).values()):
            return float("nan")
        return tree_state

    def output(self, tree_state, separator=", "):
        state = json.loads(tree_state or "{}")
        data = state.get("data")
        selected = {tuple(path) for path in state.get("selected", [])}
        modes = state.get("modes", {})
        values = []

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
                for key, child in children:
                    walk(child, path + (key,), active)
            elif active and value is not None:
                values.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))

        walk(data, ())
        return (separator.join(values),)


NODE_CLASS_MAPPINGS = {"JSONTreeSelector": JSONTreeSelector}
NODE_DISPLAY_NAME_MAPPINGS = {"JSONTreeSelector": "JSON Tree Selector"}
