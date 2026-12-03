"""Text directory loader based on DJZ-Nodes' LoadTextDirectory."""
import glob
import os
import random


class LoadTextDirectoryMOD:
    def __init__(self):
        self._selection = None
        self._next_index = 0

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (["single_file", "incremental_file", "random"],),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "index": ("INT", {"default": 0, "min": 0, "max": 150000, "step": 1}),
            "label": ("STRING", {"default": "Text Batch 001", "multiline": False}),
            "path": ("STRING", {"default": "", "multiline": False}),
            "pattern": ("STRING", {"default": "*", "multiline": False}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "INT", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "filename_text", "file_count", "text_all", "filename_no_ext", "full_path")
    OUTPUT_IS_LIST = (False, False, False, True, False, False)
    FUNCTION = "load_text_directory"
    CATEGORY = "Maelstrom Tools"
    DESCRIPTION = ("Load .txt and .md files matching the pattern. incremental_file cycles through "
                   "sorted files on each execution, starting at index; changing path, pattern, or index resets it. "
                   "text_all is a list of all file contents in the same order. The position resets on server restart.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Re-read directory contents and allow incremental_file to advance on every execution.
        return float("nan")

    def load_text_directory(self, path, pattern="*", index=0, mode="single_file", seed=0, label="Text Batch 001"):
        if not os.path.isdir(path):
            raise ValueError(f"Directory does not exist: {path}")
        paths = sorted(os.path.abspath(name) for name in glob.glob(
            os.path.join(glob.escape(path), pattern), recursive=True)
            if os.path.isfile(name) and name.lower().endswith((".txt", ".md")))
        if not paths:
            raise ValueError(f"No text files match pattern {pattern!r} in {path!r}")
        if mode == "single_file":
            if not 0 <= index < len(paths):
                raise ValueError(f"No valid text file found for index {index}")
            chosen = index
        elif mode == "incremental_file":
            selection = (os.path.abspath(path), pattern, index)
            if selection != self._selection:
                self._selection = selection
                self._next_index = index
            chosen = self._next_index % len(paths)
        elif mode == "random":
            chosen = int(random.Random(seed).random() * len(paths))
        else:
            raise ValueError(f"Unknown mode: {mode}")
        texts = []
        for filename in paths:
            try:
                with open(filename, encoding="utf-8") as file:
                    texts.append(file.read())
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"Could not read text file {filename}: {exc}") from exc
        if mode == "incremental_file":
            self._next_index = chosen + 1
        full_path = paths[chosen]
        filename = os.path.basename(full_path)
        return (texts[chosen], filename, len(paths), texts, os.path.splitext(filename)[0], full_path)


NODE_CLASS_MAPPINGS = {"LoadTextDirectoryMOD": LoadTextDirectoryMOD}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadTextDirectoryMOD": "Load Text Directory MOD"}
