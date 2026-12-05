
import yaml
import os
import folder_paths
import importlib
from pathlib import Path
#from .maelstrom_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

#from .lum_masks_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
node_list = [
    "maelstrom_nodes",
    "lum_masks_node",
    "json_tree",
    "load_text_directory_mod",
    "lum_mask_parametric",
]
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for module_name in node_list:
    imported_module = importlib.import_module(".{}".format(module_name), __name__)
    NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **imported_module.NODE_CLASS_MAPPINGS}
    NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **imported_module.NODE_DISPLAY_NAME_MAPPINGS}

from . import json_tree_storage

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
