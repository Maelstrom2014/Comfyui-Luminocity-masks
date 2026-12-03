import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from json_tree import JSONTreeSelector


class JSONTreeTest(unittest.TestCase):
    def test_selected_tree_preserves_structure_and_values(self):
        state = {"data": {"a": ["one", "two", None], "b": {"x": 3, "y": False}},
                 "selected": [["a", 1], ["a", 2], ["b", "y"]]}
        text, tree = JSONTreeSelector().output(json.dumps(state))
        self.assertEqual(text, "two, false")
        self.assertEqual(json.loads(tree), {"a": ["two", None], "b": {"y": False}})

    def test_modes_apply_once_to_both_outputs(self):
        state = {"data": {"a": ["one", "two"]}, "selected": [["a"]],
                 "modes": {'["a"]': "incremental"}}
        node = JSONTreeSelector()
        for expected in ("one", "two", "one"):
            text, tree = node.output(json.dumps(state))
            self.assertEqual(text, expected)
            self.assertEqual(json.loads(tree), {"a": [expected]})
        state["modes"]['["a"]'] = "random"
        with patch("json_tree.random.choice", side_effect=lambda children: children[-1]):
            text, tree = node.output(json.dumps(state))
        self.assertEqual((text, json.loads(tree)), ("two", {"a": ["two"]}))

    def test_empty_selection(self):
        self.assertEqual(JSONTreeSelector().output('{"data": [1, 2]}'), ("", "[]"))

    def test_category_names_for_nested_and_selected_values(self):
        state = {"data": {"animals": {"cats": ["tiger", "lion"], "dogs": ["wolf"]}, "title": "wild"},
                 "selected": [["animals", "cats"], ["title"]],
                 "modes": {'["animals","cats"]': "incremental"}}
        node = JSONTreeSelector()
        text, tree = node.output(json.dumps(state), include_category_names=True)
        self.assertEqual(text, "animals: (cats: (tiger)), title: wild")
        self.assertEqual(json.loads(tree), {"animals": {"cats": ["tiger"]}, "title": "wild"})
        self.assertEqual(node.output(json.dumps(state))[0], "lion, wild")

    def test_category_names_once_for_nested_groups(self):
        state = {"data": {"animals": {"cats": ["tiger", "lion"], "dogs": ["wolf", "fox"]}},
                 "selected": [["animals"]]}
        node = JSONTreeSelector()
        text, tree = node.output(json.dumps(state), include_category_names=True)
        self.assertEqual(text, "animals: (cats: (tiger, lion), dogs: (wolf, fox))")
        self.assertEqual(json.loads(tree), state["data"])

    def test_leaf_keys_are_included_at_last_depth(self):
        state = {"data": {"animals": {"cats": {"color": "black", "age": 3}}},
                 "selected": [["animals", "cats"]]}
        text, tree = JSONTreeSelector().output(json.dumps(state), include_category_names=True)
        self.assertEqual(text, "animals: (cats: (color: black, age: 3))")
        self.assertEqual(json.loads(tree), state["data"])

    def test_connected_input_and_invalid_json(self):
        node = JSONTreeSelector()
        source = node.output(json.dumps({"data": {"a": ["one", "two"]}, "selected": [["a"]]}))[1]
        output = node.output("{}", json_input=source)
        self.assertEqual(output["result"][0], "one, two")
        self.assertEqual(json.loads(output["result"][1]), {"a": ["one", "two"]})
        self.assertEqual(output["ui"]["json_tree_input"], [source])
        state = {"data": {"a": ["old"]}, "selected": [["a", 1]]}
        self.assertEqual(node.output(json.dumps(state), json_input=source)["result"][0], "two")
        with self.assertRaisesRegex(ValueError, "Invalid JSON input"):
            node.output("{}", json_input="not json")


if __name__ == "__main__":
    unittest.main()
