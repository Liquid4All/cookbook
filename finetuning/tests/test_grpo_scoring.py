# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.24.1", "jinja2"]
# ///
# Run with: uv run finetuning/tests/test_grpo_scoring.py
import ast
import collections
import datetime
import difflib
import itertools
import json
import math
import operator
import pathlib
import re
import unicodedata
import unittest

from transformers import AutoTokenizer

NOTEBOOK = pathlib.Path(__file__).resolve().parents[1] / "notebooks/lfm3_grpo_with_trl.ipynb"
MODEL_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"

class GrpoScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B", revision=MODEL_REVISION)
        tools = [{"type": "function", "function": {
            "name": "take_screenshot",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }}]
        notebook = json.loads(NOTEBOOK.read_text())
        source = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
        source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("%", "!")))
        tree = ast.parse(source)
        names = {
            "norm", "contained", "name_equal", "text_similar", "parse_when", "calculate",
            "same_list", "same_value", "canonical", "same_call", "calls_match",
            "parse_completion", "tool_name_f1", "tool_call_reward",
        }
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        nodes += [node for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "OPERATORS" for target in node.targets)]
        cls.namespace = {
            "tokenizer": cls.tokenizer, "tools": tools, "schemas": {"take_screenshot": tools[0]["function"]["parameters"]},
            "kinds": {"take_screenshot": {}}, "ast": ast, "Counter": collections.Counter,
            "date": datetime.date, "datetime": datetime.datetime, "time": datetime.time,
            "itertools": itertools, "json": json, "math": math, "operator": operator,
            "re": re, "unicodedata": unicodedata, "SequenceMatcher": difflib.SequenceMatcher,
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), cls.namespace)
        cls.prompt = cls.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Take a screenshot."}],
            tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False,
        )

    def test_completion_validity_controls_reward_and_match(self):
        eos = self.tokenizer.eos_token
        call = "<tool_call><function=take_screenshot></function></tool_call>"
        gold_call = [{"name": "take_screenshot", "arguments": {}}]
        cases = [
            ("completed call", call + eos, gold_call, True, 1.0),
            ("clarification", "Which contact do you mean?" + eos, [], True, 1.0),
            ("wrong call", call + eos, [], True, 0.0),
            ("malformed markup", "<tool_call>take_screenshot()</tool_call>" + eos, [], False, 0.0),
            ("empty", eos, [], False, 0.0),
            ("reasoning only", "<think>Need more details.</think>" + eos, [], False, 0.0),
            ("unfinished call", call, gold_call, False, 0.0),
            ("ordinary tool mention", "I can set a timer. How long?" + eos, [], True, 1.0),
        ]
        for name, text, gold, valid, reward in cases:
            with self.subTest(name=name):
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                reply = self.namespace["parse_completion"](ids, self.prompt)
                self.assertEqual(reply["valid"], valid)
                actual_reward = self.namespace["tool_call_reward"]([self.prompt], [ids], [json.dumps(gold)])[0]
                self.assertEqual(actual_reward, reward)
                match = reply["valid"] and self.namespace["calls_match"](gold, reply["calls"])
                self.assertEqual(match, reward == 1.0)

if __name__ == "__main__":
    unittest.main()

