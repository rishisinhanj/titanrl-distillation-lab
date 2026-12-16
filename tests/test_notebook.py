"""Check the generated notebook and its Python-only play path."""

import builtins
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from tools.build_notebook import MISSIONS, make_notebook

ROOT = Path(__file__).resolve().parents[1]
SELECTIONS = ("prism", "keypad", "night", "loot", "vault", "monster", "cipher")


class NotebookTests(unittest.TestCase):
    def test_committed_notebook_matches_generator(self):
        path = ROOT / "Distillation_Lab.ipynb"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), make_notebook())

    def test_cell_ids_are_stable_and_no_outputs_are_embedded(self):
        self.assertCountEqual(MISSIONS, SELECTIONS)
        default_ids = [cell["id"] for cell in make_notebook()["cells"]]
        self.assertEqual(len(default_ids), len(set(default_ids)))
        for task in SELECTIONS:
            with self.subTest(task=task):
                cells = make_notebook(task)["cells"]
                self.assertEqual([cell["id"] for cell in cells], default_ids)
                for cell in cells:
                    self.assertRegex(cell["id"], r"\A[a-zA-Z0-9_-]{1,64}\Z")
                    if cell["cell_type"] == "code":
                        self.assertIsNone(cell["execution_count"])
                        self.assertEqual(cell["outputs"], [])

    def test_quick_and_race_use_separate_training_horizons(self):
        settings = next(
            c for c in make_notebook("prism")["cells"] if c["id"] == "settings"
        )
        code = "".join(settings["source"])
        self.assertEqual(code.count('RUN_MODE = "race"'), 1)
        with patch("lab.visuals.display_round"):
            for mode, steps in (("quick", 100), ("race", 300)):
                namespace = {}
                selected = code.replace('RUN_MODE = "race"', f'RUN_MODE = "{mode}"')
                exec(selected, namespace)  # noqa: S102 - exercise settings from this repo.
                self.assertEqual(namespace["UPDATES"], steps)
                self.assertTrue(namespace["RUN_GPU"])

    def test_each_selection_can_play_from_start_to_finish_without_gpu(self):
        display = ModuleType("IPython.display")
        display.HTML = str
        display.display = Mock()
        modules = {"IPython": ModuleType("IPython"), "IPython.display": display}
        original_import = builtins.__import__

        def import_without_workshop(name, *args, **kwargs):
            self.assertNotEqual(
                name, "lab.workshop", "Offline play must skip the GPU workshop"
            )
            return original_import(name, *args, **kwargs)

        with (
            patch.dict(sys.modules, modules),
            patch("builtins.__import__", side_effect=import_without_workshop),
            redirect_stdout(io.StringIO()),
        ):
            for task in SELECTIONS:
                with self.subTest(task=task):
                    display.display.reset_mock()
                    namespace = {}
                    for cell in make_notebook(task)["cells"]:
                        if cell["cell_type"] != "code":
                            continue
                        exec(  # noqa: S102 - execute only generated cells from this repo.
                            compile("".join(cell["source"]), cell["id"], "exec"),
                            namespace,
                        )
                        if cell["id"] == "settings":
                            self.assertEqual(namespace["TASK"], task)
                            namespace["RUN_GPU"] = False
                    self.assertIsNone(namespace["lab"])
                    self.assertEqual(namespace["puzzle"]["task"], task)
                    self.assertEqual(namespace["challenge"]["task"], task)
                    self.assertNotEqual(
                        namespace["puzzle"]["id"], namespace["challenge"]["id"]
                    )
                    self.assertEqual(display.display.call_count, 3)
                    panels = [call.args[0] for call in display.display.call_args_list]
                    self.assertLess(
                        panels[1].index("Inside the student’s guess"),
                        panels[1].index("One lock, eight guesses"),
                    )


if __name__ == "__main__":
    unittest.main()
