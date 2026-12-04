"""Named experiments must isolate reports and keep checkpoint/resume selection stable."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from src.data.dataset import PROJECT_DIR, resolve_dataset_config
from src.data.splits import split_identity
from src.util.utils import load_config
from src.workflow import run_paths, save_run_config


class ExperimentPathTests(unittest.TestCase):
    def setUp(self):
        parent = PROJECT_DIR / "outputs/validation"
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="experiment-paths-", dir=parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def config(self, name="trial"):
        config = {"seed": 42, "data": {"dataset": "buchwald_hartwig_neves", "split_method": "ood",
            "ood_type": "reactants", "ood_tag": "Halide_Br", "ood_values": {"test": ["Brc1ccccc1"]}},
            "paths": {"data_root": str(self.root / "data"), "checkpoint_root": str(self.root / "weights"),
                      "output_root": str(self.root / "reports")}}
        if name is not None:
            config["experiment_name"] = name
        return resolve_dataset_config(config)

    def args(self, **kwargs):
        return SimpleNamespace(**{"run_name": None, "checkpoint_dir": None, "output_dir": None,
                                  "resume": False, **kwargs})

    def test_named_files_and_reports_survive_config_reload_and_resume(self):
        config = self.config()
        paths = run_paths(config, self.args())
        self.assertEqual(paths.output.parts[-3:], ("OOD_split_reactants", "Halide_Br", "trial"))
        self.assertEqual(paths.weight("config.yaml").name, "config-trial.yaml")
        self.assertEqual(paths.weight("best.ckpt").name, "best-trial.ckpt")
        self.assertEqual(paths.last.name, "last-trial.ckpt")
        paths.checkpoints.mkdir(parents=True)
        save_run_config(config, paths, selected=True)
        paths.last.write_bytes(b"checkpoint placeholder")
        saved = resolve_dataset_config(load_config(paths.weight("config.yaml")))
        again = resolve_dataset_config(saved)
        self.assertEqual(saved["paths"]["output_dir"], str(paths.output))
        self.assertEqual(again["paths"]["output_dir"], str(paths.output))
        self.assertEqual(saved["evaluation"]["checkpoint"], str(paths.weight("best.ckpt")))
        for resume in (True, str(paths.last)):
            resumed = run_paths(saved, self.args(resume=resume))
            self.assertEqual((resumed.version, resumed.output, resumed.last), ("trial", paths.output, paths.last))
        with self.assertRaisesRegex(ValueError, "differs"):
            run_paths(saved, self.args(resume=str(paths.last), run_name="other"))

    def test_named_collision_does_not_create_v1_and_other_experiments_are_separate(self):
        config = self.config()
        first = run_paths(config, self.args())
        first.checkpoints.mkdir(parents=True)
        save_run_config(config, first)
        repeated_config = self.config()
        repeated_config["model"] = {"hidden_dim": 16}
        repeated = run_paths(repeated_config, self.args())
        self.assertEqual(repeated, first)
        save_run_config(repeated_config, repeated)
        self.assertEqual(load_config(first.weight("config.yaml"))["model"], {"hidden_dim": 16})
        second_config = deepcopy(config)
        second_config["experiment_name"] = "other"
        second_config = resolve_dataset_config(second_config)
        second = run_paths(second_config, self.args())
        self.assertEqual(first.checkpoints, second.checkpoints)
        self.assertEqual(second.weight("config.yaml").name, "config-other.yaml")
        self.assertEqual(second.output, first.output.parent / "other")
        self.assertEqual(second_config["evaluation"]["checkpoint"], str(second.weight("best.ckpt")))
        self.assertEqual({path.name for path in first.checkpoints.iterdir()}, {"config-trial.yaml"})

    def test_named_overwrite_rejects_another_split_in_the_same_checkpoint_directory(self):
        config = self.config()
        first = run_paths(config, self.args())
        first.checkpoints.mkdir(parents=True)
        save_run_config(config, first)
        original = first.weight("config.yaml").read_bytes()
        different = self.config()
        different["data"]["ood_values"] = {"test": ["Clc1ccccc1"]}
        with self.assertRaisesRegex(ValueError, "saved data split differs"):
            run_paths(different, self.args(checkpoint_dir=str(first.checkpoints)))
        self.assertEqual(first.weight("config.yaml").read_bytes(), original)

    def test_checkpoint_identity_controls_overwrite_when_config_is_missing(self):
        config = self.config()
        first = run_paths(config, self.args())
        first.checkpoints.mkdir(parents=True)
        torch.save({"split_identity": split_identity(config)}, first.last)
        self.assertEqual(run_paths(self.config(), self.args()), first)
        different = self.config()
        different["data"]["ood_values"] = {"test": ["Clc1ccccc1"]}
        with self.assertRaisesRegex(ValueError, "saved data split differs"):
            run_paths(different, self.args(checkpoint_dir=str(first.checkpoints)))

    def test_explicit_cli_name_overwrites_the_same_split(self):
        config = self.config(name=None)
        args = self.args(run_name="trial")
        first = run_paths(config, args)
        first.checkpoints.mkdir(parents=True)
        save_run_config(config, first)
        self.assertEqual(run_paths(self.config(name=None), args), first)

    def test_cli_name_and_exact_output_override_are_persisted(self):
        config = self.config()
        output = self.root / "custom-report"
        paths = run_paths(config, self.args(run_name="override", output_dir=str(output)))
        self.assertEqual(paths.output, output)
        self.assertEqual(paths.weight("config.yaml").name, "config-override.yaml")
        paths.checkpoints.mkdir(parents=True)
        save_run_config(config, paths)
        paths.last.write_bytes(b"checkpoint placeholder")
        saved = resolve_dataset_config(load_config(paths.weight("config.yaml")))
        self.assertEqual(saved["experiment_name"], "override")
        self.assertEqual(Path(saved["paths"]["output_dir"]), output)
        self.assertEqual(run_paths(saved, self.args(resume=True)).output, output)
        default = run_paths(self.config(), self.args(run_name="second"))
        self.assertEqual(default.output.name, "second")

    def test_legacy_unnamed_configs_keep_version_and_resume_behavior(self):
        config = self.config(name=None)
        first = run_paths(config, self.args())
        self.assertEqual(first.weight("config.yaml").name, "config.yaml")
        first.checkpoints.mkdir(parents=True)
        save_run_config(config, first)
        second = run_paths(config, self.args())
        self.assertEqual(second.weight("config.yaml").name, "config-v1.yaml")
        self.assertEqual(second.output, first.output)
        save_run_config(config, second)
        second.last.write_bytes(b"checkpoint placeholder")
        saved = resolve_dataset_config(load_config(second.weight("config.yaml")))
        self.assertEqual(run_paths(saved, self.args(resume=str(second.last))).version, "v1")

    def test_invalid_experiment_labels_are_rejected(self):
        for name in ("", " ", "..", "../escape", "/absolute", "a/b", "a\\b", True, 1, "a\n"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "experiment_name"):
                self.config(name=name)


if __name__ == "__main__":
    unittest.main()
