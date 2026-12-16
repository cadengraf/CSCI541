"""CLI checks must never launch a training, evaluation or download job."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from utils.cli.commands import COMMANDS, ROUTES, dispatch
from utils.cli.config import ROOT


class CommandTests(unittest.TestCase):
    def test_no_mode_and_help_are_safe_for_all_entry_points(self):
        for name in ['train', 'benchmark', 'prepare']:
            for flags in [[], ['--help']]:
                result = subprocess.run([sys.executable, str(ROOT / f'{name}.py'), *flags], cwd=ROOT,
                                        capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('Commands:', result.stdout)
                self.assertIn('user-launched', result.stdout)

    def test_every_listed_command_has_a_route(self):
        listed = {(kind, name) for kind, names in COMMANDS.items() for name in names}
        self.assertEqual(listed, set(ROUTES))

    def test_gallery_route_forwards_flags_without_running(self):
        calls = []
        with patch('utils.cli.commands.import_module', return_value=SimpleNamespace(main=calls.append)) as loader:
            dispatch('benchmark', ['gallery', '--config', 'example.yaml', 'evaluate'])
            loader.assert_called_once_with('utils.experiments.gallery_ablation.command')
        self.assertEqual(calls, [['--config', 'example.yaml', 'evaluate']])

    def test_unknown_command_exits(self):
        with self.assertRaises(SystemExit):
            dispatch('benchmark', ['cityflow'])

    def test_config_paths_remain_at_project_root(self):
        self.assertEqual(ROOT, Path(__file__).resolve().parents[3])


if __name__ == '__main__':
    unittest.main()
