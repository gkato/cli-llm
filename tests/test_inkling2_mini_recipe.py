import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from click.testing import CliRunner
from ml.cli import cli
from ml.config import get_models

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/Inkling2-Mini-TensorFold-DSpark.sh'


class InklingRecipeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.recipe = self.root / 'recipe'
        (self.recipe / '.git').mkdir(parents=True)
        (self.recipe / 'scripts').mkdir()
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.model = get_models()['inkling-2-mini-tensorfold-dspark']
        git = self.bin / 'git'
        git.write_text('#!/bin/bash\ncase "$3" in\nrev-parse) echo "$TEST_PIN";;\nstatus) printf "%s" "${TEST_DIRTY:-}";;\n*) exit 99;;\nesac\n')
        git.chmod(0o755)
        self.env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}',
                    'INKLING_TF_RECIPE_DIR': str(self.recipe),
                    'INKLING_TF_RUNTIME_DIR': str(self.root),
                    'INKLING_TF_PROJECT_ENV_FILE': str(self.root / 'missing.env'),
                    'TEST_PIN': self.model['upstream_revision'], 'API_KEY': ''}

    def run_action(self, action, **env):
        return subprocess.run(['bash', str(SCRIPT), action], env={**self.env, **env}, text=True, capture_output=True)

    def test_prepare_forces_private_endpoint_and_pinned_artifacts(self):
        prepare = self.recipe / 'scripts/prepare.sh'
        prepare.write_text('#!/bin/bash\nprintf "%s\\n" "$HOST" "$HF_REVISION" "$DRAFTER_REV" "$CONTEXT"\n')
        prepare.chmod(0o755)
        result = self.run_action('prepare', HOST='0.0.0.0', HF_REVISION='main', INKLING_TF_CONTEXT='131072')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ['127.0.0.1', self.model['model_revision'], self.model['speculative_draft_revision'], '131072'])

    def test_rejects_wrong_commit_and_staged_or_unstaged_edits(self):
        for env in ({'TEST_PIN': 'wrong'}, {'TEST_DIRTY': 'M  start.sh'}, {'TEST_DIRTY': ' M start.sh'}):
            with self.subTest(env=env):
                result = self.run_action('configure', **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.recipe / '.env').exists())

    def test_start_requires_proxy_key_before_any_launch(self):
        result = self.run_action('start')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('API_KEY is missing', result.stderr)
        self.assertFalse((self.recipe / '.env').exists())

    def test_prepare_propagates_upstream_failure(self):
        prepare = self.recipe / 'scripts/prepare.sh'
        prepare.write_text('#!/bin/bash\nexit 42\n')
        prepare.chmod(0o755)
        self.assertEqual(self.run_action('prepare').returncode, 42)

    @patch('ml.cli.subprocess.run')
    def test_cli_dispatch_and_exit_code(self, run):
        run.return_value = SimpleNamespace(returncode=17)
        result = CliRunner().invoke(cli, ['inkling2-mini-tensorfold', 'prepare'])
        self.assertEqual(result.exit_code, 17)
        self.assertEqual(run.call_args.args[0], [str(SCRIPT), 'prepare'])
