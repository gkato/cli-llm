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
SCRIPT = ROOT / 'scripts/Qwen4-35B-FP8-TensorFold-DSpark.sh'


class Qwen4RecipeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='qwen4 test ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.recipe = self.root / 'recipe'
        (self.recipe / '.git').mkdir(parents=True)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.model = get_models()['qwen4-35b-a3b-fp8-tensorfold-dspark']
        self.stub('git', 'case "$3" in\nrev-parse) echo "$TEST_PIN";;\nstatus) printf "%s" "${TEST_DIRTY:-}";;\n*) exit 99;;\nesac')
        self.env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}',
                    'QWEN4_TF_RECIPE_DIR': str(self.recipe),
                    'QWEN4_TF_RUNTIME_DIR': str(self.root),
                    'QWEN4_TF_PROJECT_ENV_FILE': str(self.root / 'missing.env'),
                    'TEST_PIN': self.model['upstream_revision'], 'API_KEY': ''}

    def stub(self, name, body):
        path = self.bin / name
        path.write_text('#!/bin/bash\n' + body + '\n')
        path.chmod(0o755)

    def run_action(self, action, **env):
        return subprocess.run(['bash', str(SCRIPT), action], env={**self.env, **env}, text=True, capture_output=True)

    def test_config_quotes_paths_and_enforces_private_pinned_model(self):
        result = self.run_action('configure', HOST='0.0.0.0', MODEL_DIR='/wrong', CYBER='1', LOOP_PASSES='3')
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(['bash', '-c', 'source "$1"; printf "%s\\n" "$HOST" "$MODEL_DIR" "$DFLASH_DIR" "$CYBER" "$LOOP_PASSES"', '_', str(self.recipe / '.env')], text=True, capture_output=True)
        values = result.stdout.splitlines()
        self.assertEqual(values[0], '127.0.0.1')
        self.assertEqual(values[1], str(self.root / 'hf-cache/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots' / self.model['model_revision']))
        self.assertTrue(values[2].endswith(self.model['speculative_draft_revision']))
        self.assertEqual(values[3:], ['0', '1'])
        self.assertIn('PROMPT_CACHE_GIB=16', (self.recipe / '.env').read_text())

    def test_rejects_wrong_revision_dirty_checkout_and_invalid_profile(self):
        for env in ({'TEST_PIN': 'wrong'}, {'TEST_DIRTY': ' M start.sh'},
                    {'QWEN4_TF_CONTEXT': '1048577'}, {'QWEN4_TF_MODEL_REVISION': 'main'}):
            with self.subTest(env=env):
                result = self.run_action('configure', **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.recipe / '.env').exists())

    def test_start_requires_key_before_launch(self):
        result = self.run_action('start')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('API_KEY is missing', result.stderr)
        self.assertFalse((self.recipe / '.env').exists())

    def test_build_records_image_id_and_propagates_failure(self):
        image = 'sha256:' + 'a' * 64
        self.stub('docker', 'if [[ "$1" == build ]]; then exit "${BUILD_EXIT:-0}"; fi\necho ' + image)
        result = self.run_action('prepare', BUILD_EXIT='42')
        self.assertEqual(result.returncode, 42)
        self.assertFalse((self.root / 'image-id').exists())
        result = self.run_action('prepare')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'image-id').read_text().strip(), image)
        self.assertIn('IMAGE=' + image, (self.recipe / '.env').read_text())

    def test_download_uses_exact_snapshots_and_includes_tokenizer_files(self):
        # Execute the downloader with a fake HF SDK; no network or weights.
        (self.root / 'huggingface_hub.py').write_text('import json\ndef snapshot_download(*args, **kw):\n print(json.dumps([args,kw]))\n')
        result = self.run_action('download', PYTHONPATH=str(self.root))
        self.assertEqual(result.returncode, 0, result.stderr)
        import json
        calls = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([c[1]['revision'] for c in calls], [self.model['model_revision'], self.model['speculative_draft_revision']])
        self.assertTrue(all('allow_patterns' not in c[1] for c in calls))
        result = self.run_action('download', PYTHONPATH=str(self.root), QWEN4_TF_DFLASH='0')
        self.assertEqual(len(result.stdout.splitlines()), 1)

    @patch('ml.cli.subprocess.run')
    def test_cli_dispatch_and_exit_code(self, run):
        run.return_value = SimpleNamespace(returncode=17)
        result = CliRunner().invoke(cli, ['qwen4-35b-fp8-tensorfold', 'PREPARE'])
        self.assertEqual(result.exit_code, 17)
        self.assertEqual(run.call_args.args[0], [str(SCRIPT), 'prepare'])
