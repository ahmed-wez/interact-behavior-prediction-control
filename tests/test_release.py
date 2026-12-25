"""Check public evidence consistency without importing a neural experiment."""
import ast
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import struct
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'analysis' / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReleaseChecks(unittest.TestCase):
    def test_literal_sequence_counts_and_scope(self):
        r = load_module('reproduce_summary').reproduce()
        self.assertEqual(r['V105']['cubic'], dict(n=128, exact=5, first_token=85))
        self.assertEqual(r['V105']['proper_A']['exact'], 111)
        self.assertEqual(r['V105']['receiver_A']['exact'], 115)
        self.assertIn('UNEVALUABLE', r['V105_family_status'])
        self.assertEqual(r['neural_models_loaded'], 0)

    def test_decoding_does_not_become_a_repair(self):
        r = load_module('reproduce_summary').reproduce()
        self.assertEqual(r['V110_decoding'], dict(n=64, all_bits=64, actual_correct=32, direct_probe_correct=41))
        self.assertEqual(r['conflict_pairs'], 8)
        self.assertEqual(r['reversed_conflict_pairs'], 8)

    def test_acquisition_failure_and_order_pairing(self):
        r = load_module('reproduce_summary').reproduce()
        for arm in r['acquisition'].values():
            self.assertEqual(arm['active'], 48)
            self.assertFalse(arm['witness'])
        self.assertFalse(r['curriculum_gates']['active_exact'])
        self.assertFalse(r['curriculum_gates']['all_components_exact'])
        self.assertEqual(r['matched_order']['curriculum']['regressions'], 5)
        self.assertEqual(r['matched_order']['shuffled']['regressions'], 35)
        self.assertEqual(r['extra_shuffled_retention_regressions'], 30)
        self.assertEqual(r['matched_order']['shuffled']['world_retained'], 20)
        self.assertEqual(r['matched_order']['shuffled']['old_game_retained'], 25)

    def test_budget_is_incremental_and_does_not_start_resources(self):
        r = load_module('calculate_budget').calculate()
        self.assertAlmostEqual(sum(x['cost_usd'] for x in r['items']) + r['contingency_usd'], 45)
        self.assertEqual(sum(x['jobs'] for x in r['milestones']) * 20 / 60, 32)
        self.assertEqual(r['API_requests'], 0)
        self.assertEqual(r['paid_model_judges'], 0)
        self.assertIn('No paid resource', r['current_execution_authorization'])

    def test_released_source_versions_match_the_manifest(self):
        manifest = json.loads((ROOT / 'docs/source_provenance.json').read_bytes())
        self.assertTrue(manifest['no_weights_or_native_archives'])
        for row in manifest['files']:
            if not row['status'].startswith('released'):
                continue
            if row['study'] == 'current_audit_and_mathematics':
                p = ROOT / 'science' / row['path']
            elif row['study'] == 'unrun_gate_candidate':
                p = ROOT / 'experiments/unrun_gate_candidate' / row['path']
            else:
                p = ROOT / 'experiments/historical' / row['study'] / row['path']
            self.assertEqual(sha256(p.read_bytes()).hexdigest(), row['public_sha256'])
            if p.suffix == '.py':
                ast.parse(p.read_bytes())

    def test_figures_are_separate_valid_artifacts(self):
        images = sorted((ROOT / 'figures').glob('*.png'))
        self.assertEqual(len(images), 6)
        for png in images:
            blob = png.read_bytes()
            self.assertEqual(blob[:8], b'\x89PNG\r\n\x1a\n')
            width, height = struct.unpack('>II', blob[16:24])
            self.assertGreaterEqual(width, 2200)
            self.assertGreaterEqual(height, 1200)
            ET.parse(png.with_suffix('.svg'))

    def test_no_private_payload_or_obvious_credential(self):
        secret = re.compile(r'(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{35,}|hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9_-]{25,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)')
        forbidden = {'.pt', '.pth', '.safetensors', '.npz', '.npy', '.pdf', '.docx', '.pptx'}
        for p in ROOT.rglob('*'):
            if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts:
                continue
            self.assertNotIn(p.suffix, forbidden)
            self.assertNotIn(p.name, {'sessions.json', 'kaggle.json', 'pilot_results.zip', 'native_records.zip'})
            if p.suffix in ('.py', '.json', '.md', '.txt') or p.name in {'README.md', 'NOTICE'}:
                text = p.read_text()
            elif p.name.endswith('.json.gz'):
                text = gzip.decompress(p.read_bytes()).decode()
            else:
                continue
            self.assertIsNone(secret.search(text), str(p.relative_to(ROOT)))
            self.assertNotIn('/' + 'Users/', text)


if __name__ == '__main__':
    unittest.main()
