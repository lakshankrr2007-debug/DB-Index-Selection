"""Synthetic integration tests. These do NOT validate TPC-H performance."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name('bayesian_ga_benchmark.py')

class BenchmarkTests(unittest.TestCase):
    def run_suite(self, folder, seeds, bits=8, budget=20):
        subprocess.run([sys.executable,str(SCRIPT),'--demo','--seeds',*map(str,seeds),
                        '--demo-bits',str(bits),'--budget',str(budget),'--initial-samples','8',
                        '--population','12','--generations','5','--output-dir',str(folder)],
                       check=True,stdout=subprocess.DEVNULL)
        return {(r['seed'],r['method']):r for p in folder.glob('*_seed*.json')
                for r in [json.loads(p.read_text())]}
    def test_ten_paired_seeds_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs = self.run_suite(root/'ten',range(1,11))
            self.assertEqual(len(runs),20)
            for seed in range(1,11):
                a,b = runs[seed,'pure_ga'],runs[seed,'bayesian_ga']
                self.assertEqual(a['warmup_bits'],b['warmup_bits'])
                for r in (a,b):
                    self.assertEqual(r['status'],'completed')
                    self.assertEqual(len(r['observations']),20)
                    self.assertEqual(r['accounting']['search_configuration_evaluations'],20)
                    self.assertEqual(r['accounting']['final_validation_configuration_evaluations'],1)
                    self.assertIn(r['final_best']['bits'],r['observations'])
                    self.assertEqual(r['final_best']['remeasured_metrics']['fitness'],
                                     min(x['fitness'] for x in r['observations'].values()))
                    ys = [h['best_measured_fitness'] for h in r['history']]
                    self.assertTrue(all(y<=x for x,y in zip(ys,ys[1:])))
                self.assertEqual(len(b['online_predictions_before_measurement']),12)
            repeated = self.run_suite(root/'repeat',[1])
            for method in ('pure_ga','bayesian_ga'):
                self.assertEqual(list(runs[1,method]['observations']),list(repeated[1,method]['observations']))
            self.assertTrue((root/'ten'/'comparison.png').exists())
            stats = json.loads((root/'ten'/'statistics.json').read_text())
            self.assertEqual(stats['methods']['pure_ga']['fitness']['n'],10)
    def test_exhausted_space_terminates_and_finds_exact_best(self):
        with tempfile.TemporaryDirectory() as d:
            runs = self.run_suite(Path(d)/'full',[3],bits=5,budget=32)
            a,b = runs[3,'pure_ga'],runs[3,'bayesian_ga']
            self.assertEqual(len(a['observations']),32)
            self.assertEqual(len(b['observations']),32)
            self.assertEqual(a['final_best']['bits'],b['final_best']['bits'])

if __name__ == '__main__':
    unittest.main(verbosity=2)
