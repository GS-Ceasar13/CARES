"""Independent review: synthetic algebra and read-only raw identity checks.

Never invokes score or computes correctness labels on real inputs.
"""
import importlib.util
import itertools
import json
from collections import defaultdict
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'bundle_r1'
spec = importlib.util.spec_from_file_location('reviewed_gate', ROOT / 'gate_diagnosis.py')
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)


class IndependentChecks(unittest.TestCase):
    def test_exhaustive_tied_auc_ap(self):
        # Pairwise AUC and threshold-wise AP independently calculated.
        for n in range(1, 5):
            for pairs in itertools.product(tuple(itertools.product((0, 1), (0., .5, 1.))), repeat=n):
                y, scores = map(list, zip(*pairs))
                got = gd.rank_metrics(y, scores)
                pos = sum(y)
                if 0 < pos < n:
                    wins = [float(a > b) + .5 * (a == b)
                            for ya, a in pairs if ya for yb, b in pairs if not yb]
                    self.assertAlmostEqual(got['roc_auc'], sum(wins) / len(wins))
                else:
                    self.assertIsNone(got['roc_auc'])
                if pos:
                    ap = 0.
                    for threshold in sorted(set(scores), reverse=True):
                        accepted = [lab for lab, val in pairs if val >= threshold]
                        added = sum(lab for lab, val in pairs if val == threshold)
                        ap += added / pos * sum(accepted) / len(accepted)
                    self.assertAlmostEqual(got['average_precision'], ap)
                else:
                    self.assertIsNone(got['average_precision'])

    def test_exhaustive_exact_k_oracle_and_curves(self):
        n = 4
        for states in itertools.product(tuple(itertools.product((0, 1), repeat=2)), repeat=n):
            rows = [dict(qid=str(i), head='0', image_sha256='%064x' % (i+1),
                         base_em=b, candidate_em=a, base_recall=float(b),
                         candidate_recall=float(a), selected=False,
                         risk_score=-float(i), question_mean=0., joint_similarity=0.)
                    for i, (b, a) in enumerate(states)]
            curve = gd.coverage_curve(rows, 'risk_score')
            for k in range(n+1):
                for i, row in enumerate(rows):
                    row['selected'] = i < k
                got = gd.decomposition(rows)
                best = max(sum(a if i in choice else b for i, (b, a) in enumerate(states))
                           for choice in itertools.combinations(range(n), k)) / n
                self.assertAlmostEqual(got['oracle_em_at_original_k'], best)
                self.assertAlmostEqual(curve[k]['open_em'], got['cares_em'])
                self.assertAlmostEqual(got['oracle_minus_cares'], got['oracle_em'] - got['cares_em'])
                self.assertAlmostEqual(got['cares_minus_always'], got['rejected_harm'] - got['rejected_gain'])

    def test_heterogeneous_heads_precede_unequal_cluster_bootstrap(self):
        rows = []
        for q in range(3):
            for h in range(3):
                rows.append(dict(qid=str(q), head=str(h), image_sha256='%064x' % (1 if q < 2 else 2),
                                 base_em=0, candidate_em=1, selected=h < q))
        ci = gd.cluster_intervals(rows, replicates=1000, seed=71)['coverage']
        self.assertAlmostEqual(ci['estimate'], 1/3)
        self.assertEqual(ci['n_qids'], 3)
        self.assertEqual(ci['n_clusters'], 2)
        self.assertAlmostEqual(ci['ci95'][0], 1/6)
        self.assertAlmostEqual(ci['ci95'][1], 2/3)
        self.assertNotIn('p_value', ci)

    def test_readonly_bundle_population_and_policy_identity(self):
        # Identity checks only: never normalize/score answer strings here.
        gd.verify_bundle(ROOT)
        test = gd._read_jsonl(ROOT / 'test_inputs.jsonl')
        train = gd._read_jsonl(ROOT / 'train_inputs.jsonl')
        self.assertEqual(len(test), 12606)
        self.assertEqual(len(train), 26366)
        grouped = defaultdict(list)
        for split, population in [('test', test), ('train', train)]:
            for row in population:
                grouped[split, row['dataset'], row['head']].append(row)
                gd._policy_check(row, tolerance=1e-7 if split == 'train' else 0.)
        for ds, ntest, ntrain in [('vqarad', 200, 1793), ('slake', 645, 4919), ('pathvqa', 3357, 19654)]:
            cohorts = []
            for head in gd.HEADS:
                t = grouped['test', ds, head]
                tr = grouped['train', ds, head]
                self.assertEqual(len(t), ntest)
                self.assertEqual({r['atype'] for r in t}, {'OPEN'})
                cohorts.append({r['qid'] for r in t})
                self.assertEqual(len(cohorts[-1]), ntest)
                tp = {(r['lambda_harm'], r['threshold']) for r in t}
                rp = {(r['lambda_harm'], r['threshold']) for r in tr}
                self.assertEqual(len(tp), 1)
                self.assertEqual(tp, rp)
                self.assertTrue(all(r['cares'] == (r['injected'] if r['selected'] else r['plain']) for r in t))
            self.assertEqual(cohorts[0], cohorts[1])
            self.assertEqual(cohorts[0], cohorts[2])
            ds_train = [r for r in train if r['dataset'] == ds]
            self.assertEqual(len(ds_train), ntrain)
            self.assertEqual(len({r['qid'] for r in ds_train}), ntrain)
            folds = defaultdict(set)
            for r in ds_train:
                folds[r['image_sha256']].add(r['head'])
            self.assertTrue(all(len(v) == 1 for v in folds.values()))
            by_qid = defaultdict(set)
            for r in test:
                if r['dataset'] == ds:
                    by_qid[r['qid']].add((r['answer'], r['plain'], r['image_sha256']))
            self.assertTrue(all(len(v) == 1 for v in by_qid.values()))
        self.assertFalse((ROOT / 'scores').exists())


if __name__ == '__main__':
    unittest.main()
