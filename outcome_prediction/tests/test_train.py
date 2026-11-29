"""Synthetic outcome-model checks; no real-case model is fitted here."""

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from outcome_prediction.features import FEATURE_NAMES, feature_schema
from outcome_prediction.train import train_outcome_model


def synthetic_rows():
    schema = feature_schema()
    rows = []
    for i in range(12):
        fraction = (i + 1) / 20
        values = []
        for name in schema['taggers']:
            values.extend(fraction if tag == 'NN' else 1 - fraction if tag == 'VB' else 0
                          for tag in schema['tags'])
        oral = i % 3 == 0
        rows.append({'record_id': f'fixture-{i}', 'scdb_case_id': f'case-{i}', 'case_group_id': f'group-{i}',
                     'target_name': 'petitioner_favorable', 'label_status': 'usable', 'target_value': int(i >= 6),
                     'text_source': 'oral_argument' if oral else 'written_ruling',
                     'text_time': 'predecision' if oral else 'postdecision',
                     'X': values, 'feature_schema_sha256': schema['schema_sha256']})
    return rows, schema


def independent_scores(rows, prediction_key):
    matrix = [[0, 0], [0, 0]]
    for row in rows:
        matrix[row['target_value']][row[prediction_key]] += 1
    class_f1 = []
    for label in (0, 1):
        tp = matrix[label][label]
        denominator = sum(matrix[label]) + sum(row[label] for row in matrix)
        class_f1.append(2 * tp / denominator if denominator else 0)
    return (matrix, sum(matrix[i][i] for i in (0, 1)) / len(rows), sum(class_f1) / 2)


class OutcomeTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.schema = synthetic_rows()
        cls.fits = []
        original_fit = RandomForestClassifier.fit
        def record_fit(estimator, x, y, *args, **kwargs):
            cls.fits.append((np.array(x, copy=True), np.array(y, copy=True), estimator.get_params()))
            return original_fit(estimator, x, y, *args, **kwargs)
        with patch.object(RandomForestClassifier, 'fit', new=record_fit):
            cls.model, cls.report, cls.oof = train_outcome_model(cls.rows, cls.schema)

    def test_every_case_predicted_once_from_other_cases_and_baseline_uses_training_labels(self):
        self.assertEqual(len(self.oof), 12)
        self.assertEqual([row['record_id'] for row in self.oof], [row['record_id'] for row in self.rows])
        self.assertEqual(len(self.fits), 6)  # Five validation forests and one all-development bundle.
        by_case = {row['scdb_case_id']: row for row in self.rows}
        held_out = []
        nn_column = FEATURE_NAMES.index('NLTK:NN')
        identity = {row['X'][nn_column]: row['scdb_case_id'] for row in self.rows}
        observed_majorities = set()
        for fold, (fit_x, fit_y, settings) in zip(self.report['folds'], self.fits[:-1]):
            training, validation = set(fold['training_case_ids']), set(fold['validation_case_ids'])
            self.assertFalse(training & validation)
            self.assertEqual(training | validation, set(by_case))
            self.assertEqual({identity[value] for value in fit_x[:, nn_column]}, training)
            self.assertEqual(Counter(map(int, fit_y)), Counter(by_case[key]['target_value'] for key in training))
            self.assertEqual(settings['n_estimators'], 200)
            self.assertEqual(settings['min_samples_leaf'], 2)
            self.assertEqual(settings['max_features'], 'sqrt')
            self.assertEqual(settings['random_state'], 18)
            counts = Counter(by_case[key]['target_value'] for key in training)
            majority = 1 if counts[1] > counts[0] else 0
            observed_majorities.add(majority)
            self.assertEqual(fold['training_majority_label'], majority)
            for row in self.oof:
                if row['scdb_case_id'] in validation:
                    self.assertEqual(row['training_majority_prediction'], majority)
                    self.assertEqual(row['fold'], fold['fold'])
                    self.assertTrue(0 <= row['probability_1'] <= 1)
            held_out.extend(validation)
        self.assertEqual(Counter(held_out), Counter({key: 1 for key in by_case}))
        # Some training folds have a different majority from the full-data tie.
        self.assertEqual(observed_majorities, {0, 1})
        self.assertEqual(len(self.fits[-1][0]), 12)
        self.assertFalse(self.report['final_test_evaluated'])
        self.assertFalse(self.report['held_out_final_test_created'])

    def test_hand_recounted_overall_and_source_metrics_reconcile(self):
        for output_name, key in [('random_forest', 'prediction'),
                                 ('training_majority_baseline', 'training_majority_prediction')]:
            matrix, accuracy, macro_f1 = independent_scores(self.oof, key)
            self.assertEqual(self.report[output_name]['confusion']['matrix'], matrix)
            self.assertEqual(self.report[output_name]['confusion']['rows'], 'gold')
            self.assertAlmostEqual(self.report[output_name]['accuracy'], accuracy)
            self.assertAlmostEqual(self.report[output_name]['macro_f1'], macro_f1)
            subgroup_correct = 0
            for source, metrics in self.report['source_breakdowns'].items():
                selected = [row for row in self.oof if row['text_source'] == source]
                expected_matrix, expected_accuracy, expected_f1 = independent_scores(selected, key)
                self.assertEqual(metrics['cases'], len(selected))
                self.assertEqual(metrics['class_counts'], {str(label): sum(row['target_value'] == label for row in selected)
                                                          for label in (0, 1)})
                self.assertEqual(metrics[output_name]['confusion']['matrix'], expected_matrix)
                self.assertAlmostEqual(metrics[output_name]['accuracy'], expected_accuracy)
                self.assertAlmostEqual(metrics[output_name]['macro_f1'], expected_f1)
                subgroup_correct += sum(expected_matrix[i][i] for i in (0, 1))
            self.assertEqual(subgroup_correct, sum(matrix[i][i] for i in (0, 1)))

    def test_metadata_does_not_enter_inference_and_wrong_feature_order_is_rejected(self):
        expected = self.model.predict(self.rows, self.schema)
        changed = copy.deepcopy(self.rows)
        for row in changed:
            row.update(target_value=1-row['target_value'], text_source='different source',
                       scdb_case_id='different case', case_group_id='different group',
                       final_vote='outcome metadata must stay outside X')
        self.assertEqual(self.model.predict(changed, self.schema), expected)
        reversed_schema = copy.deepcopy(self.schema)
        reversed_schema['feature_names'] = list(reversed(reversed_schema['feature_names']))
        with self.assertRaisesRegex(ValueError, 'Inference schema differs'):
            self.model.predict(self.rows, reversed_schema)

    def test_duplicate_case_and_unusable_labels_are_rejected_before_fitting(self):
        duplicate = copy.deepcopy(self.rows)
        duplicate[1]['scdb_case_id'] = duplicate[0]['scdb_case_id']
        with self.assertRaisesRegex(ValueError, 'unique nonempty SCDB case ID'):
            train_outcome_model(duplicate, self.schema)
        invalid = copy.deepcopy(self.rows); invalid[0]['label_status'] = 'needs_date_review'
        with self.assertRaisesRegex(ValueError, 'Only usable binary'):
            train_outcome_model(invalid, self.schema)

    def test_cli_bundle_reloads_in_a_fresh_process_with_same_ordered_schema(self):
        root = Path(__file__).resolve().parents[2]
        guard = r'''
import os, runpy, sys
def audit(event,args):
    if event.startswith('socket.'):
        raise AssertionError('Synthetic model checks must stay offline')
    if event == 'open' and isinstance(args[0],(str,bytes,os.PathLike)):
        name=os.path.abspath(os.fsdecode(args[0])).replace('\\','/')
        if name.endswith('/data/gold/test.tsv') or name.endswith('/data/tagged/test.tsv') or name.endswith('/results/ensembles/ensemble.joblib'):
            raise AssertionError('Original POS test/model access prohibited')
sys.addaudithook(audit)
sys.argv=['outcome_prediction.train','--features',sys.argv[1],'--schema',sys.argv[2],'--output-dir',sys.argv[3]]
runpy.run_module('outcome_prediction.train',run_name='__main__')
'''
        loader = r'''
import json,sys
from pathlib import Path
from outcome_prediction.train import OutcomeModel
model=OutcomeModel.load(sys.argv[1])
rows=[json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
schema=json.loads(Path(sys.argv[3]).read_text())
print(json.dumps(model.predict(rows,schema)))
'''
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            feature_path, schema_path = directory / 'features.jsonl', directory / 'schema.json'
            feature_path.write_text('\n'.join(json.dumps(row) for row in self.rows) + '\n')
            schema_path.write_text(json.dumps(self.schema))
            output = directory / 'results'
            result = subprocess.run([sys.executable, '-c', guard, str(feature_path), str(schema_path), str(output)],
                                    cwd=root, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            reloaded = subprocess.run([sys.executable, '-c', loader, str(output / 'outcome_forest.joblib'),
                                       str(feature_path), str(output / 'feature_schema.json')],
                                      cwd=root, capture_output=True, text=True, timeout=60)
            self.assertEqual(reloaded.returncode, 0, reloaded.stdout + reloaded.stderr)
            self.assertEqual(json.loads(reloaded.stdout), self.model.predict(self.rows, self.schema))
            cli_oof = [json.loads(line) for line in (output / 'development_oof.jsonl').read_text().splitlines()]
            self.assertEqual(cli_oof, self.oof)
            report = json.loads((output / 'development_metrics.json').read_text())
            self.assertEqual(report['source_breakdowns'], self.report['source_breakdowns'])
            rendered = (output / 'report.md').read_text()
            for source, label in [('oral_argument', 'oral argument'), ('written_ruling', 'written ruling')]:
                selected = [row for row in cli_oof if row['text_source'] == source]
                _, accuracy, macro_f1 = independent_scores(selected, 'prediction')
                _, baseline_accuracy, baseline_f1 = independent_scores(selected, 'training_majority_prediction')
                zero = sum(row['target_value'] == 0 for row in selected)
                one = sum(row['target_value'] == 1 for row in selected)
                self.assertIn(f'| {label} | {len(selected)} | {zero} / {one} | '
                              f'{100 * accuracy:.2f}% | {macro_f1:.4f} | {100 * baseline_accuracy:.2f}% | {baseline_f1:.4f} |',
                              rendered)
            self.assertIn('not pre-decision forecasting', rendered)


@unittest.skipUnless(
    all((Path(__file__).resolve().parents[2] / name).is_file() for name in ('data/outcomes/features.jsonl', 'data/outcomes/feature_schema.json', 'results/outcomes/development_oof.jsonl', 'results/outcomes/development_metrics.json', 'results/outcomes/feature_schema.json', 'results/outcomes/report.md', 'results/outcomes/outcome_forest.joblib')),
    'Rebuild outcome artifacts to run saved-real-output checks')
class RealOutcomeReportTests(unittest.TestCase):
    def test_actual_saved_oof_metrics_and_folds_recount_without_retraining(self):
        root = Path(__file__).resolve().parents[2]
        directory = root / 'results/outcomes'
        feature_path = root / 'data/outcomes/features.jsonl'
        schema_path = root / 'data/outcomes/feature_schema.json'
        rows = list(map(json.loads, feature_path.read_text().splitlines()))
        oof = list(map(json.loads, (directory / 'development_oof.jsonl').read_text().splitlines()))
        report = json.loads((directory / 'development_metrics.json').read_text())
        schema = json.loads(schema_path.read_text())
        self.assertEqual(schema, json.loads((directory / 'feature_schema.json').read_text()))
        self.assertEqual([row['record_id'] for row in oof], [row['record_id'] for row in rows])
        self.assertEqual(len(rows), 62)
        by_case = {row['scdb_case_id']: row for row in rows}
        self.assertEqual(len(by_case), 62)
        for feature, saved in zip(rows, oof):
            for key in ('record_id', 'case_group_id', 'scdb_case_id', 'text_source', 'text_time', 'target_value'):
                self.assertEqual(feature[key], saved[key])
        predicted_once = []
        for fold in report['folds']:
            training, validation = set(fold['training_case_ids']), set(fold['validation_case_ids'])
            self.assertFalse(training & validation)
            self.assertEqual(training | validation, set(by_case))
            train_counts = {str(k): sum(by_case[key]['target_value'] == k for key in training) for k in (0, 1)}
            valid_counts = {str(k): sum(by_case[key]['target_value'] == k for key in validation) for k in (0, 1)}
            self.assertEqual(fold['training_class_counts'], train_counts)
            self.assertEqual(fold['validation_class_counts'], valid_counts)
            majority = 1 if train_counts['1'] > train_counts['0'] else 0
            self.assertEqual(fold['training_majority_label'], majority)
            for saved in oof:
                if saved['scdb_case_id'] in validation:
                    self.assertEqual(saved['fold'], fold['fold'])
                    self.assertEqual(saved['training_majority_prediction'], majority)
                    self.assertTrue(0 <= saved['probability_1'] <= 1)
            predicted_once.extend(validation)
        self.assertEqual(Counter(predicted_once), Counter({key: 1 for key in by_case}))
        for name, key in [('random_forest', 'prediction'), ('training_majority_baseline', 'training_majority_prediction')]:
            matrix, accuracy, f1 = independent_scores(oof, key)
            self.assertEqual(report[name]['confusion']['matrix'], matrix)
            self.assertEqual(report[name]['confusion']['rows'], 'gold')
            self.assertEqual(report[name]['confusion']['columns'], 'predicted')
            self.assertAlmostEqual(report[name]['accuracy'], accuracy)
            self.assertAlmostEqual(report[name]['macro_f1'], f1)
            total_correct = 0
            for source, breakdown in report['source_breakdowns'].items():
                selected = [row for row in oof if row['text_source'] == source]
                expected_matrix, expected_accuracy, expected_f1 = independent_scores(selected, key)
                self.assertEqual(breakdown['cases'], len(selected))
                self.assertEqual(breakdown['class_counts'], {str(k): sum(row['target_value'] == k for row in selected) for k in (0, 1)})
                self.assertEqual(breakdown[name]['confusion']['matrix'], expected_matrix)
                self.assertAlmostEqual(breakdown[name]['accuracy'], expected_accuracy)
                self.assertAlmostEqual(breakdown[name]['macro_f1'], expected_f1)
                total_correct += sum(expected_matrix[k][k] for k in (0, 1))
            self.assertEqual(total_correct, sum(matrix[k][k] for k in (0, 1)))
        self.assertEqual(sum(row['prediction'] == row['target_value'] for row in oof), 33)
        self.assertEqual(sum(row['training_majority_prediction'] == row['target_value'] for row in oof), 34)
        self.assertFalse(report['held_out_final_test_created'])
        self.assertFalse(report['final_test_evaluated'])
        self.assertEqual(report['input_files']['features_sha256'], hashlib.sha256(feature_path.read_bytes()).hexdigest())
        self.assertEqual(report['input_files']['schema_sha256'], hashlib.sha256(schema_path.read_bytes()).hexdigest())
        def canonical(value):
            return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self.assertEqual(report['feature_content_sha256'], canonical(rows))
        self.assertEqual(report['oof_content_sha256'], canonical(oof))
        rendered = (directory / 'report.md').read_text()
        self.assertIn('Random Forest | 53.23% | 0.5032', rendered)
        self.assertIn('Most common training outcome | 54.84% | 0.3542', rendered)
        self.assertIn('oral argument | 17 | 8 / 9 | 47.06% | 0.4396 | 47.06% | 0.3200', rendered)
        self.assertIn('written ruling | 45 | 26 / 19 | 55.56% | 0.4591 | 57.78% | 0.3662', rendered)
        self.assertIn('not pre-decision forecasting', rendered)

    def test_actual_saved_bundle_predicts_in_fresh_process_without_scoring_training_data(self):
        root = Path(__file__).resolve().parents[2]
        script = r'''
import json,os,sys
from pathlib import Path
def audit(event,args):
    if event.startswith('socket.'):
        raise AssertionError('Saved model verification must stay offline')
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        name=os.path.abspath(os.fsdecode(args[0])).replace('\\','/')
        if name.endswith('/data/gold/test.tsv') or name.endswith('/data/tagged/test.tsv') or name.endswith('/results/ensembles/ensemble.joblib'):
            raise AssertionError('Original POS final test/model access prohibited')
sys.addaudithook(audit)
from outcome_prediction.train import OutcomeModel
model=OutcomeModel.load('results/outcomes/outcome_forest.joblib')
rows=[json.loads(line) for line in Path('data/outcomes/features.jsonl').read_text().splitlines()]
schema=json.loads(Path('results/outcomes/feature_schema.json').read_text())
assert len(model.forest.estimators_)==200 and model.forest.n_features_in_==315
assert list(model.forest.classes_)==[0,1]
assert model.forest.get_params()['min_samples_leaf']==2
assert model.forest.get_params()['max_features']=='sqrt'
assert model.forest.get_params()['random_state']==18
predictions=model.predict(rows,schema)
assert len(predictions)==62
assert all(p['prediction'] in(0,1) and 0<=p['probability_1']<=1 for p in predictions)
print(json.dumps(predictions,sort_keys=True))
'''
        before = hashlib.sha256((root / 'results/outcomes/outcome_forest.joblib').read_bytes()).hexdigest()
        first = subprocess.run([sys.executable, '-c', script], cwd=root, capture_output=True, text=True, timeout=60)
        second = subprocess.run([sys.executable, '-c', script], cwd=root, capture_output=True, text=True, timeout=60)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        self.assertEqual(len(json.loads(first.stdout)), 62)
        self.assertEqual(hashlib.sha256((root / 'results/outcomes/outcome_forest.joblib').read_bytes()).hexdigest(), before)


if __name__ == '__main__':
    unittest.main()
