"""Independent outcome-label checks; no transcript or model execution."""

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from outcome_prediction.enrich import build, enrich_record


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/raw/opinions_deduplicated.jsonl'


def fixture(status='exact_citation_date', code='1'):
    return {
        'record_id': 'example-1', 'case_group_id': 'scdb-example',
        'text_clean_sha256': 'original-text-hash',
        'text_clean': 'This ruling explicitly says who won; do not copy it into inputs.',
        'metadata': {'us_citation': {'value': '100 U.S. 200'}},
        'scdb': {
            'match_status': status,
            'source': {'url': 'https://example.test/scdb.zip', 'sha256': 'archive-hash'},
            'match_keys': {'us_citation': '100 U.S. 200', 'source_decision_date': '2000-01-01'},
            'raw_case': {'caseId': 'example', 'caseName': 'Example v. Example',
                         'usCite': '100 U.S. 200', 'partyWinning': code,
                         'term': '1999', 'voteUnclear': '1', 'splitVote': '2',
                         'dateArgument': '10/1/1999', 'dateRearg': None,
                         'dateDecision': '1/1/2000'},
        },
    }


class OutcomeLabelTests(unittest.TestCase):
    def test_checked_codes_have_distinct_binary_and_unclear_answers(self):
        for code, target, status in [('1', 1, 'usable'), ('0', 0, 'usable'),
                                     ('2', None, 'unclear_outcome'),
                                     (None, None, 'missing_outcome')]:
            with self.subTest(code=code):
                row = enrich_record(fixture(code=code), '/source.jsonl', 'source-hash')
                self.assertEqual(row['target_name'], 'petitioner_favorable')
                self.assertEqual((row['target_value'], row['label_status']), (target, status))
                self.assertEqual(row['party_winning_raw'], code)
                self.assertTrue(row['label_reason'])
        # Favorable includes partial success: this is not a complete-victory label.
        positive = enrich_record(fixture(), '/source.jsonl', 'source-hash')
        self.assertIn('partial', positive['label_reason'])

    def test_date_review_never_supplies_a_training_target(self):
        for code in ('0', '1', '2'):
            with self.subTest(code=code):
                row = enrich_record(fixture('exact_citation_needs_date_review', code), 'source', 'hash')
                self.assertIsNone(row['target_value'])
                self.assertEqual(row['label_status'], 'needs_date_review')
                self.assertEqual(row['party_winning_raw'], code)
                self.assertFalse(row['oral_argument_era_candidate'])

    def test_unjoined_records_remain_unknown_with_matching_evidence(self):
        for status, expected in [('unmatched', 'unmatched_case'),
                                 ('ambiguous_citation', 'ambiguous_case')]:
            with self.subTest(status=status):
                source = fixture(status)
                source['scdb'] = {'match_status': status, 'raw_case': None,
                                  'candidate_case_ids': ['case-A', 'case-B']}
                row = enrich_record(source, 'source', 'hash')
                self.assertIsNone(row['target_value'])
                self.assertIsNone(row['scdb_case_id'])
                self.assertEqual(row['label_status'], expected)
                self.assertEqual(row['source']['scdb_candidate_case_ids'], ['case-A', 'case-B'])
                self.assertEqual(row['us_citation'], '100 U.S. 200')

    def test_preserves_provenance_and_flags_without_inventing_trial_defendant(self):
        source = fixture()
        original = copy.deepcopy(source)
        row = enrich_record(source, '/source.jsonl', 'full-file-hash')
        self.assertEqual(source, original)
        self.assertEqual(row['source_text_sha256'], source['text_clean_sha256'])
        self.assertEqual(row['case_group_id'], source['case_group_id'])
        self.assertEqual(row['source']['scdb_source'], source['scdb']['source'])
        self.assertEqual(row['source']['scdb_match_keys'], source['scdb']['match_keys'])
        self.assertEqual(row['source']['dataset_sha256'], 'full-file-hash')
        self.assertEqual(row['vote_unclear_raw'], '1')
        self.assertEqual(row['split_vote_raw'], '2')
        self.assertEqual(row['target_value'], 1)
        self.assertIsNone(row['original_trial_defendant_side'])
        self.assertIsNone(row['original_trial_defendant_outcome'])
        self.assertTrue(row['original_trial_defendant_reason'])
        self.assertFalse(row['forecasting_input_allowed'])
        self.assertNotIn('text_clean', row)
        self.assertNotIn('text_raw', row)

    def test_modern_lookup_candidate_is_not_a_transcript_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.jsonl'
            old = fixture(); old['record_id'] = 'old'; old['scdb']['raw_case']['term'] = '1954'
            modern = fixture(); modern['record_id'] = 'modern'; modern['scdb']['raw_case']['term'] = '1955'
            source.write_text('\n'.join(json.dumps(row) for row in (old, modern)) + '\n')
            summary = build(source, Path(tmp) / 'output')
            self.assertEqual(summary['modern_candidate_record_ids'], ['modern'])
            self.assertFalse(summary['transcript_availability_checked_by_this_command'])
            self.assertFalse(summary['model_trained_by_this_command'])


@unittest.skipUnless(SOURCE.is_file(), 'Download the original source corpus to run real-source checks')
class RealSourceCommandTests(unittest.TestCase):
    def test_real_offline_cli_preserves_source_and_repeats_exact_bytes(self):
        before_bytes = SOURCE.read_bytes()
        before_hash = hashlib.sha256(before_bytes).hexdigest()
        original = [json.loads(line) for line in before_bytes.decode().splitlines() if line.strip()]
        guard = r'''
import json, os, runpy, sys
from pathlib import Path
source, output, audit_path = sys.argv[1:]
opened = set()
forbidden = ('sklearn', 'torch', 'spacy', 'flair', 'stanza', 'nltk', 'joblib', 'scotus_pos')
def audit(event, args):
    if event.startswith('socket.'):
        raise AssertionError('Network access is forbidden in an offline label build')
    if event == 'import' and any(args[0] == p or args[0].startswith(p + '.') for p in forbidden):
        raise AssertionError('No tagger or model imports allowed: ' + args[0])
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        name = os.path.abspath(os.fsdecode(args[0])).replace('\\', '/')
        if name.endswith('/data/gold/test.tsv') or name.endswith('/data/tagged/test.tsv'):
            raise AssertionError('Final POS test access prohibited: ' + name)
        opened.add(name)
sys.addaudithook(audit)
sys.argv = ['outcome_prediction.enrich', '--source', source, '--output-dir', output]
runpy.run_module('outcome_prediction.enrich', run_name='__main__')
Path(audit_path).write_text(json.dumps(sorted(opened)))
'''
        with tempfile.TemporaryDirectory() as tmp:
            output_sets = []
            for attempt in ('first', 'second'):
                directory, audit = Path(tmp) / attempt, Path(tmp) / (attempt + '-audit.json')
                result = subprocess.run([sys.executable, '-c', guard, str(SOURCE), str(directory), str(audit)],
                                        cwd=ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('153 outcome rows; 62 usable labels', result.stdout)
                self.assertIn(str(SOURCE), json.loads(audit.read_text()))
                output_sets.append({name: (directory / name).read_bytes()
                                    for name in ('ruling_outcomes.jsonl', 'coverage.json')})
            self.assertEqual(output_sets[0], output_sets[1])
            rows = [json.loads(line) for line in output_sets[0]['ruling_outcomes.jsonl'].decode().splitlines()]
            summary = json.loads(output_sets[0]['coverage.json'])
        self.assertEqual(SOURCE.read_bytes(), before_bytes)
        self.assertEqual(len(rows), 153)
        self.assertEqual([row['record_id'] for row in rows], [row['record_id'] for row in original])
        self.assertEqual(Counter(row['label_status'] for row in rows),
                         {'usable': 62, 'needs_date_review': 33, 'unclear_outcome': 3,
                          'unmatched_case': 52, 'ambiguous_case': 3})
        independent = Counter()
        modern = []
        for original_row, row in zip(original, rows):
            raw = original_row['scdb'].get('raw_case') or {}
            checked = original_row['scdb']['match_status'] == 'exact_citation_date'
            expected = int(raw['partyWinning']) if checked and raw.get('partyWinning') in ('0', '1') else None
            self.assertEqual(row['target_value'], expected)
            self.assertEqual(row['source']['dataset_sha256'], before_hash)
            self.assertEqual(row['source_text_sha256'], original_row['text_clean_sha256'])
            self.assertEqual(row['source']['scdb_source'], original_row['scdb'].get('source'))
            self.assertEqual(row['party_winning_raw'], raw.get('partyWinning'))
            self.assertEqual(row['vote_unclear_raw'], raw.get('voteUnclear'))
            self.assertEqual(row['split_vote_raw'], raw.get('splitVote'))
            self.assertIsNone(row['original_trial_defendant_side'])
            self.assertIsNone(row['original_trial_defendant_outcome'])
            self.assertFalse(row['forecasting_input_allowed'])
            if expected is not None:
                independent[expected] += 1
                if int(raw['term']) >= 1955:
                    modern.append(row['record_id'])
        self.assertEqual(independent, {0: 34, 1: 28})
        self.assertEqual(summary['usable_target_counts'], {'0': 34, '1': 28})
        self.assertEqual(summary['label_status_counts'], dict(Counter(row['label_status'] for row in rows)))
        self.assertEqual(len(modern), 21)
        self.assertEqual(summary['modern_candidate_record_ids'], modern)
        self.assertFalse(summary['transcript_availability_checked_by_this_command'])
        self.assertFalse(summary['model_trained_by_this_command'])


if __name__ == '__main__':
    unittest.main()
