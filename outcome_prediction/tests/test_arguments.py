"""Independent text-selection fixtures; these tests never contact Oyez."""

import copy
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from outcome_prediction.arguments import CachedOyez, RetrievalError
from outcome_prediction.assemble import build, select_case_text
from outcome_prediction.enrich import build as build_outcomes


CASE_URL = 'https://api.oyez.org/cases/1971/70-18'
MEDIA_ONE = 'https://api.oyez.org/case_media/oral_argument_audio/101'
MEDIA_TWO = 'https://api.oyez.org/case_media/oral_argument_audio/102'


def unix(year, month, day):
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp())


def fixture():
    record = {'record_id': 'case-A', 'case_group_id': 'scdb-case-A',
              'text_clean': 'Written ruling one. Written ruling two.',
              'sentences': [{'sentence_id': 'written-A-1', 'text': 'Written ruling one.'},
                            {'sentence_id': 'written-A-2', 'text': 'Written ruling two.'}]}
    record['text_clean_sha256'] = hashlib.sha256(record['text_clean'].encode()).hexdigest()
    outcome = {'record_id': 'case-A', 'case_group_id': 'scdb-case-A', 'scdb_case_id': 'case-A',
               'target_name': 'petitioner_favorable', 'target_value': 1, 'label_status': 'usable',
               'us_citation': '410 U.S. 113', 'date_argument_raw': '12/13/1971',
               'date_reargument_raw': '10/11/1972', 'date_decision_raw': '1/22/1973',
               'source': {'dataset_path': '/source.jsonl', 'dataset_sha256': 'source-hash'}}
    case = {'citation': {'volume': 410, 'page': 113},
            'conclusion': 'DECISION TEXT MUST NEVER ENTER ORAL FEATURES',
            'timeline': [{'event': 'Argued', 'dates': [unix(1971, 12, 13)]},
                         {'event': 'Reargued', 'dates': [unix(1972, 10, 11)]},
                         {'event': 'Decided', 'dates': [unix(1973, 1, 22)]}],
            'oral_argument_audio': [{'id': 101, 'href': MEDIA_ONE}, {'id': 102, 'href': MEDIA_TWO}]}
    media_one = {'title': 'Oral Argument - December 13, 1971',
                 'transcript': {'sections': [{'turns': [
                     {'speaker': {'identifier': 'advocate-A'},
                      'text_blocks': [{'text': 'First advocate block.'}, {'text': 'Second block.'}]},
                     {'speaker': {'identifier': 'justice-A'},
                      'text_blocks': [{'text': 'Justice question?'}]},
                 ]}]}}
    media_two = {'title': 'Reargument - October 11, 1972',
                 'transcript': {'sections': [{'turns': [
                     {'speaker': {'identifier': 'advocate-B'},
                      'text_blocks': [{'text': 'Reargument response.'}]},
                 ]}]}}
    return record, outcome, {'oyez_case_url': CASE_URL}, {CASE_URL: case, MEDIA_ONE: media_one, MEDIA_TWO: media_two}


def fake_fetch(payloads):
    def fetch(url):
        payload = copy.deepcopy(payloads[url])
        encoded = json.dumps(payload, sort_keys=True).encode()
        return payload, {'url': url, 'sha256': hashlib.sha256(encoded).hexdigest(),
                         'retrieved_at': '2026-01-01T00:00:00+00:00',
                         'attribution': 'Oyez', 'license_url': 'https://creativecommons.org/licenses/by-nc/4.0/'}
    return fetch


class ArgumentSelectionTests(unittest.TestCase):
    def test_verified_arguments_and_reargument_stay_one_case_with_all_speakers(self):
        record, outcome, audit, payloads = fixture()
        row = select_case_text(record, outcome, audit, fake_fetch(payloads))
        self.assertEqual((row['record_id'], row['target_value']), ('case-A', 1))
        self.assertEqual((row['text_source'], row['text_time']), ('oral_argument', 'predecision'))
        self.assertEqual([unit['text'] for unit in row['units']],
                         ['First advocate block.\nSecond block.', 'Justice question?', 'Reargument response.'])
        self.assertEqual([unit['speaker_id'] for unit in row['units']],
                         ['advocate-A', 'justice-A', 'advocate-B'])
        self.assertEqual([unit['session_id'] for unit in row['units']], ['oyez-101', 'oyez-101', 'oyez-102'])
        expected_text = 'First advocate block.\nSecond block.\nJustice question?\nReargument response.'
        self.assertEqual(row['text_sha256'], hashlib.sha256(expected_text.encode()).hexdigest())
        self.assertFalse(row['oral_argument_audit']['partial_session_coverage'])
        self.assertEqual({source['url'] for source in row['sources']}, set(payloads))
        self.assertNotIn('DECISION TEXT', expected_text)
        self.assertNotIn('Written ruling', expected_text)

    def test_no_candidate_uses_only_original_written_units_without_fetching(self):
        record, outcome, _, _ = fixture()
        def forbidden_fetch(url):
            self.fail('A case without an audited candidate must not make a request')
        row = select_case_text(record, outcome, None, forbidden_fetch)
        self.assertEqual(row['text_source'], 'written_ruling')
        self.assertEqual(row['text_time'], 'postdecision')
        self.assertEqual([u['text'] for u in row['units']], [u['text'] for u in record['sentences']])
        self.assertTrue(all(u['session_id'] is None and u['speaker_id'] is None for u in row['units']))
        self.assertEqual(row['target_value'], outcome['target_value'])

    def test_empty_transcripts_fall_back_completely(self):
        record, outcome, audit, payloads = fixture()
        for url in (MEDIA_ONE, MEDIA_TWO):
            payloads[url]['transcript'] = None
        row = select_case_text(record, outcome, audit, fake_fetch(payloads))
        self.assertEqual(row['text_source'], 'written_ruling')
        self.assertEqual(row['source_reason'], 'no_verified_nonempty_oral_transcript')
        self.assertEqual(len(row['oral_argument_audit']['missing_text_sessions']), 2)
        self.assertEqual([u['unit_id'] for u in row['units']], ['written-A-1', 'written-A-2'])

    def test_date_conflict_discards_all_oral_text_including_previously_valid_session(self):
        record, outcome, audit, payloads = fixture()
        payloads[MEDIA_TWO]['title'] = 'Reargument - October 12, 1972'
        row = select_case_text(record, outcome, audit, fake_fetch(payloads))
        self.assertEqual(row['text_source'], 'written_ruling')
        self.assertIn('session_title_date_mismatch', row['source_reason'])
        self.assertEqual([u['text'] for u in row['units']], ['Written ruling one.', 'Written ruling two.'])

    def test_case_citation_and_timing_must_match_before_oral_text_is_accepted(self):
        for change, reason in [('citation', 'citation_mismatch'),
                               ('decision', 'decision_date_mismatch'),
                               ('argument', 'argument_date_mismatch')]:
            with self.subTest(change=change):
                record, outcome, audit, payloads = fixture()
                if change == 'citation':
                    payloads[CASE_URL]['citation']['page'] = 999
                elif change == 'decision':
                    payloads[CASE_URL]['timeline'][2]['dates'] = [unix(1973, 1, 23)]
                else:
                    payloads[CASE_URL]['timeline'][0]['dates'] = [unix(1971, 12, 16)]
                row = select_case_text(record, outcome, audit, fake_fetch(payloads))
                self.assertEqual(row['text_source'], 'written_ruling')
                self.assertIn(reason, row['source_reason'])
                self.assertEqual(row['target_value'], 1)

    def test_partial_coverage_keeps_verified_oral_turns_without_mixing_ruling(self):
        record, outcome, audit, payloads = fixture()
        payloads[MEDIA_TWO]['transcript'] = None
        row = select_case_text(record, outcome, audit, fake_fetch(payloads))
        self.assertEqual(row['text_source'], 'oral_argument')
        self.assertEqual(len(row['units']), 2)
        self.assertTrue(row['oral_argument_audit']['partial_session_coverage'])
        self.assertEqual(row['oral_argument_audit']['available_text_sessions'], ['oyez-101'])
        self.assertTrue(all(u['session_id'] == 'oyez-101' for u in row['units']))

    def test_retrieval_failure_records_reason_and_preserves_case_label(self):
        record, outcome, audit, _ = fixture()
        def unavailable(url):
            raise RetrievalError('fixture: source unavailable')
        row = select_case_text(record, outcome, audit, unavailable)
        self.assertEqual(row['text_source'], 'written_ruling')
        self.assertIn('source unavailable', row['source_reason'])
        self.assertEqual(row['target_value'], 1)


class AssemblyProvenanceTests(unittest.TestCase):
    def test_offline_build_keeps_multiple_cases_separate_and_rejects_stale_source(self):
        from test_enrich import fixture as source_fixture
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / 'source.jsonl'
            source_rows = []
            for identifier, text, code in [('case-A', 'Only case A.', '1'), ('case-B', 'Only case B.', '0')]:
                row = source_fixture(code=code)
                row['record_id'] = identifier
                row['case_group_id'] = 'scdb-' + identifier
                row['text_clean'] = text
                row['text_clean_sha256'] = hashlib.sha256(text.encode()).hexdigest()
                row['sentences'] = [{'sentence_id': identifier + '-s0', 'text': text}]
                source_rows.append(row)
            source.write_text('\n'.join(json.dumps(row) for row in source_rows) + '\n')
            before = source.read_bytes()
            build_outcomes(source, directory / 'labels')
            outcomes = directory / 'labels/ruling_outcomes.jsonl'
            audit = directory / 'audit.json'; audit.write_text('{"records": []}')
            with patch('outcome_prediction.assemble.CachedOyez.get', side_effect=AssertionError('No network expected')):
                summary = build(source, outcomes, audit, directory / 'assembled', offline=True)
            rows = [json.loads(line) for line in (directory / 'assembled/case_texts.jsonl').read_text().splitlines()]
            self.assertEqual([row['record_id'] for row in rows], ['case-A', 'case-B'])
            self.assertEqual([row['units'][0]['text'] for row in rows], ['Only case A.', 'Only case B.'])
            self.assertEqual([row['target_value'] for row in rows], [1, 0])
            self.assertEqual(summary['text_source_counts'], {'written_ruling': 2})
            self.assertEqual(source.read_bytes(), before)
            source_rows[0]['text_clean'] = 'Changed after labels were built.'
            source.write_text('\n'.join(json.dumps(row) for row in source_rows) + '\n')
            with self.assertRaisesRegex(ValueError, 'hash or grouping mismatch'):
                build(source, outcomes, audit, directory / 'rejected', offline=True)

    def test_cached_response_requires_matching_hash_and_preserves_original_retrieval_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            name = hashlib.sha256(CASE_URL.encode()).hexdigest()
            body = b'{"citation": {"volume": 410, "page": 113}}'
            metadata = {'url': CASE_URL, 'sha256': hashlib.sha256(body).hexdigest(),
                        'retrieved_at': '2020-01-01T00:00:00+00:00'}
            (directory / (name + '.json')).write_bytes(body)
            (directory / (name + '.meta.json')).write_text(json.dumps(metadata))
            cache = CachedOyez(directory, offline=True)
            payload, observed = cache.get(CASE_URL)
            self.assertEqual(payload['citation']['page'], 113)
            self.assertEqual(observed, metadata)
            (directory / (name + '.json')).write_bytes(body + b' ')
            with self.assertRaisesRegex(RetrievalError, 'hash mismatch'):
                cache.get(CASE_URL)


@unittest.skipUnless(
    all((Path(__file__).resolve().parents[2] / name).exists() for name in (
        'data/raw/opinions_deduplicated.jsonl', 'data/outcomes/case_texts.jsonl',
        'data/outcomes/ruling_outcomes.jsonl', 'data/outcomes/text_coverage.json',
        'data/outcomes/retrieval_manifest.json', 'data/outcomes/oyez_cache')),
    'Rebuild the original selected texts and Oyez cache to run real-assembly checks')
class RealAssemblyTests(unittest.TestCase):
    def test_actual_case_texts_match_cached_sources_and_offline_rebuild(self):
        root = Path(__file__).resolve().parents[2]
        directory = root / 'data/outcomes'
        source = root / 'data/raw/opinions_deduplicated.jsonl'
        source_before = source.read_bytes()
        originals = [json.loads(line) for line in source_before.decode().splitlines()]
        rows = [json.loads(line) for line in (directory / 'case_texts.jsonl').read_text().splitlines()]
        outcomes = [json.loads(line) for line in (directory / 'ruling_outcomes.jsonl').read_text().splitlines()]
        self.assertEqual([row['record_id'] for row in rows], [row['record_id'] for row in originals])
        self.assertEqual(Counter(row['text_source'] for row in rows), {'oral_argument': 17, 'written_ruling': 136})
        usable = [row for row in rows if row['label_status'] == 'usable']
        self.assertEqual(len(usable), 62)
        self.assertEqual(Counter((row['text_source'], row['target_value']) for row in usable),
                         {('oral_argument', 1): 9, ('oral_argument', 0): 8,
                          ('written_ruling', 1): 19, ('written_ruling', 0): 26})
        total_oral_turns = 0
        for original, row, outcome in zip(originals, rows, outcomes):
            self.assertEqual(row['target_value'], outcome['target_value'])
            self.assertEqual(row['case_group_id'], original['case_group_id'])
            expected_digest = hashlib.sha256('\n'.join(u['text'] for u in row['units']).encode()).hexdigest()
            self.assertEqual(row['text_sha256'], expected_digest)
            if row['text_source'] == 'written_ruling':
                self.assertEqual([u['text'] for u in row['units']], [s['text'] for s in original['sentences']])
                self.assertEqual(row['text_time'], 'postdecision')
                continue
            self.assertEqual(row['text_time'], 'predecision')
            expected_turns = []
            for reference in row['sources']:
                body = Path(reference['cache_path']).read_bytes()
                self.assertEqual(hashlib.sha256(body).hexdigest(), reference['sha256'])
                payload = json.loads(body)
                if reference['kind'] == 'oyez_case_metadata':
                    citation = payload['citation']
                    self.assertEqual(f"{citation['volume']} U.S. {citation['page']}", outcome['us_citation'])
                    dates = {datetime.fromtimestamp(stamp, timezone.utc).date()
                             for event in payload['timeline'] if event['event'] in ('Argued', 'Reargued')
                             for stamp in event['dates']}
                    expected_dates = {datetime.strptime(outcome['date_argument_raw'], '%m/%d/%Y').date()}
                    if outcome['date_reargument_raw']:
                        expected_dates.add(datetime.strptime(outcome['date_reargument_raw'], '%m/%d/%Y').date())
                    self.assertEqual(dates, expected_dates)
                    decision = datetime.strptime(outcome['date_decision_raw'], '%m/%d/%Y').date()
                    self.assertTrue(all(day < decision for day in dates))
                else:
                    session = 'oyez-' + reference['url'].rsplit('/', 1)[1]
                    for section in payload['transcript']['sections']:
                        for turn in section['turns']:
                            blocks = [block['text'] for block in turn.get('text_blocks') or []
                                      if isinstance(block.get('text'), str) and block['text'].strip()]
                            if blocks:
                                expected_turns.append(('\n'.join(blocks), (turn.get('speaker') or {}).get('identifier'), session))
            self.assertEqual([(u['text'], u['speaker_id'], u['session_id']) for u in row['units']], expected_turns)
            total_oral_turns += len(expected_turns)
        self.assertEqual(total_oral_turns, 4768)
        guard = r'''
import os, runpy, sys
def audit(event, args):
    if event.startswith('socket.'):
        raise AssertionError('Offline assembly must not contact the network')
    if event == 'import' and args[0].split('.')[0] in ('sklearn','torch','spacy','flair','stanza','nltk','joblib','scotus_pos'):
        raise AssertionError('Assembly must not import taggers or models')
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        name = os.path.abspath(os.fsdecode(args[0])).replace('\\','/')
        if name.endswith('/data/gold/test.tsv') or name.endswith('/data/tagged/test.tsv'):
            raise AssertionError('Final POS test access prohibited')
sys.addaudithook(audit)
sys.argv = ['outcome_prediction.assemble', '--source', sys.argv[1], '--output-dir', sys.argv[2], '--offline']
runpy.run_module('outcome_prediction.assemble', run_name='__main__')
'''
        filenames = ('case_texts.jsonl', 'text_coverage.json', 'retrieval_manifest.json')
        before = {name: (directory / name).read_bytes() for name in filenames}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'oyez_cache').symlink_to(directory / 'oyez_cache', target_is_directory=True)
            result = subprocess.run([sys.executable, '-c', guard, str(source), tmp], cwd=root,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual({name: (Path(tmp) / name).read_bytes() for name in filenames}, before)
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual({name: (directory / name).read_bytes() for name in filenames}, before)


if __name__ == '__main__':
    unittest.main()
