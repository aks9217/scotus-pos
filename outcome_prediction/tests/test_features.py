"""Hand-counted seven-tagger features and token-boundary verification."""

import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from outcome_prediction.features import FEATURE_NAMES, case_features, feature_schema
from outcome_prediction.tag_cases import TAGGERS, load_tagged_case, prepare_cases, tag_case, tokenize_case


class WholeUnit:
    def span_tokenize(self, text):
        return [(0, len(text))]


def case_fixture():
    texts = ['court', 'appeal - unknown']
    return {'record_id': 'fixture-A', 'case_group_id': 'group-A', 'scdb_case_id': 'case-A',
            'target_name': 'petitioner_favorable', 'target_value': 1, 'label_status': 'usable',
            'text_source': 'oral_argument', 'text_time': 'predecision',
            'text_sha256': hashlib.sha256('\n'.join(texts).encode()).hexdigest(),
            'units': [{'unit_id': f'u{i}', 'text': text, 'speaker_id': f'speaker-{i}',
                       'session_id': 'same-case-session'} for i, text in enumerate(texts)]}


class FakeTagger:
    model = 'synthetic fixture; no pretrained weights'
    def __init__(self, name):
        self.name = name
        self.calls = []
    def tag_sents(self, sentences):
        self.calls.append(copy.deepcopy(sentences))
        labels = {'court': 'NN', 'appeal': 'VB', '-': 'HYPH', 'unknown': 'XX'}
        return [[('VB' if self.name == 'STANFORD' else labels[token]) for token in sentence]
                for sentence in sentences]


def tagged_fixture():
    tokenized = tokenize_case(case_fixture(), sentence_tokenizer=WholeUnit())
    return tokenized, {name: tag_case(tokenized, FakeTagger(name), batch_size=1) for name in TAGGERS}


class TokenizationAndFeatureTests(unittest.TestCase):
    def test_turn_boundaries_and_original_unit_offsets_are_preserved(self):
        case = case_fixture()
        tokenized = tokenize_case(case, sentence_tokenizer=WholeUnit())
        self.assertEqual([s['tokens'] for s in tokenized['sentences']], [['court'], ['appeal', '-', 'unknown']])
        self.assertEqual([s['unit_id'] for s in tokenized['sentences']], ['u0', 'u1'])
        self.assertEqual([s['speaker_id'] for s in tokenized['sentences']], ['speaker-0', 'speaker-1'])
        units = {u['unit_id']: u['text'] for u in case['units']}
        for sentence in tokenized['sentences']:
            unit = units[sentence['unit_id']]
            self.assertEqual(unit[sentence['unit_start']:sentence['unit_end']], sentence['text'])
            self.assertEqual([unit[a:b] for a, b in sentence['token_spans']], sentence['tokens'])

    def test_unusable_labels_are_filtered_before_tokenization(self):
        usable = case_fixture()
        excluded = [{'record_id': 'unknown', 'label_status': 'unclear_outcome', 'target_value': None},
                    {'record_id': 'review', 'label_status': 'needs_date_review', 'target_value': 1}]
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'cases.jsonl', Path(tmp) / 'tokenized.jsonl'
            source.write_text('\n'.join(json.dumps(row) for row in [usable, *excluded]) + '\n')
            with patch('outcome_prediction.tag_cases.tokenize_case', return_value={'record_id': 'fixture-A'}) as tokenize:
                rows = prepare_cases(source, output)
            self.assertEqual(rows, [{'record_id': 'fixture-A'}])
            tokenize.assert_called_once_with(usable)

    def test_fake_tagger_batches_align_and_cached_artifact_rejects_changes(self):
        tokenized = tokenize_case(case_fixture(), sentence_tokenizer=WholeUnit())
        fake = FakeTagger('NLTK')
        payload = tag_case(tokenized, fake, batch_size=1)
        self.assertEqual(fake.calls, [[['court']], [['appeal', '-', 'unknown']]])
        self.assertEqual([s['normalized_tags'] for s in payload['sentences']], [['NN'], ['VB', ':', 'FW']])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tagged.json'; path.write_text(json.dumps(payload))
            self.assertEqual(load_tagged_case(path, tokenized, 'NLTK'), payload)
            payload['sentences'][0]['raw_tags'] = ['VB']
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, 'content hash mismatch'):
                load_tagged_case(path, tokenized, 'NLTK')

    def test_exact_315_order_and_hand_counted_pooled_proportions(self):
        tokenized, tagged = tagged_fixture()
        row = case_features(tokenized, tagged)
        schema = feature_schema()
        self.assertEqual(tuple(TAGGERS), ('NLTK', 'STANFORD', 'SPACY_SM', 'SPACY_TRF', 'FLAIR', 'STANZA', 'HMM'))
        self.assertEqual(len(schema['tags']), 45)
        self.assertEqual(schema['tags'], sorted(schema['tags']))
        expected_names = [f'{name}:{tag}' for name in TAGGERS for tag in schema['tags']]
        self.assertEqual(FEATURE_NAMES, expected_names)
        self.assertEqual(len(row['X']), 315)
        self.assertEqual(row['token_count'], 4)
        measured = dict(zip(FEATURE_NAMES, row['X']))
        for name in TAGGERS:
            expected = {'VB': 4} if name == 'STANFORD' else {'NN': 1, 'VB': 1, ':': 1, 'FW': 1}
            for tag in schema['tags']:
                self.assertEqual(row['tag_counts'][name][tag], expected.get(tag, 0))
                self.assertEqual(measured[f'{name}:{tag}'], expected.get(tag, 0) / 4)
            self.assertEqual(sum(measured[f'{name}:{tag}'] for tag in schema['tags']), 1.0)
        # The one-token and three-token turns must be pooled. Averaging their
        # noun shares would incorrectly yield1/2 rather than1/4.
        self.assertEqual(measured['NLTK:NN'], 0.25)
        changed = copy.deepcopy(tokenized)
        changed.update(target_value=0, text_source='written_ruling', text_time='postdecision',
                       final_votes='must not become a feature', case_name='must not become a feature')
        self.assertEqual(case_features(changed, tagged)['X'], row['X'])

    def test_missing_tagger_or_invalid_tag_fails_instead_of_substituting(self):
        tokenized, tagged = tagged_fixture()
        tagged.pop('FLAIR')
        with self.assertRaisesRegex(ValueError, 'All seven taggers'):
            case_features(tokenized, tagged)
        fake = FakeTagger('NLTK')
        fake.tag_sents = lambda sentences: [['INVALID'] * len(tokens) for tokens in sentences]
        with self.assertRaisesRegex(ValueError, 'invalid, or misaligned'):
            tag_case(tokenized, fake)


@unittest.skipUnless(
    all((Path(__file__).resolve().parents[2] / name).exists() for name in ('data/outcomes/case_texts.jsonl', 'data/outcomes/tokenized_cases.jsonl')),
    'Rebuild selected texts and tokenization to run real-tokenization checks')
class RealTokenizationTests(unittest.TestCase):
    def test_actual_62_rows_preserve_every_unit_and_token_offset(self):
        root = Path(__file__).resolve().parents[2]
        cases = {row['record_id']: row for row in map(json.loads, (root / 'data/outcomes/case_texts.jsonl').read_text().splitlines())}
        tokenized = list(map(json.loads, (root / 'data/outcomes/tokenized_cases.jsonl').read_text().splitlines()))
        expected_ids = [row['record_id'] for row in cases.values() if row['label_status'] == 'usable' and row['target_value'] in (0, 1)]
        self.assertEqual([row['record_id'] for row in tokenized], expected_ids)
        self.assertEqual(len(tokenized), 62)
        for row in tokenized:
            case = cases[row['record_id']]
            units = {unit['unit_id']: unit for unit in case['units']}
            self.assertEqual(row['text_sha256'], case['text_sha256'])
            self.assertEqual(row['target_value'], case['target_value'])
            for sentence in row['sentences']:
                unit = units[sentence['unit_id']]
                self.assertEqual(sentence['speaker_id'], unit['speaker_id'])
                self.assertEqual(sentence['session_id'], unit['session_id'])
                self.assertEqual(unit['text'][sentence['unit_start']:sentence['unit_end']], sentence['text'])
                self.assertEqual([unit['text'][a:b] for a, b in sentence['token_spans']], sentence['tokens'])


@unittest.skipUnless(
    all((Path(__file__).resolve().parents[2] / name).exists() for name in ('data/outcomes/tokenized_cases.jsonl', 'data/outcomes/features.jsonl', 'data/outcomes/ruling_outcomes.jsonl', 'data/outcomes/feature_schema.json', 'data/outcomes/tagged')),
    'Rebuild all seven tagger outputs and features to run real-feature checks')
class RealTaggedFeaturesTests(unittest.TestCase):
    def test_all_real_tags_and_features_match_independent_pooled_counts(self):
        import importlib.metadata
        from scotus_pos.tagset import normalize_tag
        root = Path(__file__).resolve().parents[2]
        directory = root / 'data/outcomes'
        tokenized = list(map(json.loads, (directory / 'tokenized_cases.jsonl').read_text().splitlines()))
        features = list(map(json.loads, (directory / 'features.jsonl').read_text().splitlines()))
        outcomes = {row['record_id']: row for row in map(json.loads, (directory / 'ruling_outcomes.jsonl').read_text().splitlines())}
        schema = json.loads((directory / 'feature_schema.json').read_text())
        tags = sorted("""CC CD DT EX FW IN JJ JJR JJS LS MD NN NNS NNP NNPS PDT POS PRP PRP$ RB RBR RBS RP
            SYM TO UH VB VBD VBG VBN VBP VBZ WDT WP WP$ WRB # $ '' `` , . : -LRB- -RRB-""".split())
        names = [f'{model}:{tag}' for model in ('NLTK', 'STANFORD', 'SPACY_SM', 'SPACY_TRF', 'FLAIR', 'STANZA', 'HMM') for tag in tags]
        def canonical(value):
            return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self.assertEqual(len(names), 315)
        self.assertEqual(schema['feature_names'], names)
        self.assertEqual(schema['schema_sha256'], canonical({key: value for key, value in schema.items() if key != 'schema_sha256'}))
        original_code_hash = canonical({str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (root / 'scotus_pos/taggers.py',
                                                     root / 'scotus_pos/tagset.py')})
        self.assertEqual([row['record_id'] for row in features], [row['record_id'] for row in tokenized])
        self.assertEqual(len(features), 62)
        self.assertEqual(len({row['scdb_case_id'] for row in features}), 62)
        artifacts = decisions = tokens = 0
        for token_row, feature in zip(tokenized, features):
            record_id = token_row['record_id']
            label = outcomes[record_id]
            for key in ('record_id', 'case_group_id', 'scdb_case_id', 'target_name', 'target_value', 'label_status'):
                self.assertEqual(feature[key], label[key])
            for key in ('text_source', 'text_time', 'text_sha256', 'tokenization_sha256'):
                self.assertEqual(feature[key], token_row[key])
            total = sum(len(sentence['tokens']) for sentence in token_row['sentences'])
            tokens += total
            self.assertEqual(feature['token_count'], total)
            self.assertEqual(feature['feature_schema_sha256'], schema['schema_sha256'])
            expected_x = []
            for model in schema['taggers']:
                path = directory / 'tagged' / model / (record_id + '.json')
                tagged = json.loads(path.read_text())
                artifacts += 1
                self.assertEqual(tagged['artifact_sha256'], canonical({k: v for k, v in tagged.items() if k != 'artifact_sha256'}))
                self.assertEqual(feature['tagged_artifact_sha256'][model], tagged['artifact_sha256'])
                self.assertEqual(tagged['tagger'], model)
                self.assertEqual(tagged['tagger_code_sha256'], original_code_hash)
                for key in ('record_id', 'text_sha256', 'tokenization_sha256'):
                    self.assertEqual(tagged[key], token_row[key])
                self.assertTrue(tagged['tagger_model'])
                for library, version in tagged['library_versions'].items():
                    self.assertEqual(importlib.metadata.version(library), version)
                self.assertEqual(len(tagged['sentences']), len(token_row['sentences']))
                counts = Counter()
                for sentence, tagged_sentence in zip(token_row['sentences'], tagged['sentences']):
                    for key in ('sentence_id', 'unit_id', 'tokens'):
                        self.assertEqual(tagged_sentence[key], sentence[key])
                    expected_tags = [normalize_tag(tag) for tag in tagged_sentence['raw_tags']]
                    self.assertEqual(tagged_sentence['normalized_tags'], expected_tags)
                    self.assertEqual(len(expected_tags), len(sentence['tokens']))
                    self.assertTrue(set(expected_tags).issubset(tags))
                    counts.update(expected_tags)
                self.assertEqual(sum(counts.values()), total)
                decisions += total
                self.assertEqual(feature['tag_counts'][model], {tag: counts[tag] for tag in tags})
                expected_x.extend(counts[tag] / total for tag in tags)
            self.assertEqual(feature['X'], expected_x)
            self.assertEqual(len(feature['X']), 315)
        self.assertEqual((artifacts, tokens, decisions), (434, 414992, 2904944))
        self.assertEqual(len(list((directory / 'tagged').glob('*/*.json'))), 434)


if __name__ == '__main__':
    unittest.main()
