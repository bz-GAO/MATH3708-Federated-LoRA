"""Numerical and recovery checks for the execution plan, without GPUs or Hub access."""
import copy
import json
from pathlib import Path

import pytest
import torch

from fedlora.config import load_config, deep_update
from fedlora.data.prepare import prepare, load_prepared
from fedlora.data.tasks import _dolly, _massive
from fedlora.eval.generation import generation_sample
from fedlora.fed.agg import get_federated_state_dict
from fedlora.fed.checkpoint import read_checkpoint
from fedlora.fed.client import local_train
from fedlora.fed.loop import run
from fedlora.models.loader import build_model_and_tokenizer, attach_lora

ROOT = Path(__file__).resolve().parents[1]


class ChatTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text, **kwargs):
        return {'input_ids': [3 + ord(x) % 100 for x in text]}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        prefix = [1] + self(messages[0]['content'])['input_ids'] + [2, 3]
        return prefix if add_generation_prompt else prefix + self(messages[1]['content'])['input_ids'] + [2]


def test_accumulation_matches_large_batches_with_tail_and_unequal_targets():
    cfg = load_config(ROOT / 'configs/smoke.yaml')
    base, _ = build_model_and_tokenizer(cfg['model'], seed=7)
    a = attach_lora(base, cfg['model']['lora'])
    b = copy.deepcopy(a)
    frozen = {k: p.clone() for k, p in a.named_parameters() if not p.requires_grad}
    examples = [{'input_ids': [3, 4, 5, 6, 7][:n], 'prompt_len': prompt}
                for n, prompt in [(5, 1), (4, 2), (3, 1), (5, 3), (4, 1)]]
    fed = {'local_epochs': 1, 'local_batch_size': 1, 'gradient_accumulation_steps': 3}
    optim = {'lr': .001, 'grad_clip': 1.0}
    sa, ta = local_train(a, examples, optim, fed, 0, torch.device('cpu'), seed=17)
    sb, tb = local_train(b, examples, optim, dict(fed, local_batch_size=3, gradient_accumulation_steps=1),
                         0, torch.device('cpu'), seed=17)
    assert ta['steps'] == tb['steps'] == 2
    assert ta['supervised_targets'] == tb['supervised_targets'] == 13
    for k in sa:
        torch.testing.assert_close(sa[k], sb[k], atol=2e-6, rtol=2e-4)
    assert all(torch.equal(p, frozen[k]) for k, p in a.named_parameters() if k in frozen)


@pytest.mark.parametrize('mode,task', [('federated', 'mock'), ('centralized', 'mock'),
                                       ('local_only', 'mock'), ('federated', 'mock_cls')])
def test_round_resume_exact_with_dropout_and_stateful_strategy(tmp_path, mode, task):
    cfg = load_config(ROOT / 'configs/smoke.yaml')
    cfg = deep_update(cfg, {'data': {'task': task}, 'model': {'lora': {'dropout': .15}},
                           'fed': {'mode': mode, 'rounds': 3, 'strategy': 'fedavgm', 'upload_bits': 8,
                                   'gradient_accumulation_steps': 2}})
    full = deep_update(cfg, {'output_dir': str(tmp_path / 'full')})
    expected_history = run(full)
    partial = deep_update(cfg, {'output_dir': str(tmp_path / 'part'), 'fed': {'rounds': 1}})
    run(partial)
    resume = deep_update(cfg, {'output_dir': str(tmp_path / 'part'),
                               'resume': str(tmp_path / 'part/adapter_round0.pt')})
    actual_history = run(resume)
    expected = read_checkpoint(tmp_path / 'full/adapter_final.pt')
    actual = read_checkpoint(tmp_path / 'part/adapter_final.pt')
    for a, b in zip(expected['client_adapters'], actual['client_adapters']):
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=0, rtol=0)
    for k in expected['adapter']:
        torch.testing.assert_close(expected['adapter'][k], actual['adapter'][k], atol=0, rtol=0)
    for key in ('examples_seen', 'tokens_seen', 'steps', 'upload_bytes', 'download_bytes'):
        assert expected['cumulative'][key] == actual['cumulative'][key]
    assert expected_history[-1]['mean_local_eval_loss'] == actual_history[-1]['mean_local_eval_loss']
    assert len(actual_history) == 4
    changed = deep_update(resume, {'optim': {'lr': .9}})
    with pytest.raises(ValueError, match='config mismatch'):
        run(changed)


def test_checkpoint_completion_and_external_root(tmp_path):
    cfg = deep_update(load_config(ROOT / 'configs/smoke.yaml'),
                      {'output_dir': str(tmp_path / 'logs'), 'checkpoint_dir': str(tmp_path / 'weights'),
                       'fed': {'rounds': 0, 'mode': 'untrained'}})
    run(cfg)
    manifest = json.loads((tmp_path / 'logs/run_manifest.json').read_text())
    directory = Path(manifest['checkpoint_dir'])
    assert directory.is_relative_to(tmp_path / 'weights')
    assert (directory / 'adapter_initial.pt').is_file()
    final = directory / 'adapter_final.pt'
    assert read_checkpoint(final)['next_round'] == 0
    with final.open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError, match='hash mismatch'):
        read_checkpoint(final)


def dolly_fixture(tmp_path):
    rows = [{'instruction': f'question{i}', 'context': '', 'response': f'answer{i}', 'category': category}
            for category in ('a', 'b') for i in range(30)]
    # Distinguish categories' content rather than creating cross-category duplicates.
    for row in rows:
        row['instruction'] += row['category']
    path = tmp_path / 'dolly.jsonl'
    path.write_text('\n'.join(json.dumps(x) for x in rows))
    return {'task': 'dolly', 'source': str(path), 'max_len': 1000, 'seed': 42,
            'eval_fraction': .1, 'local_eval_fraction': .1}, rows


def test_dolly_chat_boundary_split_before_length_filter_and_no_truncation(tmp_path):
    cfg, rows = dolly_fixture(tmp_path)
    d = _dolly(cfg, ChatTokenizer())
    shortened = _dolly(dict(cfg, max_len=28), ChatTokenizer())
    assert d['raw_split_ids'] == shortened['raw_split_ids']
    sets = [{x['id'] for x in d[f'{split}_examples']} for split in ('train', 'validation', 'eval')]
    assert all(not (sets[i] & sets[j]) for i in range(3) for j in range(i))
    for split in ('train', 'validation', 'eval'):
        for x in d[f'{split}_examples']:
            assert x['input_ids'][:x['response_start']] == x['prompt_ids']
            assert x['input_ids'][-1] == 2
    assert sum(map(len, sets)) == 60
    assert len(generation_sample(d, 2, 42)) == 4
    assert generation_sample(d, 2, 42) == generation_sample(d, 2, 42)


def test_preparation_rejects_changed_source_or_config(tmp_path):
    data, _ = dolly_fixture(tmp_path)
    data['prepared_path'] = str(tmp_path / 'prepared.json')
    cfg = {'data': data, 'model': {'name': 'test', 'revision': 'fixed'}}
    prepare(cfg, ChatTokenizer())
    assert load_prepared(cfg, None)['task_type'] == 'lm'
    with pytest.raises(FileExistsError):
        prepare(cfg, ChatTokenizer())
    with pytest.raises(ValueError, match='mismatch'):
        load_prepared(deep_update(cfg, {'data': {'max_len': 900}}), None)
    Path(data['source']).write_text('[]')
    with pytest.raises(ValueError, match='source changed'):
        load_prepared(cfg, None)


def test_massive_official_boundaries_and_shared_string_labels(tmp_path):
    for lang in ('en-US', 'zh-CN'):
        rows = [{'id': str(i), 'locale': lang, 'partition': part, 'intent': f'intent{i%60:02}', 'utt': f'hi{i}'}
                for part, offset in [('train', 0), ('dev', 120), ('test', 240)]
                for i in range(offset, offset + 120)]
        (tmp_path / f'{lang}.jsonl').write_text('\n'.join(json.dumps(x) for x in rows))
    d = _massive({'source': str(tmp_path), 'languages': ['en-US', 'zh-CN'], 'max_per_locale': 80}, ChatTokenizer())
    assert len(d['train_examples']) == 160
    assert len(d['validation_examples']) == len(d['eval_examples']) == 240
    assert d['intent_to_id']['intent00'] == 0
    assert {x['cls'] for x in d['eval_examples']} == set(range(60))
    assert all(int(x['id'].split(':')[1]) >= 240 for x in d['eval_examples'])


def test_evaluation_only_loads_checkpoint_without_training(tmp_path):
    cfg = deep_update(load_config(ROOT / 'configs/smoke.yaml'),
                      {'output_dir': str(tmp_path / 'trained'), 'fed': {'rounds': 1}})
    run(cfg)
    evaluation = deep_update(cfg, {'output_dir': str(tmp_path / 'evaluated'), 'fed': {'mode': 'untrained'},
                                   'evaluation_checkpoint': str(tmp_path / 'trained/adapter_final.pt')})
    history = run(evaluation)
    assert len(history) == 1
    result = json.loads((tmp_path / 'evaluated/final_test.json').read_text())
    trained = json.loads((tmp_path / 'trained/final_test.json').read_text())
    assert result['loss'] == trained['loss']
    assert result['cumulative_budget']['steps'] == 0


def test_generation_inputs_exclude_reference_and_manifest_is_fixed(tmp_path):
    from types import SimpleNamespace
    from fedlora.eval.generation import generate_answers
    cfg, _ = dolly_fixture(tmp_path)
    data = _dolly(cfg, ChatTokenizer())
    selected = generation_sample(data, 1, 42)
    expected = [ex['prompt_ids'] for ex in selected]
    class Model:
        config = SimpleNamespace(max_position_embeddings=2000)
        generation_config = SimpleNamespace(eos_token_id=2)
        def eval(self):
            pass
        def generate(self, input_ids, **kwargs):
            assert input_ids[0].tolist() == expected.pop(0)
            assert kwargs['do_sample'] is False
            return torch.cat([input_ids, torch.tensor([[7, 2]])], dim=1)
    tokenizer = ChatTokenizer()
    tokenizer.decode = lambda ids, **kwargs: 'generated'
    run_cfg = {'data': cfg, 'eval': {'generation_per_category': 1, 'max_new_tokens': 8,
                                    'generation_manifest': str(tmp_path / 'frozen.json')}}
    generate_answers(Model(), tokenizer, data, run_cfg, tmp_path, torch.device('cpu'))
    result = json.loads((tmp_path / 'generations.json').read_text())
    assert len(result['records']) == 2
    assert all(r['ended_with_eos'] and not r['hit_max_new_tokens'] for r in result['records'])
    altered = copy.deepcopy(data)
    altered['eval_examples'][0]['reference'] = 'changed'
    with pytest.raises(ValueError, match='sample changed'):
        generate_answers(Model(), tokenizer, altered, run_cfg, tmp_path, torch.device('cpu'))


def test_judge_material_hides_methods_and_rejects_missing_scores(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('judge', ROOT / 'scripts/judge_answers.py')
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    inputs = []
    for label in ('baseline', 'federated'):
        rows = [{'id': str(i), 'instruction': 'ask', 'context': '', 'reference': 'ref',
                 'category': 'task', 'answer': label} for i in range(3)]
        path = tmp_path / f'{label}.json'
        path.write_text(json.dumps({'records': rows}))
        inputs.append(f'{label}={path}')
    judge.prepare_material(inputs, tmp_path / 'judge')
    material = json.loads((tmp_path / 'judge/judge_input.json').read_text())
    assert all('id' not in r and 'run' not in r for r in material['records'])
    scores = [{'blind_id': r['blind_id'], **{c: 2 for c in judge.CRITERIA}} for r in material['records']]
    path = tmp_path / 'scores.json'
    path.write_text(json.dumps(scores[:-1]))
    with pytest.raises(ValueError, match='Incomplete'):
        judge.summarize(tmp_path / 'judge/private_mapping.json', path, 'actual-model', tmp_path / 'summary.json')
    path.write_text(json.dumps(scores))
    judge.summarize(tmp_path / 'judge/private_mapping.json', path, 'actual-model', tmp_path / 'summary.json')
    result = json.loads((tmp_path / 'summary.json').read_text())
    assert result['runs']['federated']['mean_quality_0_to_6'] == 6


@pytest.mark.parametrize('filename,batch,accumulation,lr,length', [
    ('a100.yaml', 4, 4, .00005, 2048), ('a100_massive.yaml', 32, 1, .0001, 128)])
def test_real_yaml_matches_planned_hyperparameters(monkeypatch, filename, batch, accumulation, lr, length):
    for name in ('MODEL_SAVE_ROOT', 'PROJECT_DATA_ROOT', 'PRETRAINED_MODEL_DIR'):
        monkeypatch.setenv(name, '/tmp/example')
    cfg = load_config(ROOT / 'configs' / filename)
    assert cfg['model']['name'] == 'Qwen/Qwen2-0.5B-Instruct'
    assert cfg['model']['local_files_only'] is True
    assert cfg['fed']['local_batch_size'] == batch
    assert cfg['fed']['gradient_accumulation_steps'] == accumulation
    assert isinstance(cfg['optim']['lr'], float)
    assert cfg['optim']['lr'] == lr
    assert cfg['optim']['eps'] == 1e-8
    assert cfg['data']['max_len'] == length


def test_gate_caps_are_explicit_and_do_not_change_saved_formal_config(tmp_path):
    cfg = deep_update(load_config(ROOT / 'configs/smoke.yaml'),
                      {'output_dir': str(tmp_path / 'gate'), 'fed': {'rounds': 1, 'local_epochs': 1},
                       'gate': {'max_train_per_client': 2, 'max_eval_per_client': 1}})
    history = run(cfg)
    assert history[-1]['training_budget']['examples_seen'] == 4
    saved = json.loads((tmp_path / 'gate/config.json').read_text())
    assert saved['data']['n_train'] == 64
    assert json.loads((tmp_path / 'gate/run_manifest.json').read_text())['gate_only'] is True
