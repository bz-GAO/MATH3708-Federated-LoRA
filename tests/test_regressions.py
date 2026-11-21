import json
from pathlib import Path
import torch
import pytest
from fedlora.config import load_config
from fedlora.fed.loop import run
from fedlora.fed.compress import QuantCompressor
from fedlora.models.loader import build_model_and_tokenizer, attach_lora
from fedlora.fed.agg import load_federated_state_, get_federated_state_dict
from fedlora.data.tasks import build_dataset
from fedlora.eval.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
def config(tmp_path, mode):
    c=load_config(ROOT/'configs/smoke.yaml')
    c['output_dir']=str(tmp_path/mode)
    c['fed'].update(mode=mode,rounds=2)
    return c

def test_shared_split_and_correct_saved_models(tmp_path):
    manifests=[]
    for mode in ('centralized','local_only','federated'):
        c=config(tmp_path,mode)
        h=run(c)
        out=Path(c['output_dir'])
        manifests.append(json.loads((out/'split_manifest.json').read_text()))
        assert h[-1]['mean_local_eval_loss'] is not None
        saved=torch.load(out/'adapter_final.pt',weights_only=True)
        assert saved['mode']==mode
        torch.manual_seed(c['seed'])
        base,tok=build_model_and_tokenizer(c['model'],c['seed'])
        model=attach_lora(base,c['model']['lora'])
        initial=get_federated_state_dict(model)
        states=saved['client_adapters'] if mode=='local_only' else [saved['adapter']]
        assert all(any(not torch.equal(sd[k],initial[k]) for k in sd) for sd in states)
        if mode=='centralized':
            assert h[-1]['global_eval_loss'] != h[0]['global_eval_loss']
            load_federated_state_(model,saved['adapter'])
            d=build_dataset(c['data'],tok)
            loss,_=evaluate(model,d['eval_examples'],d['pad_id'],torch.device('cpu'),c['eval']['batch_size'])
            final=json.loads((out/'final_test.json').read_text())
            assert final['loss']==pytest.approx(loss,abs=1e-6)
    assert manifests[0]==manifests[1]==manifests[2]

def test_training_seed_does_not_change_split(tmp_path):
    a=config(tmp_path,'federated');a['fed']['rounds']=0
    run(a)
    b=config(tmp_path,'local_only');b['seed']=999;b['fed']['rounds']=0
    run(b)
    assert json.loads((Path(a['output_dir'])/'split_manifest.json').read_text())==json.loads((Path(b['output_dir'])/'split_manifest.json').read_text())

def test_existing_output_preserved(tmp_path):
    c=config(tmp_path,'centralized');c['fed']['rounds']=0
    run(c)
    file=Path(c['output_dir'])/'history.jsonl';before=file.read_bytes()
    run(c)
    assert file.read_bytes()==before
    assert len(list(Path(c['output_dir']).glob('run_*/history.jsonl')))==1

def test_packed_payload_includes_scales():
    d={'w':torch.randn(101)}
    assert QuantCompressor(8).encoded_nbytes(d)==105
    assert QuantCompressor(4).encoded_nbytes(d)==55

def test_dolly_filters_and_official_name(monkeypatch):
    import datasets
    from fedlora.data.tasks import _dolly
    class Rows(list):
        def shuffle(self,seed): return self
    rows=Rows([{'instruction':'x','context':'','response':'y','category':'a'},
               {'instruction':'x','context':'','response':'y','category':'a'},
               {'instruction':'','context':'','response':'y','category':'a'},
               {'instruction':'x'*100,'context':'','response':'y','category':'a'}])
    for i in range(10):
        rows.append({'instruction':str(i),'context':'','response':'answer','category':'a'})
    def load(name,**kwargs):
        assert name=='databricks/databricks-dolly-15k'
        return rows
    monkeypatch.setattr(datasets,'load_dataset',load)
    class Tok:
        pad_token_id=0;eos_token_id=2
        def __call__(self,text,**kwargs): return {'input_ids':[3+ord(x)%100 for x in text]}
        def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False):
            prompt=[1]+self(messages[0]['content'])['input_ids']+[2]
            return prompt if add_generation_prompt else prompt+self(messages[1]['content'])['input_ids']+[2]
    d=_dolly({'max_len':60},Tok())
    assert d['filter_stats']['duplicate']==1
    assert d['filter_stats']['empty']==1
    assert d['filter_stats']['too_long']==1
    assert all(x['prompt_len']<len(x['input_ids']) for x in d['train_examples']+d['eval_examples'])
