"""Artifact acceptance and inference-only replay; no real test cases rolled out."""
import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_bt.temporal_policy import TemporalActorCritic
from scripts import report_strategy_v2 as report


def inputs():
    registration = {'scenario_id':report.SCENARIO_ID,'support_mode':'test_support',
        'scene_config_sha256':'scene-hash','memory_variants':['mlp','gru'],
        'training_seeds':[1701,1709],'minimum_decisions_per_run':4,
        'episodes_per_update':4,'epochs':4,'gamma_per_second':.997,
        'lambda_per_second':.995,'learning_rate':.001,'entropy_coefficient':.001,
        'train_styles':['capture','resupply','pretrained'],'test_seeds':[73001,73002],
        'test_styles':['pretrained','pursuit'],'test_sides':[0,1],
        'test_policies':['continue_only','fixed_center','bt_reactive','bt_memory',
            'mlp_s1701','mlp_s1709','gru_s1701','gru_s1701_reset','gru_s1709','gru_s1709_reset']}
    gate = {'gates':{'test_support':{'passed':True,'criteria':{'longer_matches':True}}}}
    training=[]
    for memory,seed in itertools.product(registration['memory_variants'],registration['training_seeds']):
        config = {'scenario_id':report.SCENARIO_ID,'environment_scenario_id':report.ENVIRONMENT_SCENARIO_ID,
            'memory':memory,'seed':seed,'scene_config_sha256':'scene-hash','support_mode':'test_support',
            'train_styles':registration['train_styles'],'episodes_per_update':4,'epochs':4,
            'gamma_per_second':.997,'lambda_per_second':.995,'learning_rate':.001,'entropy_coef':.001,
            'target_decisions':4,'BC_updates':0,'historical_model_initialization':False,'randomization':True,
            'reward_profile':'upstream','real_nav2_in_loop':False,'official_UL_UC_training':False,
            'seed_role':'train','device':'cpu','torch_threads':2,'heldout_styles_used_for_training':False,
            'final_checkpoint_selection':'fixed_final_budget_no_evaluation_selection',
            'recurrent_training':'full_sequence_BPTT_from_zero_state_each_episode_each_epoch',
            'implementation_sha256':{'source.py':'source-hash'}}
        summary = {'status':'complete','scenario_id':report.SCENARIO_ID,'memory':memory,
            'support_mode':'test_support','decisions':4,'updates':1,'truncated_sequences':0,
            'completed_training_episodes':1,'actual_budget_meets_target':True,'all_parameters_finite':True}
        records = [{'sequence':1,'seed':100000+seed,'seed_role':'train','decisions':4,
            'cumulative_decisions':4,'simulated_s':100.,'terminated':True,'truncated':False,
            'support_mode':'test_support','opponent_style':'capture','return':2.,'team':0}]
        updates = [{'update':1,'decisions':4,'batch_decisions':4,'actor_decisions':3,
            'forced_single_legal_decisions':1,'epochs':4,'individual_timesteps_shuffled':False,
            'recurrent_recomputation':'chronological_from_episode_start_full_BPTT','value_loss':1.}]
        evidence = {'unique_actor_decisions':3,'forced_single_legal_decisions':1,
            'actor_parameter_change_l2':0.,'duration_range_s':[100.,100.],
            'fraction_episodes_at_least_90s':1.}
        training.append({'run':f'/mock/{memory}_{seed}','config':config,'summary':summary,
            'episodes':records,'updates':updates,'source_sha256':{'final.pt':f'final-{memory}-{seed}'},
            'learning_evidence':evidence})
    cases=[{'seed':seed,'style':style,'side':side} for seed,style,side in
        itertools.product(registration['test_seeds'],registration['test_styles'],registration['test_sides'])]
    episodes=[]
    for label,case in itertools.product(registration['test_policies'],cases):
        episodes.append({'policy':label,**case,'completed':True,'truncated':False,'win':True,'draw':False,
            'held_out_style':case['style']=='pursuit','return':1.,'decisions':2,'actual_duration_s':100.,
            'switches':0,'overrides':0,'recoveries':0,'support_mode':'test_support',
            'real_nav2_in_loop':False,'official_UL_UC_training':False,
            'diagnostics':{'candidate_counts':[2]+[0]*15,'executed_candidate_counts':[2]+[0]*15,
                **{key:0. for key in ('sampled_alive_fraction','sampled_center_fraction',
                    'sampled_home_fraction','sampled_mean_own_hp_fraction','damage_dealt',
                    'damage_share_of_team','injected_detection_missing_fraction','overrides_per_decision')}}})
    entries=[]
    for row in training:
        config=row['config']
        entries.append({'label':f"{config['memory']}_s{config['seed']}",
            'path':row['run']+'/final.pt','sha256':row['source_sha256']['final.pt'],
            'memory':config['memory'],'training_seed':config['seed'],'training_decisions':4,
            'weights_unchanged':True,'weights_before_sha256':'weights','weights_after_sha256':'weights'})
    evaluation={'scenario_id':report.SCENARIO_ID,'environment_scenario_id':report.ENVIRONMENT_SCENARIO_ID,
        'status':'complete','expected_episodes':80,'actual_episodes':80,'support_mode':'test_support',
        'SGD_steps':0,'real_nav2_in_loop':False,'official_UL_UC_training':False,'evaluation_split':'test',
        'checkpoints':entries,'cases':cases,'policies':registration['test_policies'],
        'implementation_sha256':{'source.py':'source-hash'},'unexpected_truncations':0,
        'sources_unchanged':True,'implementation_sha256_after':{'source.py':'source-hash'}}
    return registration,training,evaluation,episodes,gate


def validate(values):
    registration,training,evaluation,episodes,gate=values
    return report.validate_registered_inputs(registration,training,evaluation,episodes,gate=gate)


def test_complete_registered_mock_inputs_are_accepted_without_implying_gain():
    values=inputs()
    stats=validate(values)
    assert stats['groups']['all']['continue_only']['wins']==8
    assert stats['paired_contrasts']['gru_s1701_minus_gru_s1701_reset']['metrics']['return']['mean']==0
    text=report.report_markdown(values[0],values[1],stats,[],values[-1])
    assert '至少一个固定控制达到胜率上限' in text
    assert '不证明收敛' in text and '正式 UL／UC' in text
    assert '| `gru_s1701` | +0.000 | +0.000 | +0.000 | 8 |' in text


@pytest.mark.parametrize('mutation,match',[
    (lambda x:x[3].pop(),'Missing, duplicate'),
    (lambda x:x[3].__setitem__(0,copy.deepcopy(x[3][1])),'Missing, duplicate'),
    (lambda x:x[2]['checkpoints'][0].__setitem__('sha256','wrong'),'registered final checkpoint'),
    (lambda x:x[2]['checkpoints'][0].__setitem__('path','/mock/initial.pt'),'registered final checkpoint'),
    (lambda x:x[1][0]['config'].__setitem__('scene_config_sha256','wrong'),'scene/config'),
    (lambda x:x[1][0]['config'].__setitem__('learning_rate',.01),'scene/config'),
    (lambda x:x[1][0]['config']['implementation_sha256'].__setitem__('source.py','wrong'),'hashes differ'),
    (lambda x:x[1][0]['episodes'][0].__setitem__('truncated',True),'truncated episodes'),
    (lambda x:x[1][0]['episodes'][0].__setitem__('cumulative_decisions',3),'chronological'),
    (lambda x:x[1][0]['updates'][0].__setitem__('individual_timesteps_shuffled',True),'recurrence'),
    (lambda x:x[1][0]['updates'][0].__setitem__('epochs',1),'recurrence'),
    (lambda x:x[1][0]['summary'].__setitem__('decisions',3),'insufficient'),
    (lambda x:x[1][0]['episodes'][0].__setitem__('seed',73001),'Test seeds'),
    (lambda x:x[2].__setitem__('SGD_steps',1),'frozen independent'),
    (lambda x:x[2].__setitem__('sources_unchanged',False),'not frozen'),
    (lambda x:x[2].__setitem__('implementation_sha256_after',{}),'not frozen'),
    (lambda x:x[2]['checkpoints'][0].__setitem__('weights_unchanged',False),'weights changed'),
    (lambda x:x[2]['checkpoints'][0].__setitem__('weights_after_sha256','wrong'),'weights changed'),
    (lambda x:x[3][0].__setitem__('truncated',True),'incomplete'),
    (lambda x:x[3][0].__setitem__('actual_duration_s',float('nan')),'invalid duration'),
    (lambda x:x[3][0]['diagnostics']['candidate_counts'].__setitem__(0,1),'candidate counts'),
    (lambda x:x[2].__setitem__('policies',[]),'manifest identities'),
    (lambda x:x[4]['gates']['test_support'].__setitem__('passed',False),'control gate'),
])
def test_report_rejects_corrupt_or_unregistered_artifacts(mutation,match):
    values=inputs()
    mutation(values)
    with pytest.raises(ValueError,match=match):validate(values)


def test_summary_comparison_checks_heldout_and_paired_metrics():
    stats=validate(inputs())
    report._check_summary(stats,copy.deepcopy(stats))
    wrong=copy.deepcopy(stats)
    wrong['by_style']['pursuit']['gru_s1701']['mean_return']=999.
    with pytest.raises(ValueError,match='summary disagrees'):report._check_summary(stats,wrong)
    wrong=copy.deepcopy(stats)
    wrong['paired_contrasts']['gru_s1701_minus_gru_s1701_reset']['metrics']['return']['mean']=999.
    with pytest.raises(ValueError,match='summary disagrees'):report._check_summary(stats,wrong)


def observation(index):
    state=np.zeros(148,np.float32)
    state[0]=index/4
    candidates=np.zeros((16,16),np.float32)
    candidates[:,0]=np.arange(16)/16
    mask=np.zeros(16,bool)
    mask[:4]=True
    return {'state':state,'candidates':candidates,'mask':mask}


def trace_for(model,*,reset=False,count=4):
    values=[observation(index) for index in range(count)]
    trace={key:np.stack([row[key] for row in values]) for key in values[0]}
    hidden=model.initial_state(1)
    actions=[]
    with torch.no_grad():
        for row in values:
            if reset:hidden=model.initial_state(1)
            distribution,_,hidden=model.distribution_value(**report.observation_tensors([row]),hidden=hidden)
            actions.append(int(distribution.logits.argmax(-1)))
    trace['action']=np.asarray(actions,np.int64)
    return trace


def test_recorded_replay_is_inference_only_and_checks_carried_and_cleared_memory(tmp_path,monkeypatch):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model=TemporalActorCritic(memory='gru').eval()
    label='gru_s1701'
    final_path=tmp_path/'final.pt'
    initial_path=tmp_path/'initial.pt'
    final_path.write_bytes(b'fixed-final')
    initial_path.write_bytes(b'fixed-initial')
    entry={'label':label,'path':str(final_path),'sha256':report.file_sha256(final_path),
        'weights_after_sha256':report.model_weights_sha256(model)}
    training=[{'run':str(tmp_path),'config':{'memory':'gru','seed':1701},
        'source_sha256':{'initial.pt':report.file_sha256(initial_path)}}]
    registration={'test_seeds':[73001],'test_styles':['pretrained'],'test_sides':[0]}
    episodes=[]
    for reset in (False,True):
        policy=label+('_reset' if reset else '')
        np.savez_compressed(tmp_path/f'{policy}_seed73001_pretrained_side0.npz',**trace_for(model,reset=reset))
        episodes.append({'policy':policy,'seed':73001,'style':'pretrained','side':0,'decisions':4})
    monkeypatch.setattr(report,'load_strategy_checkpoint',lambda path:(model,{}))
    before=report.model_weights_sha256(model)
    result=report.recorded_diagnostics(tmp_path,{'checkpoints':[entry]},registration,training,episodes)
    assert result[0]['final_replay_mismatches']==0 and result[0]['reset_replay_mismatches']==0
    assert result[0]['initial_vs_final_greedy_differences']==0
    assert result[0]['mean_initial_to_final_KL']==pytest.approx(0.)
    assert result[0]['observations']==4 and result[0]['multiple_legal_choices']==4
    assert report.model_weights_sha256(model)==before
    assert all(parameter.grad is None for parameter in model.parameters())
    reset_path=tmp_path/f'{label}_reset_seed73001_pretrained_side0.npz'
    altered=trace_for(model,reset=True)
    altered['action'][0]=(altered['action'][0]+1)%4
    np.savez_compressed(reset_path,**altered)
    with pytest.raises(ValueError,match='reset replay'):
        report.recorded_diagnostics(tmp_path,{'checkpoints':[entry]},registration,training,episodes)


def test_trace_rejects_masked_actions_and_nonfinite_observations(tmp_path):
    torch.manual_seed(1)
    trace=trace_for(TemporalActorCritic(memory='mlp'))
    trace['action'][0]=15
    path=tmp_path/'trace.npz'
    np.savez_compressed(path,**trace)
    with pytest.raises(ValueError,match='masked'):report._read_trace(path,4)
    trace['action'][0]=0
    trace['state'][0,0]=np.nan
    np.savez_compressed(path,**trace)
    with pytest.raises(ValueError):report._read_trace(path,4)


def test_failed_gate_or_existing_output_never_creates_or_overwrites_report(tmp_path):
    out=tmp_path/'report'
    out.mkdir()
    sentinel=out/'keep.txt'
    sentinel.write_text('preserve')
    with pytest.raises(FileExistsError):report.build_report('missing',[],tmp_path/'missing',out)
    assert sentinel.read_text()=='preserve'
    registration=tmp_path/'registration.json'
    registration.write_text(json.dumps({'development_gate_run':str(tmp_path/'missing_gate')}))
    rejected=tmp_path/'rejected'
    with pytest.raises(FileNotFoundError):report.build_report(registration,[],tmp_path/'missing',rejected)
    assert not rejected.exists()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def write_jsonl(path,rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def test_build_report_consumes_only_frozen_records_and_writes_verified_artifacts(tmp_path,monkeypatch):
    """Integration smoke uses tiny models/traces, never a simulator or test rollout."""
    torch.set_num_threads(2)
    registration,training,evaluation,episodes,gate=inputs()
    registration['scene_config_sha256']=report.file_sha256(report.ROOT/report.SCENE_CONFIG)
    registration['development_gate_run']=str(tmp_path/'gate')
    write_json(tmp_path/'gate/development_gate.json',gate)
    registration['development_gate_sha256']=report.file_sha256(tmp_path/'gate/development_gate.json')
    source_relative='scripts/train_strategy_v2.py'
    source_hash=report.file_sha256(report.ROOT/source_relative)
    loaders={}
    for index,row in enumerate(training):
        torch.manual_seed(index)
        model=TemporalActorCritic(memory=row['config']['memory']).eval()
        run=tmp_path/f"{row['config']['memory']}_{row['config']['seed']}"
        run.mkdir()
        row['run']=str(run)
        row['config']['scene_config_sha256']=registration['scene_config_sha256']
        row['config']['implementation_sha256']={source_relative:source_hash}
        snapshot=run/'source'/source_relative
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes((report.ROOT/source_relative).read_bytes())
        row['updates'][0].update(first_epoch_approx_kl=0.,advantage_normalization_mode='mean_std')
        write_json(run/'config.json',row['config'])
        write_json(run/'summary.json',row['summary'])
        write_jsonl(run/'episodes.jsonl',row['episodes'])
        write_jsonl(run/'updates.jsonl',row['updates'])
        for name in ('initial.pt','final.pt'):
            path=run/name
            path.write_bytes(f"{index}-{name}".encode())
            loaders[str(path)]=(model,{'metadata':row['config'],
                'decisions':0 if name=='initial.pt' else 4,'updates':0 if name=='initial.pt' else 1})
        entry=evaluation['checkpoints'][index]
        entry.update(path=str(run/'final.pt'),sha256=report.file_sha256(run/'final.pt'),
            weights_before_sha256=report.model_weights_sha256(model),
            weights_after_sha256=report.model_weights_sha256(model))
    directory=tmp_path/'evaluation'
    directory.mkdir()
    for entry in evaluation['checkpoints']:
        model=loaders[entry['path']][0]
        labels=[(entry['label'],False)]
        if model.memory=='gru':labels.append((entry['label']+'_reset',True))
        for label,reset in labels:
            trace=trace_for(model,reset=reset,count=2)
            np.savez_compressed(directory/f'{label}_seed73001_pretrained_side0.npz',**trace)
            row=next(row for row in episodes if (row['policy'],row['seed'],row['style'],row['side'])==
                (label,73001,'pretrained',0))
            row['diagnostics']['candidate_counts']=np.bincount(trace['action'],minlength=16).tolist()
    evaluation['implementation_sha256']={source_relative:source_hash}
    evaluation['implementation_sha256_after']={source_relative:source_hash}
    snapshot=directory/'source'/source_relative
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes((report.ROOT/source_relative).read_bytes())
    manifest=copy.deepcopy(evaluation)
    for entry in manifest['checkpoints']:
        entry.pop('weights_after_sha256')
        entry.pop('weights_unchanged')
    write_json(directory/'manifest.json',manifest)
    evaluation.update(report.summarize(episodes,registration['test_policies']))
    evaluation['episodes']=episodes
    write_json(directory/'summary.json',evaluation)
    write_jsonl(directory/'episodes.jsonl',episodes)
    registration_path=tmp_path/'registration.json'
    write_json(registration_path,registration)
    monkeypatch.setattr(report,'load_strategy_checkpoint',lambda path:loaders[str(Path(path))])
    out=tmp_path/'report'
    result=report.build_report(registration_path,[row['run'] for row in training],directory,out)
    assert result['causal_superiority_claim'] is False
    assert all(result['control_saturation'].values())
    assert len(result['recorded_observation_diagnostics'])==4
    assert all(row['learning_evidence']['actor_parameter_change_l2']==0 for row in result['training'])
    assert all(item['initial_vs_final_greedy_differences']==0
        for item in result['recorded_observation_diagnostics'])
    assert (out/'training_progress.png').stat().st_size>10000
    assert (out/'comparison.json').is_file() and (out/'report.md').is_file()
    assert all(parameter.grad is None for model,_ in loaders.values() for parameter in model.parameters())
