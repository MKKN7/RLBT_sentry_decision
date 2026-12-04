"""Runner guards use artifact fixtures only; no environment or SGD is created."""
import copy
import itertools
import json
from pathlib import Path

import pytest

from scripts import probe_strategy_scenarios as probe
from scripts import run_strategy_v2_experiment as runner
from scripts import train_strategy_v2 as trainer


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False) + '\n')


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))


@pytest.fixture
def development(tmp_path):
    directory = tmp_path / 'development'
    directory.mkdir()
    cases = [dict(seed=62011, style=style, side=side)
             for style, side in itertools.product(probe.ALLOWED_STYLES, (0, 1))]
    rows = [dict(case, support_mode='anchors', policy=policy, scenario_id=probe.SCENARIO_ID,
            strategy_scene={'support_mode':'anchors'}, completed=True, truncated=False,
            win=policy != 'continue_only', draw=False, actual_duration_s=100.,
            **{'return':float(policy != 'continue_only')},
            diagnostics={'sampled_center_fraction':.5, 'damage_dealt':100.})
            for case in cases for policy in probe.POLICIES]
    sources = {relative:runner.sha(runner.ROOT / relative) for relative in probe.SOURCES}
    for relative in sources:
        target = directory / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((runner.ROOT / relative).read_bytes())
    manifest = dict(scenario_id=probe.SCENARIO_ID, data_role='development_calibration',
        independent_new_test=False, checkpoint_selection=False, learned_weights_loaded=False,
        optimizers_created=0, SGD_steps=0, real_nav2_in_loop=False, official_UL_UC_training=False,
        implementation_sha256_before=sources, scene_config_sha256=sources[probe.SCENE_CONFIG],
        modes=['anchors'], policies=list(probe.POLICIES), cases=cases,
        expected_episodes=len(rows), gate_thresholds=probe.GATE_THRESHOLDS)
    expected = {(case['seed'],case['style'],case['side']) for case in cases
                if case['style'] in probe.SCRIPTED_STYLES}
    gates = {'anchors':probe.evaluate_gate(rows, 'anchors', expected_cases=expected)}
    summary = dict(manifest, status='complete', sources_unchanged=True, all_completed=True,
        unexpected_truncations=0, actual_episodes=len(rows), gates=gates,
        implementation_sha256_after=sources)
    gate = {'gates':gates, 'automatic_training_launched':False}
    write(directory/'manifest.json', manifest)
    write(directory/'summary.json', summary)
    write(directory/'development_gate.json', gate)
    write_rows(directory/'episodes.jsonl', rows)
    registration = dict(development_gate_run=str(directory), support_mode='anchors',
        development_gate_sha256=runner.sha(directory/'development_gate.json'),
        scene_config_sha256=sources[probe.SCENE_CONFIG])
    return directory, registration


def test_gate_accepts_actual_before_after_manifest_contract(development):
    directory, registration = development
    assert 'implementation_sha256' not in runner.read_json(directory/'manifest.json')
    assert runner.verify_development_gate(registration)['gates']['anchors']['passed']


def test_gate_optional_key_matches_reporter_semantics(development):
    directory, registration = development
    for name in ('development_gate.json', 'summary.json'):
        artifact = runner.read_json(directory/name)
        artifact['gates']['accepted'] = artifact['gates'].pop('anchors')
        write(directory/name, artifact)
    registration.update(development_gate_key='accepted',
        development_gate_sha256=runner.sha(directory/'development_gate.json'))
    assert runner.verify_development_gate(registration)['gates']['accepted']['passed']


@pytest.mark.parametrize('mutation,match', [
    ('false_criterion','all development gate criteria'),
    ('empty_criteria','all development gate criteria'),
    ('wrong_hash','differs from registration'),
    ('missing_before','source maps disagree'),
    ('after_changed','source maps disagree'),
    ('copied_source','changed after accepted'),
    ('missing_row','counts or identities'),
    ('duplicate_row','counts or identities'),
    ('truncated_row','incomplete or wrong-scene'),
    ('forged_duration','raw episode evidence'),
    ('count_summary','counts or identities'),
    ('manifest_summary','manifest or gate'),
])
def test_gate_rejects_flags_and_inconsistent_raw_evidence(development, mutation, match):
    directory, registration = development
    gate = runner.read_json(directory/'development_gate.json')
    manifest = runner.read_json(directory/'manifest.json')
    summary = runner.read_json(directory/'summary.json')
    rows = runner.read_jsonl(directory/'episodes.jsonl')
    if mutation == 'false_criterion':
        gate['gates']['anchors']['criteria']['median_duration_at_least_60s'] = False
    elif mutation == 'empty_criteria':gate['gates']['anchors']['criteria'] = {}
    elif mutation == 'wrong_hash':registration['development_gate_sha256'] = 'wrong'
    elif mutation == 'missing_before':manifest.pop('implementation_sha256_before')
    elif mutation == 'after_changed':summary['implementation_sha256_after'] = {}
    elif mutation == 'copied_source':(directory/'source'/probe.SOURCES[0]).write_text('changed')
    elif mutation == 'missing_row':rows.pop()
    elif mutation == 'duplicate_row':rows[-1] = copy.deepcopy(rows[0])
    elif mutation == 'truncated_row':rows[0].update(completed=False,truncated=True)
    elif mutation == 'forged_duration':
        for row in rows:row['actual_duration_s'] = 10.
    elif mutation == 'count_summary':summary['actual_episodes'] += 1
    elif mutation == 'manifest_summary':summary['policies'] = ['forged']
    write(directory/'development_gate.json',gate)
    write(directory/'manifest.json',manifest)
    write(directory/'summary.json',summary)
    write_rows(directory/'episodes.jsonl',rows)
    if mutation != 'wrong_hash':registration['development_gate_sha256'] = runner.sha(directory/'development_gate.json')
    with pytest.raises(ValueError,match=match):runner.verify_development_gate(registration)


@pytest.fixture
def completed(tmp_path, monkeypatch):
    run = tmp_path/'completed'
    run.mkdir()
    monkeypatch.setattr(trainer,'SOURCE_FILES',('source.py',))
    (run/'source').mkdir()
    (run/'source/source.py').write_text('frozen training')
    hashes = {'source.py':runner.sha(run/'source/source.py')}
    config = dict(memory='mlp',seed=1701,support_mode='anchors',target_decisions=5,
        train_styles=['capture'],epochs=4,episodes_per_update=2,implementation_sha256=hashes,
        scenario_id=trainer.SCENARIO_ID)
    episodes = [dict(sequence=index,seed=trainer.training_episode_seed(1701,index-1),seed_role='train',
        decisions=3,cumulative_decisions=3*index,simulated_s=1.5,terminated=True,truncated=False,
        opponent_style='capture',team=0,support_mode='anchors') for index in (1,2)]
    updates = [dict(update=1,batch_decisions=6,decisions=6,completed_episodes=2,truncated_sequences=0,
        epochs=4,individual_timesteps_shuffled=False,
        recurrent_recomputation='chronological_from_episode_start_full_BPTT',
        actor_decisions=4,forced_single_legal_decisions=2)]
    summary = dict(status='complete',actual_budget_meets_target=True,all_parameters_finite=True,
        truncated_sequences=0,completed_training_episodes=2,sequence_count=2,updates=1,
        scenario_id=trainer.SCENARIO_ID,memory='mlp',support_mode='anchors',target_decisions=5,
        decisions=6,budget_overshoot_decisions=1)
    initial = dict(metadata=config,decisions=0,updates=0,sequence_count=0,training_episode_seeds=[])
    final = dict(metadata=config,decisions=6,updates=1,sequence_count=2,episode_boundary=True,
        training_episode_seeds=[row['seed'] for row in episodes])
    monkeypatch.setattr(trainer,'load_strategy_checkpoint',lambda path:(None,initial if path.name=='initial.pt' else final))
    for name,value in [('config.json',config),('summary.json',summary)]:write(run/name,value)
    write_rows(run/'episodes.jsonl',episodes)
    write_rows(run/'updates.jsonl',updates)
    return run,config,hashes,initial,final


def test_completed_skip_requires_raw_complete_accounting(completed):
    run,config,hashes,_,_ = completed
    assert runner.validate_completed_run(run,config,hashes)['decisions'] == 6


@pytest.mark.parametrize('mutation,match', [
    ('incomplete','incomplete run'),('hyper','differs from registration'),
    ('raw_count','episode accounting'),('raw_terminal','episode accounting'),
    ('raw_seed','episode accounting'),('update_count','PPO update accounting'),
    ('forced_count','PPO update accounting'),('summary_count','final counters'),
    ('final_count','final counters'),('initial_count','checkpoint boundary'),
    ('copied_source','copied source'),('missing_updates','complete registered accounting'),
])
def test_completed_skip_rejects_changed_metadata_and_accounting(completed, mutation, match):
    run,config,hashes,initial,final = completed
    expected = copy.deepcopy(config)
    if mutation == 'incomplete':(run/'summary.json').unlink()
    elif mutation == 'hyper':expected['epochs'] = 5
    elif mutation.startswith('raw_'):
        rows = runner.read_jsonl(run/'episodes.jsonl')
        key,value = {'raw_count':('cumulative_decisions',4),
            'raw_terminal':('terminated',False),'raw_seed':('seed',73001)}[mutation]
        rows[0][key] = value
        write_rows(run/'episodes.jsonl',rows)
    elif mutation in ('update_count','forced_count'):
        rows = runner.read_jsonl(run/'updates.jsonl')
        rows[0]['batch_decisions' if mutation=='update_count' else 'forced_single_legal_decisions'] += 1
        write_rows(run/'updates.jsonl',rows)
    elif mutation == 'summary_count':
        summary = runner.read_json(run/'summary.json');summary['decisions'] += 1;write(run/'summary.json',summary)
    elif mutation == 'final_count':final['decisions'] += 1
    elif mutation == 'initial_count':initial['decisions'] = 1
    elif mutation == 'copied_source':(run/'source/source.py').write_text('changed')
    elif mutation == 'missing_updates':write_rows(run/'updates.jsonl',[])
    with pytest.raises((ValueError,RuntimeError),match=match):runner.validate_completed_run(run,expected,hashes)


def registration_fixture():
    labels=['continue_only','fixed_center','bt_reactive','bt_memory']
    for memory,seed in itertools.product(('mlp','gru'),(1701,1709)):
        labels.append(f'{memory}_s{seed}')
        if memory=='gru':labels.append(f'{memory}_s{seed}_reset')
    return dict(scenario_id=trainer.SCENARIO_ID,run_suffix='unit',support_mode='anchors',
        memory_variants=['mlp','gru'],training_seeds=[1701,1709],train_styles=['capture','resupply','pretrained'],
        test_seeds=[73001,73002],test_styles=['pretrained','pursuit'],test_sides=[0,1],test_policies=labels,
        minimum_decisions_per_run=8,episodes_per_update=4,epochs=4,gamma_per_second=.997,
        lambda_per_second=.995,learning_rate=.001,entropy_coefficient=.001,scene_config_sha256='scene')


@pytest.mark.parametrize('key,value', [('memory_variants',['mlp','mlp']),('training_seeds',[True]),
    ('test_seeds',[62011,62012]),('test_policies',['continue_only']),('epochs',0)])
def test_registration_rejects_invalid_plan_before_side_effects(key,value):
    registration=registration_fixture();registration[key]=value
    with pytest.raises(ValueError):runner.validate_registration(registration)


@pytest.fixture
def mocked_main(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    source=tmp_path/'source.py';source.write_text('source frozen')
    hashes=lambda:{'source.py':runner.sha(source)}
    monkeypatch.setattr(runner,'registration_source_hashes',hashes)
    monkeypatch.setattr(runner,'verify_development_gate',lambda registration:None)
    validated=[]
    monkeypatch.setattr(runner,'validate_completed_run',lambda run,expected,sha:validated.append((run,expected)))
    registration=registration_fixture();registration['implementation_sha256']=hashes()
    path=tmp_path/'registration.json';write(path,registration)
    calls=[]
    def subprocess_run(command,**kwargs):
        calls.append((command,kwargs))
        if '--run' in command:Path(command[command.index('--run')+1]).mkdir(parents=True)
        elif '--out' in command:Path(command[command.index('--out')+1]).mkdir(parents=True)
    monkeypatch.setattr(runner.subprocess,'run',subprocess_run)
    return path,registration,calls,validated,source


def test_main_freezes_registration_and_sources_around_all_subprocesses(mocked_main):
    path,registration,calls,validated,_=mocked_main
    runner.main(['--registration',str(path)])
    experiment=path.parent/'runs/strategy_v2_experiment_unit'
    assert (experiment/'registration.json').read_bytes()==path.read_bytes()
    assert runner.read_json(experiment/'summary.json')['sources_unchanged'] is True
    ledger=runner.read_jsonl(experiment/'subprocesses.jsonl')
    assert len(calls)==len(ledger)==6 and len(validated)==8
    assert all(row['sources_unchanged'] and row['implementation_sha256_before']==row['implementation_sha256_after'] for row in ledger)
    for command,kwargs in calls:
        assert kwargs['env']['CUDA_VISIBLE_DEVICES']==''
        assert kwargs['env']['OMP_NUM_THREADS']==kwargs['env']['OPENBLAS_NUM_THREADS']=='2'
        if '--torch-threads' in command:assert command[command.index('--torch-threads')+1]=='2'
    report=calls[-1][0]
    assert report[report.index('--registration')+1]==str(experiment/'registration.json')
    with pytest.raises(FileExistsError,match='finished experiment'):runner.main(['--registration',str(path)])


@pytest.mark.parametrize('mutation',('registration','source','snapshot'))
def test_main_rejects_mutation_after_first_child_before_next_child(mocked_main,monkeypatch,mutation):
    path,_,calls,_,source=mocked_main
    original=runner.subprocess.run
    def changed(command,**kwargs):
        original(command,**kwargs)
        if mutation=='registration':path.write_text('{}')
        elif mutation=='source':source.write_text('changed')
        else:(path.parent/'runs/strategy_v2_experiment_unit/registration.json').write_text('{}')
    monkeypatch.setattr(runner.subprocess,'run',changed)
    with pytest.raises(ValueError,match='changed'):runner.main(['--registration',str(path)])
    assert len(calls)==1


def test_main_refuses_unregistered_source_hash_before_output(mocked_main):
    path,registration,calls,_,_=mocked_main
    registration['implementation_sha256']={};write(path,registration)
    with pytest.raises(ValueError,match='complete implementation source map'):runner.main(['--registration',str(path)])
    assert not calls and not (path.parent/'runs').exists()


def test_main_validates_completed_skips_before_exposing_test_seeds(mocked_main):
    path,registration,calls,validated,_=mocked_main
    for memory,seed in itertools.product(registration['memory_variants'],registration['training_seeds']):
        (path.parent/'runs'/f'strategy_v2_{memory}_s{seed}_8_unit').mkdir(parents=True)
    runner.main(['--registration',str(path)])
    assert len(calls)==2 and len(validated)==8
    assert all('--run' not in command for command,_ in calls)
    assert '--checkpoint' in calls[0][0]


def test_main_records_child_failure_without_starting_next_child(mocked_main,monkeypatch):
    path,_,calls,_,_=mocked_main
    original=runner.subprocess.run
    def failed(command,**kwargs):
        original(command,**kwargs)
        raise runner.subprocess.CalledProcessError(2,command)
    monkeypatch.setattr(runner.subprocess,'run',failed)
    with pytest.raises(runner.subprocess.CalledProcessError):runner.main(['--registration',str(path)])
    assert len(calls)==1
    experiment=path.parent/'runs/strategy_v2_experiment_unit'
    ledger=runner.read_jsonl(experiment/'subprocesses.jsonl')
    assert ledger[0]['status']=='error' and ledger[0]['sources_unchanged']
    assert not (experiment/'summary.json').exists()


def test_registration_source_map_contains_trainer_and_all_artifact_producers():
    hashes=runner.registration_source_hashes()
    required=set(trainer.SOURCE_FILES)|{'scripts/run_strategy_v2_experiment.py',
        'scripts/evaluate_strategy_v2.py','scripts/report_strategy_v2.py',
        'scripts/evaluate_temporal_phase.py','scripts/audit_temporal_policy_leverage.py',
        'rl_bt/temporal_baselines.py'}
    assert required<=set(hashes) and all(len(value)==64 for value in hashes.values())
