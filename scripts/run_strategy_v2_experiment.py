#!/usr/bin/env python3
"""Run only a registered, development-gated strategy experiment on CPU."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def registration_source_hashes():
    """Complete contract used to create and interpret the registered artifacts."""
    from scripts.train_strategy_v2 import SOURCE_FILES
    extra = ('scripts/run_strategy_v2_experiment.py', 'scripts/evaluate_strategy_v2.py',
        'scripts/report_strategy_v2.py', 'scripts/evaluate_temporal_phase.py',
        'scripts/audit_temporal_policy_leverage.py', 'rl_bt/temporal_baselines.py',
        'scripts/probe_strategy_scenarios.py')
    return {relative:sha(ROOT/relative) for relative in dict.fromkeys(SOURCE_FILES+extra)}


def verify_development_gate(registration):
    from scripts import probe_strategy_scenarios as probe
    directory=ROOT/registration['development_gate_run']
    gate=read_json(directory/'development_gate.json')
    manifest=read_json(directory/'manifest.json')
    summary=read_json(directory/'summary.json')
    rows=read_jsonl(directory/'episodes.jsonl')
    mode=registration['support_mode']
    selected=gate.get('gates',{}).get(registration.get('development_gate_key',mode),{})
    if selected.get('support_mode')!=mode or selected.get('passed') is not True or \
            not selected.get('criteria') or not all(value is True for value in selected['criteria'].values()):
        raise ValueError('The selected scenario has not passed all development gate criteria')
    if summary.get('status')!='complete' or summary.get('sources_unchanged') is not True or \
            summary.get('all_completed') is not True or summary.get('unexpected_truncations')!=0:
        raise ValueError('Development calibration is incomplete or changed sources')
    if manifest.get('scenario_id')!=probe.SCENARIO_ID or manifest.get('data_role')!='development_calibration' or \
            manifest.get('independent_new_test') is not False or manifest.get('checkpoint_selection') is not False or \
            manifest.get('learned_weights_loaded') is not False or manifest.get('optimizers_created')!=0 or \
            manifest.get('SGD_steps')!=0 or manifest.get('real_nav2_in_loop') is not False or \
            manifest.get('official_UL_UC_training') is not False:
        raise ValueError('Development calibration has a different scope')
    if sha(directory/'development_gate.json')!=registration['development_gate_sha256']:
        raise ValueError('Development gate differs from registration')
    before=manifest.get('implementation_sha256_before')
    if not before or set(before)!=set(probe.SOURCES) or summary.get('implementation_sha256_after')!=before:
        raise ValueError('Development source maps disagree')
    for relative,digest in before.items():
        if sha(ROOT/relative)!=digest or sha(directory/'source'/relative)!=digest:
            raise ValueError(f'Scene/probe changed after accepted development calibration: {relative}')
    if any(summary.get(key)!=value for key,value in manifest.items()) or summary.get('gates')!=gate.get('gates'):
        raise ValueError('Development manifest or gate disagrees with summary')
    if registration['scene_config_sha256']!=sha(ROOT/probe.SCENE_CONFIG) or \
            manifest.get('scene_config_sha256')!=registration['scene_config_sha256']:
        raise ValueError('Scene configuration differs from registration')
    modes,policies=manifest.get('modes',[]),manifest.get('policies',[])
    cases=[(row['seed'],row['style'],row['side']) for row in manifest.get('cases',[])]
    if not modes or len(modes)!=len(set(modes)) or mode not in modes or policies!=list(probe.POLICIES) or \
            not cases or len(cases)!=len(set(cases)):
        raise ValueError('Development manifest has invalid case identities')
    seeds,styles={case[0] for case in cases},{case[1] for case in cases}
    if seeds & {51001,51002,73001,73002} or not set(probe.SCRIPTED_STYLES)<=styles or \
            not styles<=set(probe.ALLOWED_STYLES) or set(cases)!=set(itertools.product(seeds,styles,(0,1))):
        raise ValueError('Development cases do not form the declared development split')
    expected={(support,policy,*case) for support in modes for policy in policies for case in cases}
    actual=[(row['support_mode'],row['policy'],row['seed'],row['style'],row['side']) for row in rows]
    if len(actual)!=len(expected) or set(actual)!=expected or manifest.get('expected_episodes')!=len(expected) or \
            summary.get('actual_episodes')!=len(expected):
        raise ValueError('Development actual episode counts or identities disagree')
    if any(row.get('completed') is not True or row.get('truncated') is not False or
           row.get('scenario_id')!=probe.SCENARIO_ID or
           row.get('strategy_scene',{}).get('support_mode')!=row['support_mode'] or
           not math.isfinite(row['actual_duration_s']) or row['actual_duration_s']<=0 for row in rows):
        raise ValueError('Development contains incomplete or wrong-scene raw episodes')
    expected_scripted={case for case in cases if case[1] in probe.SCRIPTED_STYLES}
    recomputed=probe.evaluate_gate(rows,mode,expected_cases=expected_scripted)
    if recomputed!=selected or recomputed.get('passed') is not True or \
            manifest.get('gate_thresholds')!=probe.GATE_THRESHOLDS:
        raise ValueError('Development gate disagrees with its raw episode evidence')
    return gate


def validate_completed_run(run, expected, source_hashes):
    """Validate raw completed accounting before skipping or exposing test seeds."""
    from scripts.train_strategy_v2 import load_strategy_checkpoint, SOURCE_FILES, training_episode_seed
    if not (run/'summary.json').is_file():
        raise RuntimeError(f'Existing incomplete run will not be overwritten or called exact resume: {run}')
    config,summary=read_json(run/'config.json'),read_json(run/'summary.json')
    episodes,updates=read_jsonl(run/'episodes.jsonl'),read_jsonl(run/'updates.jsonl')
    _,initial=load_strategy_checkpoint(run/'initial.pt')
    _,final=load_strategy_checkpoint(run/'final.pt')
    sources={relative:source_hashes[relative] for relative in SOURCE_FILES}
    if any(config.get(key)!=value for key,value in expected.items()) or \
            initial['metadata']!=config or final['metadata']!=config or config.get('implementation_sha256')!=sources:
        raise ValueError(f'Existing checkpoint differs from registration: {run}')
    if any(sha(run/'source'/relative)!=digest for relative,digest in sources.items()):
        raise ValueError('Training copied source changed')
    if initial['decisions']!=0 or initial['updates']!=0 or initial.get('sequence_count')!=0 or \
            initial.get('training_episode_seeds')!=[] or final.get('episode_boundary') is not True:
        raise ValueError('Training initial/final checkpoint boundary differs')
    if not episodes or not updates or summary.get('status')!='complete' or \
            summary.get('actual_budget_meets_target') is not True or summary.get('all_parameters_finite') is not True or \
            summary.get('truncated_sequences')!=0 or summary.get('completed_training_episodes')!=len(episodes) or \
            summary.get('sequence_count')!=len(episodes) or summary.get('updates')!=len(updates) or \
            any(summary.get(key)!=config.get(key) for key in ('scenario_id','memory','support_mode','target_decisions')):
        raise ValueError('Training summary lacks complete registered accounting')
    cumulative=0
    seeds=[]
    for index,row in enumerate(episodes,1):
        count=row['decisions']
        cumulative+=count
        seeds.append(training_episode_seed(config['seed'],index-1))
        if isinstance(count,bool) or not isinstance(count,int) or count<1 or row['sequence']!=index or \
                row['cumulative_decisions']!=cumulative or row.get('terminated') is not True or \
                row.get('truncated') is not False or row.get('seed_role')!='train' or \
                row.get('support_mode')!=config['support_mode'] or row.get('seed')!=seeds[-1] or \
                row.get('opponent_style') not in config['train_styles'] or row.get('team') not in (0,1) or \
                not math.isfinite(row['simulated_s']) or row['simulated_s']<=0:
            raise ValueError('Training raw episode accounting differs')
        if index<len(episodes) and cumulative>=config['target_decisions']:
            raise ValueError('Training continued after the registered complete-episode budget')
    if cumulative!=summary['decisions'] or cumulative<config['target_decisions'] or \
            summary.get('budget_overshoot_decisions')!=cumulative-config['target_decisions'] or \
            final.get('decisions')!=cumulative or final.get('updates')!=len(updates) or \
            final.get('sequence_count')!=len(episodes) or final.get('training_episode_seeds')!=seeds:
        raise ValueError('Training final counters disagree with raw episodes')
    consumed=update_decisions=0
    for index,row in enumerate(updates,1):
        batch=episodes[consumed:consumed+config['episodes_per_update']]
        consumed+=len(batch)
        batch_decisions=sum(episode['decisions'] for episode in batch)
        update_decisions+=batch_decisions
        if not batch or row['update']!=index or row['batch_decisions']!=batch_decisions or \
                row['decisions']!=update_decisions or row.get('completed_episodes')!=consumed or \
                row.get('truncated_sequences')!=0 or row['epochs']!=config['epochs'] or \
                row.get('individual_timesteps_shuffled') is not False or \
                row.get('recurrent_recomputation')!='chronological_from_episode_start_full_BPTT' or \
                row['actor_decisions']<0 or row['forced_single_legal_decisions']<0 or \
                row['actor_decisions']+row['forced_single_legal_decisions']!=batch_decisions:
            raise ValueError('Training raw PPO update accounting differs')
    if consumed!=len(episodes) or update_decisions!=cumulative:
        raise ValueError('Training raw PPO updates omit episodes')
    return summary


def validate_registration(registration):
    from scripts.train_strategy_v2 import SCENARIO_ID, TEST_SEEDS, validate_train_styles
    if registration.get('scenario_id')!=SCENARIO_ID:
        raise ValueError('Registration scenario is not strategy v2')
    for key in ('memory_variants','training_seeds','train_styles','test_seeds','test_styles','test_sides'):
        values=registration[key]
        if not values or len(values)!=len(set(values)):
            raise ValueError(f'Registration contains empty or duplicate {key}')
    if set(registration['memory_variants'])!={'mlp','gru'} or \
            any(isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32
                for seed in registration['training_seeds']) or \
            set(registration['test_seeds'])!=set(TEST_SEEDS) or set(registration['test_sides'])!={0,1}:
        raise ValueError('Registered memory variants or train/test identities differ')
    validate_train_styles(registration['train_styles'])
    if set(registration['test_styles'])!={'pretrained','pursuit'} or 'pursuit' in registration['train_styles']:
        raise ValueError('Registered test styles differ from the held-out style contract')
    labels=['continue_only','fixed_center','bt_reactive','bt_memory']
    for memory in registration['memory_variants']:
        for seed in registration['training_seeds']:
            label=f'{memory}_s{seed}'
            labels.append(label)
            if memory=='gru':labels.append(label+'_reset')
    if registration.get('test_policies')!=labels:
        raise ValueError('Registered evaluation policies differ from the generated order')
    for key in ('minimum_decisions_per_run','episodes_per_update','epochs'):
        if isinstance(registration[key],bool) or not isinstance(registration[key],int) or registration[key]<1:
            raise ValueError(f'Registered {key} must be a positive integer')


def verify_frozen_inputs(registration_path,registration_bytes,snapshot,hashes):
    if Path(registration_path).read_bytes()!=registration_bytes or snapshot.read_bytes()!=registration_bytes:
        raise ValueError('Experiment registration bytes changed after freezing')
    if registration_source_hashes()!=hashes:
        raise ValueError('Registered implementation source changed during experiment')


def run_checked(command,*,environment,registration_path,registration_bytes,snapshot,hashes,ledger):
    verify_frozen_inputs(registration_path,registration_bytes,snapshot,hashes)
    record={'command':command,'implementation_sha256_before':dict(hashes),
        'registration_sha256':hashlib.sha256(registration_bytes).hexdigest()}
    try:
        subprocess.run(command,cwd=ROOT,env=environment,check=True)
        record['status']='complete'
    except BaseException as error:
        record.update(status='error',error=repr(error))
        raise
    finally:
        record['implementation_sha256_after']=registration_source_hashes()
        record['sources_unchanged']=record['implementation_sha256_after']==hashes
        with ledger.open('a') as output:
            output.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
        verify_frozen_inputs(registration_path,registration_bytes,snapshot,hashes)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration',type=Path,required=True)
    args=parser.parse_args(argv)
    registration_path=args.registration.resolve()
    registration_bytes=registration_path.read_bytes()
    registration=json.loads(registration_bytes)
    validate_registration(registration)
    hashes=registration_source_hashes()
    if registration.get('implementation_sha256')!=hashes:
        raise ValueError('Registration must freeze the complete implementation source map')
    verify_development_gate(registration)
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    suffix=registration['run_suffix']
    if not suffix or not suffix.replace('_','').isalnum():
        raise ValueError('Unsafe run suffix')
    experiment=ROOT/'runs'/f'strategy_v2_experiment_{suffix}'
    snapshot=experiment/'registration.json'
    if experiment.exists():
        if not snapshot.is_file() or snapshot.read_bytes()!=registration_bytes:
            raise ValueError('Existing experiment has a different registration snapshot')
        if (experiment/'summary.json').exists():
            raise FileExistsError(f'Refusing to overwrite a finished experiment: {experiment}')
    else:
        experiment.mkdir(parents=True,exist_ok=False)
        snapshot.write_bytes(registration_bytes)
        for relative,digest in hashes.items():
            target=experiment/'source'/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/relative).read_bytes())
            if sha(target)!=digest:
                raise ValueError(f'Source changed while snapshotting: {relative}')
        write_json(experiment/'manifest.json',{'registration_path':str(registration_path),
            'registration_sha256':hashlib.sha256(registration_bytes).hexdigest(),
            'implementation_sha256':hashes,'CPU_threads':2,'CUDA_VISIBLE_DEVICES':''})
    verify_frozen_inputs(registration_path,registration_bytes,snapshot,hashes)
    if any(sha(experiment/'source'/relative)!=digest for relative,digest in hashes.items()):
        raise ValueError('Frozen experiment source snapshot changed')
    checked=dict(environment=environment,registration_path=registration_path,registration_bytes=registration_bytes,
        snapshot=snapshot,hashes=hashes,ledger=experiment/'subprocesses.jsonl')
    paths=[]
    run_expectations=[]
    for memory in registration['memory_variants']:
        for seed in registration['training_seeds']:
            label=f'{memory}_s{seed}'
            run=ROOT/'runs'/f'strategy_v2_{label}_{registration["minimum_decisions_per_run"]}_{suffix}'
            paths.append((label,run))
            expected={'memory':memory,'seed':seed,'support_mode':registration['support_mode'],
                'target_decisions':registration['minimum_decisions_per_run'],
                'train_styles':registration['train_styles'],'epochs':registration['epochs'],
                'episodes_per_update':registration['episodes_per_update'],
                'gamma_per_second':registration['gamma_per_second'],'lambda_per_second':registration['lambda_per_second'],
                'learning_rate':registration['learning_rate'],'entropy_coef':registration['entropy_coefficient'],
                'BC_updates':0,'historical_model_initialization':False,'scene_config_sha256':registration['scene_config_sha256'],
                'randomization':True,'reward_profile':'upstream','real_nav2_in_loop':False,'official_UL_UC_training':False,
                'seed_role':'train','device':'cpu','torch_threads':2,'heldout_styles_used_for_training':False,
                'final_checkpoint_selection':'fixed_final_budget_no_evaluation_selection',
                'recurrent_training':'full_sequence_BPTT_from_zero_state_each_episode_each_epoch'}
            run_expectations.append((run,expected))
            verify_frozen_inputs(registration_path,registration_bytes,snapshot,hashes)
            if run.exists():
                validate_completed_run(run,expected,hashes)
                print(f'Validated completed {label}',flush=True)
                continue
            command=[sys.executable,str(ROOT/'scripts/train_strategy_v2.py'),'--run',str(run),
                '--memory',memory,'--seed',str(seed),'--support-mode',registration['support_mode'],
                '--train-styles',*registration['train_styles'],'--decisions',str(registration['minimum_decisions_per_run']),
                '--episodes-per-update',str(registration['episodes_per_update']),'--epochs',str(registration['epochs']),
                '--gamma-per-second',str(registration['gamma_per_second']),'--lambda-per-second',str(registration['lambda_per_second']),
                '--learning-rate',str(registration['learning_rate']),'--entropy-coef',str(registration['entropy_coefficient']),
                '--torch-threads','2']
            print(f'Starting registered {label}',flush=True)
            run_checked(command,**checked)
            validate_completed_run(run,expected,hashes)
    for run,expected in run_expectations:
        validate_completed_run(run,expected,hashes)
    evaluation=ROOT/'runs'/f'strategy_v2_frozen_evaluation_{suffix}'
    if evaluation.exists():
        raise FileExistsError(f'Refusing to overwrite final evaluation: {evaluation}')
    command=[sys.executable,str(ROOT/'scripts/evaluate_strategy_v2.py')]
    for label,run in paths:
        command+=['--checkpoint',f'{label}={run/"final.pt"}']
    command+=['--support-mode',registration['support_mode'],'--seeds',*map(str,registration['test_seeds']),
        '--styles',*registration['test_styles'],'--sides',*map(str,registration['test_sides']),
        '--split','test','--workers','2','--out',str(evaluation)]
    run_checked(command,**checked)
    report=ROOT/'data/reports'/f'strategy_v2_{suffix}'
    run_checked([sys.executable,str(ROOT/'scripts/report_strategy_v2.py'),
        '--registration',str(snapshot),'--runs',*[str(run) for _,run in paths],
        '--evaluation',str(evaluation),'--out',str(ROOT/'data/reports'/f'strategy_v2_{suffix}')],
        **checked)
    verify_frozen_inputs(registration_path,registration_bytes,snapshot,hashes)
    write_json(experiment/'summary.json',{'status':'complete',
        'registration_sha256':hashlib.sha256(registration_bytes).hexdigest(),'registration_snapshot':str(snapshot),
        'implementation_sha256':hashes,'sources_unchanged':True,'runs':[str(run) for _,run in paths],
        'evaluation':str(evaluation),'report':str(report)})


if __name__=='__main__':
    main()
