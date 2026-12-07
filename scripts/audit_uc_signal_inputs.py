"""List every trained raw input, its proposed source, and deployment gaps."""
import argparse
import json
from pathlib import Path

import numpy as np

from rl_bt.uc_tempo_observation import STATE_FIELDS
from scripts.train_uc_signal_policy import load
from rl_bt.uc_signal_learning import SignalEnv

GROUPS = [
    ('clock', ('now_s', 'sample_at_s', 'received_at_s'), 'reconciled per-source clocks; original sampling can be unknown'),
    ('robot_health', ('hp', 'alive', 'hp_drop', 'public_last_hit_s'), '0x0201 plus received-history derivation; robot identity required'),
    ('structures', ('outpost_hp', 'enemy_base_hp', 'own_base_hp', 'own_outpost_hp', 'observed_own_base_loss', 'observed_enemy_base_loss'),
     '0x0003 plus validated R/B ownership; loss features are causal differences of received samples'),
    ('control', ('own_control', 'enemy_control'), '0x0003; training /420 proxy normalization remains uncalibrated'),
    ('base_permission', ('base_exposed',), 'authoritative armor/field state; training post-outpost proxy is incomplete'),
    ('bt_tasks', ('target', 'mask', 'pending', 'pending_due_s', 'last_switch_s', 'latch', 'finished'), 'actual XML BT/task executor; pending_due is a plan, never future execution truth'),
    ('navigation', ('eta_s', 'remaining_s', 'dock_s'), 'Nav2/MPPI acceptance, arrival and supply activation receipts; static ETA is not validated live ETA'),
    ('risk_features', ('risk', 'cue_valid', 'cue_age_s', 'risk_trend'), 'received perception plus deployed risk extractor; currently station influence proxy'),
    ('team_features', ('request', 'ally_coverage', 'ally_valid', 'ally_age_s'), 'received teammate reports plus online coverage extractor'),
    ('capability', ('capability',), 'simulated effect amplitude /165; no calibrated real source'),
    ('posture', ('spin',), 'accepted BT intention; not referee posture enum or measured yaw velocity'),
    ('preference', ('attack_preference',), 'explicit configuration; behavioural style effect still requires evaluation'),
]


def audit(root):
    settings, course, travel, _ = load(root)
    env = SignalEnv([131], travel, course, settings); env.observe()
    proposed = {key: (group, source) for group, keys, source in GROUPS for key in keys}
    raw = {key: value for key, value in env.raw_observation.items() if key != 'signals'}
    if set(raw) != set(proposed):
        raise ValueError(f'Unaccounted raw fields: {set(raw)^set(proposed)}')
    entries = [dict(field=key, shape=list(np.asarray(value).shape), group=proposed[key][0],
                    proposed_source=proposed[key][1], live_recording_verified=False)
               for key, value in raw.items()]
    for key, value in env.signals.items():
        entries.append(dict(field='signals.'+key, shape=list(np.asarray(value).shape),
            proposed_source='received source ledger and independently validated clock/map metadata', live_recording_verified=False))
    extra = ['own_recovery_scaled', 'own_cooling_scaled', 'own_defense_fraction', 'own_vulnerability_fraction',
             'own_attack_scaled', 'own_buff_valid', 'own_buff_age_scaled', 'radar_chances_scaled',
             'enemy_double_active', 'own_encryption_scaled', 'radar_status_valid', 'radar_status_age_scaled',
             'radio_locked', 'position_valid', 'position_age_scaled', 'enemy_buff_valid', 'enemy_buff_age_scaled',
             'self_age_scaled', 'structures_age_scaled', 'control_age_scaled', 'navigation_age_scaled']
    fields = list(STATE_FIELDS)+['attack_preference', 'own_outpost_fraction']+extra
    assert len(fields) == 55
    with np.load(root/'bc_submissions.npz') as f:
        alive = f['alive']; state = f['s'][alive]
        ranges = [dict(index=i, field=name, min=float(state[:, i].min()), max=float(state[:, i].max()))
                  for i, name in enumerate(fields)]
    contract = json.loads(Path('configs/uc_signal_deployment_contract_v1.json').read_text())
    result = dict(all_raw_fields_accounted=True, raw_field_groups=len(entries), fields=entries, state_training_ranges=ranges,
                  live_observation_alignment_verified=False, official_protocol_payload_decoding_only=True,
                  dispatch_enabled=contract['dispatch_enabled'],
                  unresolved_bindings={k: v for k, v in contract['bindings'].items() if v != 'verified'},
                  note='Training ranges are observed synthetic ranges, not real hardware admissibility bounds')
    (root/'deployment_input_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(raw_field_groups=len(entries), all_raw_fields_accounted=True,
                         unresolved_bindings=len(result['unresolved_bindings']), live_alignment_verified=False)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trained', type=Path, required=True)
    audit(p.parse_args().trained)
