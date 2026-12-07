from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import struct

import numpy as np
import pytest

from rl_bt.referee_protocol import decode_payload
from rl_bt.uc_radar_protocol import CHANNEL, LENGTHS, decode_radar_payload
from rl_bt.uc_source_ledger import PacketReceipt, UCSourceLedger
from rl_bt.uc_pressure_source_shadow import SourceAwarePressureShadow
from rl_bt.uc_pressure_shadow import PressureShadow
from rl_bt.uc_pressure_observation import EXTRA_BINDINGS as PRESSURE_BINDINGS
from rl_bt.uc_selector_shadow import EXTRA_BINDINGS as MAP_BINDINGS
from rl_bt.uc_tempo_observation import REQUIRED_BINDINGS, SCHEMA
from rl_bt.uc_tempo_source_gate import TIMED_SOURCES


def decode(cmd, payload, **kwargs):
    return decode_radar_payload(cmd, payload, channel=CHANNEL[cmd], byte_order='little', **kwargs)


def ledger():
    return UCSourceLedger(session_id='synthetic', sentry_id=7, radar_id=9, byte_order='little')


def receipt(cmd=0x0A02, sample=100, received=150, seq=1, payload=None):
    channel = CHANNEL[cmd]
    return PacketReceipt('synthetic', 7 if channel == 'referee_self' else 9,
                         channel, cmd, bytes(LENGTHS[cmd]) if payload is None else payload,
                         sample, received, seq)


def test_wireless_positions_offsets_reserved_slots_and_units():
    words = [100, 200, 65535, 65535, 300, 400, 500, 600, 65535, 65535, 0, 0]
    result = decode(0x0A01, struct.pack('<12H', *words))
    assert result == dict(other_1_xy_m=(1., 2.), other_3_xy_m=(3., 4.),
                          other_4_xy_m=(5., 6.), other_7_xy_m=(0., 0.))


def test_hp_and_allowance_reserved_offsets_do_not_create_absent_roles():
    hp = decode(0x0A02, struct.pack('<6H', 101, 65535, 303, 404, 65535, 0))
    assert hp == dict(other_1_hp=101, other_3_hp=303, other_4_hp=404, other_7_hp=0)
    ammo = decode(0x0A03, struct.pack('<5H', 11, 33, 44, 65535, 77))
    assert ammo['other_7_allowance'] == 77 and len(ammo) == 4


def test_enemy_buff_offsets_states_and_armor_local_coordinates():
    payload = bytearray([255]*47)
    for index, offset in enumerate((0, 14, 21, 28)):
        struct.pack_into('<BHBBH', payload, offset, 2+index, 400+index, 25, 30, 200)
    payload[35] = 6
    for offset in (36, 38, 39, 40):
        payload[offset] = 2
    struct.pack_into('<3H', payload, 41, 70, 80, 90)
    values = decode(0x0A05, payload)
    assert values['other_7_buff']['cooling_per_s'] == 403
    assert values['other_3_buff']['recovery_pct_per_s'] == 3
    assert values['other_7_buff']['vulnerability_pct'] == 30
    assert values['other_7_posture'] == 6 and values['other_1_primary_status'] == 2
    assert values['other_armor_face_fortify_circle_mm'] == (70, 80, 90)


def test_mark_flags_are_not_progress_percentages_or_self_vulnerability():
    values = decode(0x020C, struct.pack('<H', (1 << 5) | (1 << 8) | (1 << 15)))
    assert values['other_7_marked_vulnerable'] is True
    assert values['ally_3_special_mark'] is True
    assert len(values) == 8 and not any('pct' in key or key.startswith('own_') for key in values)


def test_double_buff_status_bits_and_encryption_are_separate():
    values = decode(0x020E, struct.pack('<BB3H', 2 | 4 | (3 << 3) | 32, 1 | (5 << 1), 10, 20, 30))
    assert values['double_vulnerability_chances'] == 2
    assert values['enemy_double_vulnerability_active']
    assert values['own_encryption_level'] == 3 and values['own_fortify_chances'] == 5
    assert decode(0x020E, bytes(8))['own_encryption_level'] is None
    with pytest.raises(ValueError, match='chance'):
        decode(0x020E, b'\x03'+bytes(7))


def test_raw_event_words_and_explicit_portable_byte_order():
    data = struct.pack('>HHII', 1200, 2400, 0xFFFFFFFF, 0xFFFFFFFF)
    values = decode_radar_payload(0x0A04, data, channel='radar_wireless', byte_order='big')
    assert values['other_gold'] == 1200 and values['other_total_gold'] == 2400
    assert values['other_field_events_raw'] == 0xFFFFFF
    assert values['other_terrain_events_raw'] == 0x3FFFFFFF


def test_wrong_channel_length_and_sentry_regular_rejection():
    with pytest.raises(ValueError, match='source'):
        decode_radar_payload(0x0A02, bytes(12), channel='referee_self', byte_order='little')
    with pytest.raises(ValueError, match='length'):
        decode(0x0A05, bytes(46))
    with pytest.raises(ValueError, match='byte_order'):
        decode_radar_payload(0x020C, bytes(2), channel='radar_regular', byte_order='native')
    with pytest.raises(ValueError, match='Unsupported'):
        decode_payload(0x0A02, bytes(12), byte_order='little')


def test_missing_is_unknown_and_received_zero_is_known():
    store = ledger()
    missing = store.snapshot(at_ms=0)
    assert missing['own_incoming_multiplier'] is None
    assert all(not x['valid'] and x['value'] is None for x in missing['fields'].values())
    store.ingest(receipt(0x0204))
    assert store.snapshot(at_ms=150)['own_incoming_multiplier'] == 1.
    store.set_radio_lock(True, at_ms=150)
    store.ingest(receipt(sample=150, received=200))
    assert store.snapshot(at_ms=200)['fields']['other_7_hp']['value'] == 0


def test_unlock_clears_only_wireless_and_relock_rejects_old_epoch():
    store = ledger()
    store.set_radio_lock(True, at_ms=0)
    for cmd in (0x0204, 0x020E, 0x0A02):
        store.ingest(receipt(cmd))
    store.set_radio_lock(False, at_ms=200)
    snap = store.snapshot(at_ms=200)
    assert snap['fields']['own_buff']['valid'] and snap['fields']['own_encryption_level']['value'] is None
    assert snap['fields']['double_vulnerability_chances']['valid']
    assert not snap['fields']['other_7_hp']['valid']
    store.set_radio_lock(True, at_ms=500)
    assert not store.ingest(receipt(sample=400, received=550))['accepted']
    assert store.ingest(receipt(sample=510, received=560))['accepted']
    snap = store.snapshot(at_ms=560)
    assert snap['fields']['other_7_hp']['valid'] and not snap['fields']['other_7_xy_m']['valid']


def test_per_packet_watermark_rejects_old_or_mutated_retransmission():
    store = ledger()
    store.set_radio_lock(True, at_ms=0)
    store.ingest(receipt(sample=200, received=250, seq=2))
    assert store.ingest(receipt(sample=100, received=300, seq=1))['reason'] == 'out_of_order'
    assert store.ingest(receipt(sample=200, received=350, seq=2))['reason'] == 'duplicate'
    with pytest.raises(ValueError, match='Retransmission'):
        store.ingest(receipt(sample=200, received=400, seq=2, payload=b'\x01'+bytes(11)))
    assert store.snapshot(at_ms=400)['fields']['other_1_hp']['value'] == 0


def test_age_does_not_restart_on_duplicate_receipt_and_other_channel_survives():
    store = ledger()
    store.set_radio_lock(True, at_ms=0)
    store.ingest(receipt(sample=0, received=10))
    store.ingest(receipt(sample=0, received=1200))
    store.ingest(receipt(0x0204, sample=1400, received=1500))
    snap = store.snapshot(at_ms=1501)
    assert not snap['fields']['other_7_hp']['valid']
    assert snap['fields']['own_buff']['valid']
    assert not store.ingest(receipt(sample=0, received=1700, seq=2))['accepted']


def test_identity_session_clock_and_sequence_are_checked():
    for patch, message in [({'session_id': 'another'}, 'session'), ({'sender_id': 109}, 'identity'),
                           ({'sampled_ms': 200}, 'Acquisition'), ({'sequence': True}, 'integer')]:
        with pytest.raises(ValueError, match=message):
            ledger().ingest(replace(receipt(), **patch))
    store = ledger()
    store.snapshot(at_ms=1000)
    with pytest.raises(ValueError, match='backwards'):
        store.ingest(receipt())


def test_authoritative_buff_does_not_get_double_applied():
    store = ledger()
    store.ingest(receipt(0x0204, payload=struct.pack('<BHBBH', 0, 50, 25, 30, 200)))
    store.ingest(receipt(0x020E, payload=struct.pack('<BB3H', 4 | 8, 0, 0, 0, 0)))
    assert store.snapshot(at_ms=150)['own_incoming_multiplier'] == pytest.approx(1.05)
    assert store.snapshot(at_ms=2151)['own_incoming_multiplier'] is None


def envelope(raw):
    return dict(profile='uc', robot_id=7, map_hash='synthetic-map', frame_id='map',
                candidate_ids=list(range(9)), raw=raw, source_times={
                    key: dict(sample_s=0., received_s=0., sequence=0) for key in TIMED_SOURCES},
                schema=SCHEMA, session_id='synthetic', observation_version='smoke-v1', candidate_version='smoke-v1')


def test_frozen_shadow_is_source_gated_without_inventing_buff_inputs():
    root = Path('runs/uc_pressure_styles_v1_20261206')
    with np.load(root/'numpy_export/shadow_observation_fixture.npz') as f:
        raw = {k: f[k].copy() for k in f.files}
    bindings = {k: 'verified' for k in REQUIRED_BINDINGS + MAP_BINDINGS + PRESSURE_BINDINGS}
    store = ledger()
    shadow = SourceAwarePressureShadow(PressureShadow.from_export(root, 96303), store,
                                       map_hash='synthetic-map', bindings=bindings)
    result = shadow.recommend(envelope(raw))
    assert result['recommendation']['candidate_id'] in (1, 2, 3)
    assert not result['sidecar_consumed_by_frozen_actor'] and not result['dispatch_allowed']
    assert result['telemetry']['own_incoming_multiplier'] is None
    changed = envelope(deepcopy(raw))
    changed['raw']['now_s'] = np.asarray(3.)
    changed['source_times']['navigation'] = dict(sample_s=3., received_s=3., sequence=1)
    denied = shadow.recommend(changed)
    assert denied['recommendation']['reason'] == 'stale_source:referee_self'
    assert denied['recommendation']['intent'] is None


def test_optional_radar_and_buffs_do_not_silently_change_frozen_logits():
    root = Path('runs/uc_pressure_styles_v1_20261206')
    with np.load(root/'numpy_export/shadow_observation_fixture.npz') as f:
        raw = {k: f[k].copy() for k in f.files}
    bindings = {k: 'verified' for k in REQUIRED_BINDINGS + MAP_BINDINGS + PRESSURE_BINDINGS}
    choices = []
    for vulnerability in (0, 100):
        store = ledger()
        store.set_radio_lock(True, at_ms=0)
        store.ingest(receipt(0x0204, sample=0, received=0,
                             payload=struct.pack('<BHBBH', 0, 0, 0, vulnerability, 100)))
        shadow = SourceAwarePressureShadow(PressureShadow.from_export(root, 96303), store,
                                           map_hash='synthetic-map', bindings=bindings)
        result = shadow.recommend(envelope(raw))
        choices.append(result['recommendation']['candidate_id'])
        assert result['telemetry']['own_incoming_multiplier'] == 1+vulnerability/100
    assert choices[0] == choices[1]  # Explicit limitation of the frozen actor.


def test_shared_source_adapter_refuses_cross_session_sidecars():
    class Fake:
        def recommend(self, *args, **kwargs):
            raise AssertionError('Must reject before model call')
    shadow = SourceAwarePressureShadow(Fake(), ledger(), map_hash='synthetic-map')
    with pytest.raises(ValueError, match='session'):
        shadow.recommend(dict(session_id='another'))
