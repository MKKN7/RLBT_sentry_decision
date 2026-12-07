"""UC sampled-source and buff curriculum on the existing station/ETA proxy.

Independent receipt schedules, aggregate buff events and station influence are
engineering randomizations, never RF demodulation, real trajectories or firing.
"""
import numpy as np
from torch import nn

from rl_bt.uc_pressure_learning import PressureEnv, PressurePolicy
from rl_bt.uc_selector_benchmark import SelectorEnv
from rl_bt.uc_local_route_guard import cancel_unavailable
from rl_bt.uc_signal_observation import STATE_DIM, CAND_DIM, encode_signals, radar_features

WIDTHS = dict(self=1, structures=4, control=2, navigation=18, own_buff=5,
              radar_status=3, positions=8, enemy_buffs=20, local_risk=9, team=10)
WIRELESS = ('positions', 'enemy_buffs')
REQUIRED = ('self', 'structures', 'control', 'navigation')


class ReceiptQueues:
    def __init__(self, seeds, settings, condition):
        if (settings['main_ttl_s'], settings['buff_ttl_s'], settings['radio_ttl_s']) != (2, 2, 1.5):
            raise ValueError('The registered encoder uses 2/2/1.5 second source TTLs')
        self.n = len(seeds)
        self.delays = {k: np.zeros((211, self.n)) for k in WIDTHS}
        self.arrival = {k: np.full((211, self.n), np.inf) for k in WIDTHS}
        self.values = {k: np.zeros((211, self.n, width)) for k, width in WIDTHS.items()}
        self.seen = {k: np.zeros((211, self.n), bool) for k in WIDTHS}
        self.last = {k: np.full(self.n, -1) for k in WIDTHS}
        self.lock_plan = np.ones((211, self.n), bool)
        self.epoch = np.zeros(self.n)
        self.locked = np.ones(self.n, bool)
        self.ttl = {k: (settings['radio_ttl_s'] if k in WIRELESS else settings['main_ttl_s']) for k in WIDTHS}
        self.rejected_old = np.zeros(self.n, int)
        self.rejected_epoch = np.zeros(self.n, int)
        self.rejected_stale = np.zeros(self.n, int)
        self.last_issue = -1
        for lane, seed in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 97531]))
            start = int(rng.integers(6, 24)); duration = int(rng.integers(4, 9))
            random_radio_gap = rng.random() < .25
            radio_gap = condition in ('radio_gap', 'joint_gap', 'stress') or random_radio_gap
            if radio_gap:
                self.lock_plan[start:start+duration, lane] = False
            for source in WIDTHS:
                delay = rng.choice(settings['source_delay_s'], 211).astype(float)
                drop = rng.random(211) < settings['packet_drop_fraction']*(2 if condition == 'stress' else 1)
                if condition == 'stress':
                    delay += rng.choice([0, 0, 1], 211)
                if condition in ('referee_gap', 'joint_gap') and source in ('self', 'structures', 'control'):
                    drop[start:start+duration] = True
                delay[drop] = np.inf
                delay[0] = 0
                self.delays[source][:, lane] = delay

    def issue(self, tick, values):
        if tick != self.last_issue+1:
            raise ValueError('Each causal source tick must be issued exactly once')
        for source, width in WIDTHS.items():
            value = np.asarray(values[source], float)
            if value.shape != (self.n, width) or not np.isfinite(value).all():
                raise ValueError('Invalid source payload '+source)
            self.values[source][tick] = value
            self.arrival[source][tick] = tick*2+self.delays[source][tick]
        self.last_issue = tick

    def receive(self, now):
        tick = min(int(now//2), 210)
        lock = self.lock_plan[tick]
        transition = lock != self.locked
        self.epoch[transition & lock] = now
        for source in WIRELESS:
            self.last[source][transition] = -1
        self.locked = lock.copy()
        times = np.arange(self.last_issue+1)[:, None]*2
        result = {}
        for source in WIDTHS:
            arrival = self.arrival[source][:self.last_issue+1]
            due = (arrival <= now) & ~self.seen[source][:self.last_issue+1]
            self.seen[source][:self.last_issue+1] |= due
            timely = arrival-times <= self.ttl[source]
            epoch_ok = np.ones_like(due) if source not in WIRELESS else lock[None] & (times >= self.epoch[None])
            self.rejected_stale += (due & ~timely).sum(0)
            self.rejected_epoch += (due & timely & ~epoch_ok).sum(0)
            newer = times > self.last[source][None]*2
            self.rejected_old += (due & timely & epoch_ok & ~newer).sum(0)
            accepted = due & timely & epoch_ok & newer
            latest = np.where(accepted, np.arange(self.last_issue+1)[:, None], -1).max(0)
            update = latest >= 0
            self.last[source][update] = latest[update]
            idx = np.maximum(0, self.last[source]); row = np.arange(self.n)
            age = np.where(self.last[source] >= 0, now-self.last[source]*2, 10.)
            valid = (self.last[source] >= 0) & (age <= self.ttl[source])
            if source in WIRELESS:
                valid &= lock
            result[source] = dict(value=self.values[source][idx, row].copy(), valid=valid,
                                  age=age, sequence=self.last[source].copy(), updated=update)
        return result


class SignalPolicy(PressurePolicy):
    def __init__(self):
        super().__init__()
        self.features.candidate = nn.Sequential(nn.Linear(CAND_DIM, 32), nn.Tanh())
        self.features.global_state = nn.Sequential(nn.Linear(STATE_DIM+64, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh())

    def load_pressure(self, old):
        current = self.state_dict()
        for key, value in old.items():
            if current[key].shape == value.shape:
                current[key] = value.clone()
            elif key == 'features.candidate.0.weight':
                current[key].zero_(); current[key][:, :27] = value
            elif key == 'features.global_state.0.weight':
                current[key].zero_(); current[key][:, :34] = value[:, :34]
                current[key][:, STATE_DIM:] = value[:, 34:]
            else:
                raise ValueError('Unrecognized pressure warmstart tensor')
        self.load_state_dict(current)


class SignalEnv(PressureEnv):
    def __init__(self, seeds, travel, course, settings, *, condition='mixed', preference=.85):
        super().__init__(seeds, travel, course, settings, condition=condition, preference=preference)
        self.queues = ReceiptQueues(seeds, settings, condition)
        self.own_buffs = np.zeros((211, self.n, 5))
        self.enemy_buffs = np.zeros((211, self.n, 4, 5))
        self.radar_status = np.zeros((211, self.n, 3))
        for lane, seed in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 97537]))
            until = 0
            for tick in range(211):
                if tick >= until:
                    own = np.array([0, rng.choice([50, 100, 200]), rng.choice([0, 25, 50]),
                                    rng.choice([0, 15, 25, 40, 100], p=[.3, .2, .25, .2, .05]), rng.choice([100, 150, 200])])
                    enemy = np.array([[0, 50, rng.choice([0, 25, 50]), rng.choice([0, 15, 20, 30, 40]),
                                       rng.choice([100, 150, 200])] for _ in range(4)])
                    status = np.array([rng.integers(0, 3), rng.integers(0, 2), rng.integers(1, 4)])
                    until = tick+int(rng.choice(settings['buff_dwell_ticks']))
                self.own_buffs[tick, lane] = own
                self.enemy_buffs[tick, lane] = enemy
                self.radar_status[tick, lane] = status
        self.guard_sequence = np.full(self.n, -1)
        self.signal_cancel = np.zeros(self.n, int)
        self.buff_changes = np.zeros(self.n, int)
        self._old_buff_sequence = np.full(self.n, -1)
        self._issue(0)
        self._sync()

    def _issue(self, tick):
        enemy_xy = self.agents.weights[:, 3:]@np.asarray(self.settings['stations']['xy'])
        risk, cover = self.agents.fields()
        nav = self.root.copy()*(1+self.eta_jitter[tick])
        nav[:, 0] = 0
        self.queues.issue(tick, dict(self=self.hp[:, None],
            structures=np.c_[self.outpost, self.base, self.home, self.own_outpost],
            control=np.c_[self.control_own, self.control_enemy],
            navigation=np.c_[nav, self.blocked[tick]], own_buff=self.own_buffs[tick],
            radar_status=self.radar_status[tick], positions=enemy_xy.reshape(self.n, 8),
            enemy_buffs=self.enemy_buffs[tick].reshape(self.n, 20), local_risk=np.clip(risk+self.risk_noise[tick], 0, 1),
            team=np.c_[self.requests[tick], cover]))

    def _sync(self):
        old_hp = getattr(self, '_last_received_hp', self.cached_hp).copy()
        previous_valid = getattr(self, '_last_received_hp_valid', np.ones(self.n, bool)).copy()
        previous_buff = None if not hasattr(self, 'signals') else self.signals['own_buff'].copy()
        rec = self.queues.receive(self.t)
        self.receipts = rec
        self.cached_hp = rec['self']['value'][:, 0].copy()
        self.cached_out, self.cached_base, self.cached_home, self.cached_own_outpost = rec['structures']['value'].T.copy()
        self.cached_control_own, self.cached_control_enemy = rec['control']['value'].T.copy()
        self.age = np.stack([rec[k]['age'] for k in REQUIRED], -1).max(1)
        self.hp_drop = np.where(rec['self']['updated'] & rec['self']['valid'] & previous_valid,
                                np.maximum(0, old_hp-self.cached_hp), 0)
        self._last_received_hp = self.cached_hp.copy()
        self._last_received_hp_valid = rec['self']['valid'].copy()
        self.public_last_hit = np.where(self.hp_drop > 0, self.t, self.public_last_hit)
        self.cached_risk = rec['local_risk']['value'].copy()
        self.cue_valid = np.broadcast_to(rec['local_risk']['valid'][:, None], (self.n, 9)).copy()
        self.cue_age = np.broadcast_to(rec['local_risk']['age'][:, None], (self.n, 9)).copy()
        self.cached_req = rec['team']['value'][:, 0].astype(bool) & rec['team']['valid']
        self.cached_cover = rec['team']['value'][:, 1:].copy()
        self.ally_valid = np.broadcast_to(rec['team']['valid'][:, None], (self.n, 9)).copy()
        self.ally_age = np.broadcast_to(rec['team']['age'][:, None], (self.n, 9)).copy()
        self.cached_block = rec['navigation']['value'][:, 9:].astype(bool)
        self.cached_open = self.cached_out <= 0
        def v(source): return rec[source]['value']
        def ok(source): return rec[source]['valid']
        def age(source): return rec[source]['age']
        self.signals = dict(own_buff=v('own_buff'), own_buff_valid=ok('own_buff'), own_buff_age_s=age('own_buff'),
            radar_status=v('radar_status'), status_valid=ok('radar_status'), status_age_s=age('radar_status'),
            radio_locked=self.queues.locked.copy(), enemy_xy=v('positions').reshape(self.n, 4, 2),
            position_valid=ok('positions'), position_age_s=age('positions'),
            enemy_buffs=v('enemy_buffs').reshape(self.n, 4, 5), enemy_buff_valid=ok('enemy_buffs'),
            enemy_buff_age_s=age('enemy_buffs'), required_age_s=np.stack([age(k) for k in REQUIRED], -1),
            required_valid=np.stack([ok(k) for k in REQUIRED], -1))
        if previous_buff is not None:
            self.buff_changes += ok('own_buff') & (previous_buff != v('own_buff')).any(1) & ~self.done

    def observe(self):
        # Fresh local route failures can cancel even when referee telemetry is old.
        nav = self.receipts['navigation']
        patch = cancel_unavailable(self.target, self.pending, self.remaining, self.cached_block,
            now_s=self.t, sampled_at_s=np.maximum(0, self.t-nav['age']), source_valid=nav['valid'],
            expected_map_sha256=self.geometry['mesh_sha256'], report_map_sha256=self.geometry['mesh_sha256'],
            report_sequence=nav['sequence'], last_sequence=self.guard_sequence, ttl_s=2)
        self.guard_sequence = patch['last_sequence']
        cleared = patch['clear_active']
        self.target, self.pending, self.remaining = patch['active'], patch['pending'], patch['remaining']
        self.pending_due[patch['clear_pending']] = -1
        self.signal_cancel += cleared
        own = self.signals['own_buff']; known = self.signals['own_buff_valid']
        allowed = known & ((100-own[:, 2]+own[:, 3])/100 <= self.settings['max_incoming_multiplier'])
        if not self.settings['buff_unknown_blocks_pressure']:
            allowed |= ~known
        forbidden = ~allowed
        cancel = forbidden & np.isin(self.target, [1, 2, 3, 8])
        pending = forbidden & np.isin(self.pending, [1, 2, 3, 8])
        self.target[cancel] = 0; self.remaining[cancel] = 0
        self.pending[pending] = 0; self.pending_due[pending] = -1
        self.signal_cancel += cancel
        PressureEnv.observe(self)
        # Recovery admission must not be intersected away by a cached ordinary
        # decision-clock mask when a new health event arrives at the same tick.
        recovery = self.latch & ~self.done & (self.hp > 0) & ~self.cached_block[:, 7]
        self.raw_observation['mask'][recovery] = False
        self.raw_observation['mask'][recovery, 7] = True
        self.raw_observation['signals'] = self.signals
        self.raw_observation['eta_s'] = nav['value'][:, :9].copy()
        self.last_observation = encode_signals(self.raw_observation, self.geometry,
            np.asarray(self.settings['stations']['xy'])[:9], ttl_s=2,
            max_incoming_multiplier=self.settings['max_incoming_multiplier'],
            buff_unknown_blocks_pressure=self.settings['buff_unknown_blocks_pressure']).tensors()
        return self.last_observation

    def teacher(self):
        s, c, mask = self.observe(); eta = c[:, :, 9]*40
        own = self.signals['own_buff']; known = self.signals['own_buff_valid']
        incoming = np.where(known, (100-own[:, 2]+own[:, 3])/100, 1.)
        attack = np.where(known, own[:, 4]/100, 1.)
        radio = c[:, :, 29] > .5
        risk = np.where(radio, np.maximum(c[:, :, 10], .03+.72*c[:, :, 27]), c[:, :, 10])
        enemy_attack = np.where((c[:, :, 31] > .5) & radio, c[:, :, 28]*2, 1.)
        exposure = risk*incoming[:, None]*enemy_attack
        cover = c[:, :, 23]*c[:, :, 24]
        score = np.full((self.n, 9), -1000.); score[:, 0] = -.2
        score[:, 1:4] = 5-.10*eta[:, 1:4]-2*exposure[:, 1:4]+.5*cover[:, 1:4]
        score[:, 7] = 100; post = self.cached_out <= 0
        urgency = np.minimum(self.received_home_loss/200, 2)+(self.cached_home < 3000)*1.5
        score[:, 8] = np.where(post, 3.3+self.attack_preference-.05*eta[:, 8]-1.5*exposure[:, 8]+.3*cover[:, 8]+.3*(attack-1), -1000)
        score[:, 5] = np.where(post & self.cached_req, 2.6+.6*(1-self.attack_preference)+urgency-.05*eta[:, 5]-.4*exposure[:, 5], -1000)
        score[:, 6] = np.where((self.cached_home < 3500) & self.cached_req, 3+urgency-.05*eta[:, 6], -2)
        score[:, 4] = .8+.5*(1-self.attack_preference)-.04*eta[:, 4]-.5*exposure[:, 4]
        score += .25*(self.target[:, None] == np.arange(9))
        task = np.where(mask, score, -1e8).argmax(1)
        spin = (self.hp_drop > 0) | (self.spin & ((self.t-self.public_last_hit < 4) | (self.cached_risk[self.ids, self.target] > .5)))
        return task, spin.astype(int)

    def step(self, task, posture):
        if self.t >= 420:
            return np.zeros(self.n), np.zeros(self.n, bool)
        if self.last_observation is None:
            self.observe()
        oldutility = self.observed_utility(); oldreturn = self.selector_return.copy()
        old_received = (self.cached_out.copy(), self.cached_base.copy(), self.cached_home.copy())
        old_out, old_base, old_home, old_ownout, old_hp = (x.copy() for x in (self.outpost, self.base, self.home, self.own_outpost, self.hp))
        old_control, old_enemy_control = self.control_own.copy(), self.control_enemy.copy()
        oldtarget = self.target.copy(); live = ~self.done; was_done = self.done.copy()
        idx = min(self.t//2, 210); nxt = min(idx+1, 210)
        self.agents.advance(nxt, self.outpost, self.own_outpost, self.target, live)
        risk, _ = self.agents.fields(); self.risk[nxt] = risk
        red_mid = self.agents.presence[:, :3].sum(1)[:, [4, 5, 12, 13]].sum(1)
        blue_mid = self.agents.presence[:, 3:].sum(1)[:, [4, 5, 12, 13]].sum(1)
        trigger = ((risk[:, 5] > .22) & (red_mid > .2)) | ((self.agents.station_power(1, [6]) > 0) & (self.own_outpost <= 0))
        expired = (self.request_until >= 0) & (self.t+2 >= self.request_until)
        self.request_cooldown = np.where(expired, self.t+10, self.request_cooldown)
        self.request_until = np.where(expired, -1, self.request_until)
        start = trigger & (self.request_until < 0) & (self.t+2 >= self.request_cooldown) & live
        self.request_until[start] = self.t+18; self.req_issued += start
        self.requests[nxt] = (self.request_until >= self.t+2) & live
        rate, home_rate, damage = self.rate.copy(), self.home_rate.copy(), self.damage_rate.copy()
        self.rate[:] = 0; self.home_rate[:] = 0; self.damage_rate[:] = 0
        try:
            SelectorEnv.step(self, task, posture)
        finally:
            self.rate, self.home_rate, self.damage_rate = rate, home_rate, damage
        arrived = (self.remaining <= 0) & (self.target > 0) & live & (self.hp > 0)
        front = np.isin(self.target, [1, 2, 3]); attack = self.target == 8
        actual = self.risk[idx, self.ids, self.target]
        own = self.own_buffs[idx]
        incoming = (100-own[:, 2]+own[:, 3])/100
        # Same station kernel as the observation feature, but on simulated current
        # entity state. It is never copied directly into received actor features.
        positions = (self.agents.weights[:, 3:]@np.asarray(self.settings['stations']['xy']))
        _, enemy_attack = radar_features(dict(enemy_xy=positions, enemy_buffs=self.enemy_buffs[idx]),
                                         np.asarray(self.settings['stations']['xy'])[:9])
        loss = 2*damage*actual*incoming*enemy_attack[self.ids, self.target]*np.where(self.spin, .5, 1)*np.where(arrived, 1, .2)*live*(front | attack)
        self.hp = np.maximum(0, self.hp-loss); self.last_hit = np.where(loss > 0, self.t, self.last_hit)
        effect = arrived & (self.hp > 0)
        output = 2*rate*(own[:, 4]/100)*(1-.65*actual)*np.where(self.spin, .8, 1)
        ego_out = np.minimum(old_out, output*effect*front)
        ego_base = output*effect*attack*(old_out <= 0)
        ally_out = 2*self.agents.station_power(0, [1, 2, 3])*live
        enemy_out = 2*self.agents.station_power(1, [9, 10, 11])*live
        support = effect & (self.target == 5) & self.requests[idx]
        enemy_out *= np.where(support, .6, 1)
        self.outpost = np.maximum(0, old_out-ego_out-ally_out)
        self.own_outpost = np.maximum(0, old_ownout-enemy_out)
        ally_base = 2*self.agents.station_power(0, [8])*(old_out <= 0)*live
        home_loss = 2*self.agents.station_power(1, [6])*(old_ownout <= 0)*live
        home_loss *= np.where(effect & (self.target == 6), .18, np.where(support, .55, 1))
        self.base = np.maximum(0, old_base-ego_base-ally_base); self.home = np.maximum(0, old_home-home_loss)
        self.sentry_out_effect += (old_out-self.outpost)*ego_out/np.maximum(ego_out+ally_out, 1e-6)
        self.sentry_base_effect += (old_base-self.base)*ego_base/np.maximum(ego_base+ally_base, 1e-6)
        self.out_at[(old_out > 0) & (self.outpost <= 0)] = self.t
        self.own_out_at[(old_ownout > 0) & (self.own_outpost <= 0)] = self.t
        self.forward_seconds += 2*effect*(front | attack)
        self.front_arrival[effect & front & (self.front_arrival < 0)] = self.t
        self.pressure_replans += self.last_changed & np.isin(self.target, [1, 2, 3, 8]) & (oldtarget > 0)
        own_mid = np.clip(red_mid/2+effect*np.isin(self.target, [4, 5]), 0, 1)
        enemy_mid = np.clip(blue_mid/2, 0, 1)
        self.control_own = old_control+2*np.maximum(0, own_mid-.5*enemy_mid)*live
        self.control_enemy = old_enemy_control+2*np.maximum(0, enemy_mid-.5*own_mid)*live
        for style in range(4):
            self.style_exposure[:, style] += ((self.agents.last_style == style) & live[:, None]).sum(1)
        newly = live & ((self.base <= 0) | (self.home <= 0) | (self.t >= 420))
        self.done = was_done | newly; self.ended[newly] = self.t
        self.pending[self.done] = 0; self.pending_due[self.done] = -1
        self._issue(nxt); self._sync()
        self.received_home_loss = np.maximum(0, old_received[2]-self.cached_home)
        self.received_enemy_loss = np.maximum(0, old_received[1]-self.cached_base)
        r = self.settings['reward']
        won = (self.base <= 0) & (self.home > 0); lost = (self.home <= 0) & (self.base > 0)
        reward = self.observed_utility()-oldutility+r['outpost_progress']*(old_received[0]-self.cached_out)/1000
        reward += newly*(r['terminal']*(won.astype(float)-lost)+r['early_terminal']*won*(420-self.t)/420)
        progress = np.maximum(0, old_received[0]-self.cached_out)/1000+np.maximum(0, old_received[1]-self.cached_base)/10000
        reward += self.settings['pressure_progress_reward']*self.attack_preference*progress
        reward -= self.settings['self_death_penalty']*((old_hp > 0) & (self.hp <= 0))
        reward -= r['switch']*self.last_changed; reward *= live
        self.selector_return = oldreturn+reward
        return reward, newly

    def results(self):
        result = super().results()
        result.update(buff_observed_changes=self.buff_changes, bt_signal_cancellations=self.signal_cancel,
                      old_packets_rejected=self.queues.rejected_old, epoch_packets_rejected=self.queues.rejected_epoch,
                      stale_packets_rejected=self.queues.rejected_stale)
        return result
