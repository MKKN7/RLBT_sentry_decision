"""Warm-start continuation and rotating perimeter-screen task curriculum.

No physical aiming, locking, weapons, motor or spin interface is present.
The defender screen is a declared synthetic station/ETA stress curriculum.
"""
import numpy as np

from rl_bt.uc_adaptive_observation import ReceivedRiskHistory, encode_adaptive
from rl_bt.uc_pressure_learning import StyleAgents
from rl_bt.uc_signal_learning import SignalEnv


class ScreeningAgents(StyleAgents):
    def __init__(self, seeds, stations, settings, condition):
        super().__init__(seeds, stations, settings, condition)
        self.screen = np.zeros((211, self.n, 2), int)
        self.screen_enabled = np.zeros(self.n, bool)
        distance = np.linalg.norm(self.xy[:, None]-self.xy[None, :], axis=-1)
        # A narrow synthetic station burden supplies distinct nearby options;
        # the old broad 4.2m kernel barely distinguishes these three points.
        # This is explicitly not a measured firing/visibility field.
        self.screen_kernel = np.maximum(0, 1-distance/settings['screen_local_radius_m'])
        for lane, seed in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 98143]))
            self.screen_enabled[lane] = condition in ('perimeter_shift', 'opponent_guard', 'stress')
            self.screen_enabled[lane] |= condition == 'mixed' and rng.random() < .35
            until, node = 0, np.array([1, 3])
            for tick in range(211):
                if tick >= until:
                    node = rng.choice([1, 2, 3], 2, replace=False)
                    until = tick+int(rng.choice(settings['screen_dwell_ticks']))
                self.screen[tick, lane] = node

    def advance(self, tick, enemy_outpost, own_outpost, ego_target, live):
        tick = min(tick, 210)
        saved = self.noise[tick].copy()
        protected = (enemy_outpost > 0) & self.screen_enabled & live
        for actor in range(2):
            self.noise[tick, np.arange(self.n), actor+3, self.screen[tick, :, actor]] += 6*protected
        try:
            super().advance(tick, enemy_outpost, own_outpost, ego_target, live)
        finally:
            self.noise[tick] = saved

    def fields(self):
        risk, cover = super().fields()
        local = np.einsum('nak,kj->naj', self.weights[:, 3:5], self.screen_kernel).sum(1)[:, :9]
        risk[:, 1:4] = np.clip(risk[:, 1:4]+.65*local[:, 1:4]*self.screen_enabled[:, None], 0, .98)
        return risk, cover


class AdaptiveEnv(SignalEnv):
    def __init__(self, seeds, travel, course, settings, *, condition='mixed', preference=.85):
        self.risk_history = ReceivedRiskHistory(len(seeds))
        super().__init__(seeds, travel, course, settings, condition=condition, preference=preference)
        self.agents = ScreeningAgents(seeds, settings['stations'], settings, condition)
        self.agents.advance(0, self.outpost, self.own_outpost, self.target, ~self.done)

    def _issue(self, tick):
        # Frozen SignalEnv arrays store internal effective attack percentages.
        # The simulated wire now carries official BONUS values, including zero.
        super()._issue(tick)
        self.queues.values['own_buff'][tick, :, 4] -= 100
        self.queues.values['enemy_buffs'][tick, :, [4, 9, 14, 19]] -= 100

    def _sync(self):
        super()._sync()
        receipt = self.receipts['local_risk']
        valid = np.broadcast_to(receipt['valid'][:, None], (self.n, 9))
        sampled = np.broadcast_to((self.t-receipt['age'])[:, None], (self.n, 9))
        self.risk_trend = self.risk_history.update(self.cached_risk, valid, sampled, self.t)

    def observe(self):
        super().observe()
        self.last_observation = encode_adaptive(self.raw_observation, self.geometry,
            np.asarray(self.settings['stations']['xy'])[:9], ttl_s=2,
            max_incoming_multiplier=self.settings['max_incoming_multiplier'],
            buff_unknown_blocks_pressure=self.settings['buff_unknown_blocks_pressure']).tensors()
        return self.last_observation

    def teacher(self):
        _, c, mask = self.observe()
        eta = c[:, :, 9]*40
        own, known = self.signals['own_buff'], self.signals['own_buff_valid']
        incoming = np.where(known, (100-own[:, 2]+own[:, 3])/100, 1.)
        attack = np.where(known, 1+own[:, 4]/100, 1.)
        radio = c[:, :, 29] > .5
        risk = np.where(radio, np.maximum(c[:, :, 10], .03+.72*c[:, :, 27]), c[:, :, 10])
        enemy_attack = np.where((c[:, :, 31] > .5) & radio, c[:, :, 28]*2, 1.)
        exposure = risk*incoming[:, None]*enemy_attack
        cover = c[:, :, 23]*c[:, :, 24]
        score = np.full((self.n, 9), -1000.)
        score[:, 0] = -.2
        score[:, 1:4] = 5-.10*eta[:, 1:4]-2*exposure[:, 1:4]+.5*cover[:, 1:4]
        score[:, 7] = 100
        post = self.cached_out <= 0
        urgency = np.minimum(self.received_home_loss/200, 2)+(self.cached_home < 3000)*1.5
        score[:, 8] = np.where(post, 3.3+self.attack_preference-.05*eta[:, 8]-1.5*exposure[:, 8]
                               +.3*cover[:, 8]+.3*(attack-1), -1000)
        score[:, 5] = np.where(post & self.cached_req, 2.6+.6*(1-self.attack_preference)+urgency
                               -.05*eta[:, 5]-.4*exposure[:, 5], -1000)
        score[:, 6] = np.where((self.cached_home < 3500) & self.cached_req, 3+urgency-.05*eta[:, 6], -2)
        score[:, 4] = .8+.5*(1-self.attack_preference)-.04*eta[:, 4]-.5*exposure[:, 4]
        score += .25*(self.target[:, None] == np.arange(9))
        task = np.where(mask, score, -1e8).argmax(1)
        spin = (self.hp_drop > 0) | (self.spin & ((self.t-self.public_last_hit < 4)
                                  | (self.cached_risk[self.ids, self.target] > .5)))
        return task, spin.astype(int)
