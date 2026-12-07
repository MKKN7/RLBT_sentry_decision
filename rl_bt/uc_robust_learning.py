"""Received-observation faults and objective-aligned UC task reward.

All movement, station effects and defender influence remain synthetic ETA
proxies. Rewards may use terminal simulator accounting; actor inputs may not.
"""
import numpy as np

from rl_bt.uc_adaptive_learning import AdaptiveEnv


def terminal_preference(values, settings):
    won = np.asarray(values['enemy_base_zero'], float)
    return (np.asarray(values['balanced_objective'], float)
            + settings['terminal_success_weight']*won
            + settings['terminal_early_weight']*won*(420-values['restricted_end_s'])/420)


class RobustEnv(AdaptiveEnv):
    def __init__(self, seeds, travel, course, settings, *, condition='mixed', preference=.85):
        self.position_error = np.zeros((211, len(seeds), 4, 2))
        self.eta_multiplier = np.ones((211, len(seeds), 9))
        super().__init__(seeds, travel, course, settings, condition=condition, preference=preference)
        self.aligned_reward_sum = np.zeros(self.n)
        self.reward_switch_cost = np.zeros(self.n)
        self.reward_death_cost = np.zeros(self.n)
        self.expired_intents = np.zeros(self.n, int)
        self.expired_intent_applies = np.zeros(self.n, int)
        for lane, seed in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 98837]))
            if condition == 'position_bias':
                bias = rng.uniform(-settings['position_bias_m'], settings['position_bias_m'], (1, 4, 2))
                self.position_error[:, lane] = bias+rng.normal(0, settings['position_noise_m'], (211, 4, 2))
            if condition in ('navigation_shift', 'combined_fault'):
                start = int(rng.integers(8, 18)); stop = start+int(rng.integers(5, 10))
                site = int(rng.integers(1, 4))
                self.blocked[start:stop, lane, site] = True
                self.eta_multiplier[start:stop+6, lane, 1:] *= settings['eta_burst_multiplier']
                self.intent_delay[start:stop, lane] = settings['execution_burst_delay_s']
            if condition in ('bursty_gap', 'combined_fault'):
                start = int(rng.integers(9, 20)); stop = start+settings['source_gap_ticks']
                for source in ('self', 'structures', 'control'):
                    self.queues.delays[source][start:stop, lane] = np.inf
                self.queues.lock_plan[start:stop, lane] = False
            if condition in ('delayed_receipts', 'combined_fault'):
                for source in ('own_buff', 'positions', 'enemy_buffs', 'team', 'local_risk'):
                    late = rng.random(211) < settings['late_fraction']
                    # Independent arrival time, not an invented fresh timestamp.
                    self.queues.delays[source][late, lane] = rng.choice([.5, 1.5, 2.5, 4.5], late.sum())
                    self.queues.delays[source][0, lane] = 0

    def _issue(self, tick):
        super()._issue(tick)
        positions = self.queues.values['positions'][tick].reshape(self.n, 4, 2)
        positions[:] = np.round((positions+self.position_error[tick])*100)/100
        self.queues.values['navigation'][tick, :, :9] *= self.eta_multiplier[tick]

    def step(self, task, posture):
        live = ~self.done; old_hp = self.hp.copy()
        before = self.observed_utility().copy()
        # BT validates freshness again at adoption, not only at inference.
        expired = (self.pending > 0) & (self.t-self.pending_issued > self.settings['intent_ttl_s'])
        self.expired_intents += expired & live
        self.pending[expired] = 0; self.pending_due[expired] = -1
        issue_time = self.t
        reward, newly = super().step(task, posture)
        self.expired_intent_applies += self.last_changed & (self.applied_issued >= 0) & (
            issue_time-self.applied_issued > self.settings['intent_ttl_s'])
        if not self.settings.get('objective_aligned', True):
            return reward, newly
        after = self.observed_utility()
        # Gamma=1 gives an exactly telescoping received potential. At terminal,
        # settle the last unreceived effects against the true simulated score.
        # This is a reward/target, never a truth field in the observation.
        objective = self.results()['balanced_objective']
        won = (self.base <= 0) & (self.home > 0)
        corrected = after-before+newly*(objective-after)
        corrected += newly*won*(self.settings['terminal_success_weight']
                      + self.settings['terminal_early_weight']*(420-self.t)/420)
        switch = self.settings['aligned_switch_cost']*self.last_changed*live
        death = self.settings['aligned_death_cost']*((old_hp > 0) & (self.hp <= 0))*live
        corrected = corrected*live-switch-death
        self.selector_return += corrected-reward
        self.aligned_reward_sum += corrected
        self.reward_switch_cost += switch
        self.reward_death_cost += death
        return corrected, newly

    def results(self):
        values = super().results()
        values.update(expired_intents=self.expired_intents, expired_intent_applies=self.expired_intent_applies)
        return values


def variant_settings(settings, variant):
    result = dict(settings)
    if variant not in ('aligned', 'legacy_return'):
        raise ValueError('Unknown reward experiment variant')
    result['objective_aligned'] = variant == 'aligned'
    result['gamma'] = 1. if variant == 'aligned' else .997
    return result
