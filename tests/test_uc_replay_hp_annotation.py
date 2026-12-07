from scripts.annotate_uc_replay_hp import label_frames


def sample(at, hp):
    # These unrelated fields deliberately claim a hit and a different HP.
    return dict(t=at, public_hp=hp, health=1, hit=True, spin=True)


def test_only_a_visible_hp_drop_can_mark_spin():
    frames = [sample(t, hp) for t, hp in enumerate((400, 390, 390, 396, 392, 0, 390, 385))]

    assert [row["decision_label"] for row in label_frames(frames)] == [
        "baseline", "spin", "unchanged_or_healed", "unchanged_or_healed",
        "spin", "zero_hp", "baseline", "terminal"]


def test_missing_hp_breaks_the_pair_and_does_not_backfill_loss():
    frames = [sample(t, hp) for t, hp in enumerate((400, 385, 370, 370, 360, 355))]
    modified = label_frames(frames, missing_window=(1, 2))

    assert [row["decision_label"] for row in modified] == [
        "baseline", "unknown", "baseline", "unchanged_or_healed", "spin", "terminal"]
