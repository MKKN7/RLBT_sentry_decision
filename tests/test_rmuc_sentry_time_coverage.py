from scripts.audit_rmuc_sentry_time_coverage import continuity


def test_interior_gap_is_separate_from_archive_edges_duplicates_and_invalid_times():
    result = continuity([(1, 7), (2, 7), (2, 7), (4, 7), (4.5, 7), (7, None)], duration=6)

    assert result == dict(rows=6, distinct_robots=1, missing_robot_ids=1,
                          non_grid_or_outside_round_rows=2, duplicate_second_rows=1,
                          missing_interior_seconds=1, first_observed_s=1,
                          seconds_from_last_observation_to_round_end=2)


def test_unobserved_stream_has_no_gap_estimate():
    absent = continuity([], duration=6)

    assert absent["rows"] == 0
    assert absent["missing_interior_seconds"] is None
    assert absent["first_observed_s"] is None
    assert absent["seconds_from_last_observation_to_round_end"] is None
