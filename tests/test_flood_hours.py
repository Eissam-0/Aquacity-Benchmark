"""Checks on how run/flood_hours.py counts the hours above the hazard depth."""
import json

import numpy as np
import pandas as pd
from flood_hours import count, hours_above, load_or_count


def test_only_scored_cells_count():
    score = np.zeros((3, 3), bool)
    score[1, 1] = True                    # one scored cell in the middle
    depths = np.zeros((4, 3, 3), np.float16)
    depths[0, 0, 0] = 2.0                 # deep, but outside the scored area
    depths[1, 1, 1] = 0.2                 # above 0.15 m on the scored cell
    depths[2, 1, 1] = 0.1                 # below it
    assert hours_above(depths, score).tolist() == [False, True, False, False]


def test_depth_stored_as_float16_at_the_threshold_counts():
    score = np.ones((2, 2), bool)
    depths = np.full((1, 2, 2), 0.15, np.float16)  # kept as 0.15002 m in float16
    assert hours_above(depths, score).tolist() == [True]


def make_realisation(folder):
    """Two events whose windows share two clock hours, in the file layout of stage A."""
    (folder / "events").mkdir()
    np.save(folder / "score_mask.npy", np.ones((2, 2), bool))
    rows = []
    for k, (start, wet) in enumerate([("2000-01-01 00:00", [0, 1, 1, 1]),
                                      ("2000-01-01 02:00", [1, 1, 0, 1])]):
        depths = np.zeros((len(wet), 2, 2), np.float16)
        depths[np.array(wet, bool)] = 0.5
        name = "event_%04d.npz" % k
        np.savez_compressed(folder / "events" / name, depths=depths)
        rows.append({"event_id": k, "start_time": start, "file": name})
    pd.DataFrame(rows).to_csv(folder / "flood_events.csv", index=False)
    (folder / "stage_a_stats.json").write_text(json.dumps({"n_hours": 100}))


def test_shared_hours_are_counted_once(tmp_path):
    make_realisation(tmp_path)
    per_event, totals = count(tmp_path)
    assert per_event.tolist() == [3, 3]
    assert totals["summed_hours"] == 6
    # first event wet at 01:00, 02:00, 03:00; second at 02:00, 03:00, 05:00
    assert totals["distinct_hours"] == 4
    assert totals["distinct_share_pct"] == 4.0


def test_counts_are_saved_and_read_back(tmp_path):
    make_realisation(tmp_path)
    assert load_or_count(tmp_path).tolist() == [3, 3]
    assert (tmp_path / "event_flood_hours.npy").exists()
    assert json.loads((tmp_path / "flood_hours.json").read_text())["distinct_hours"] == 4
