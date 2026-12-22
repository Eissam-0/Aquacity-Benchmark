"""Hours above the hazard depth for every flood event of a realisation.

An hour counts for an event when the deepest scored cell is above 0.15 m in that hour.
Stage D draws these counts in Figure 3 (a). Each event window is padded by 72 hours,
so the windows of two close events can share clock hours; the distinct total counts
each of those hours once.

    python flood_hours.py       realisation 0, from data/
    python flood_hours.py 3     realisation 3, from data_r3/

The counts are saved to event_flood_hours.npy beside the event table, and the totals
to flood_hours.json.
"""
import json, os, sys
import numpy as np
import pandas as pd

HAZARD_M = 0.15  # hazard depth (m), the same threshold stage A uses to keep an event


def hours_above(depths, score, hazard=HAZARD_M):
    """For each hour of one event, True when the deepest scored cell is above the hazard depth."""
    peak = np.max(depths, axis=(1, 2), where=score[None], initial=0.0)  # deepest scored cell, every hour
    # the event files keep depths as float16, where 0.15 m is stored as 0.15002 m;
    # comparing in float64 counts that value as above 0.15, as the paper does
    return peak.astype(np.float64) > hazard


def count(data_dir):
    """Hours above the hazard depth for every event, and the totals over the record."""
    score = np.load(os.path.join(data_dir, "score_mask.npy"))         # cells that are scored
    events = pd.read_csv(os.path.join(data_dir, "flood_events.csv"))  # one row per event
    with open(os.path.join(data_dir, "stage_a_stats.json")) as f:
        record_hours = int(json.load(f)["n_hours"])                    # length of the record (h)
    per_event, clock_hours = [], set()
    for _, ev in events.iterrows():
        depths = np.load(os.path.join(data_dir, "events", ev["file"]))["depths"]  # depth maps, hour by hour
        wet = hours_above(depths, score)
        per_event.append(int(wet.sum()))
        # clock time of each hour of the window, so hours shared by two events count once
        times = pd.date_range(ev["start_time"], periods=len(wet), freq="h")
        clock_hours.update(times[wet])
    totals = {"events": len(per_event),
              "summed_hours": int(sum(per_event)),        # over events, shared hours counted twice
              "distinct_hours": len(clock_hours),          # each clock hour once
              "record_hours": record_hours,
              "distinct_share_pct": round(100.0 * len(clock_hours) / record_hours, 3)}
    return np.array(per_event, dtype=np.int64), totals


def save(data_dir, per_event, totals):
    np.save(os.path.join(data_dir, "event_flood_hours.npy"), per_event)
    with open(os.path.join(data_dir, "flood_hours.json"), "w") as f:
        json.dump(totals, f, indent=2)


def load_or_count(data_dir):
    """Hours per event from event_flood_hours.npy; counted and saved first if the file is missing."""
    path = os.path.join(data_dir, "event_flood_hours.npy")
    if not os.path.exists(path):
        save(data_dir, *count(data_dir))
    return np.load(path)


if __name__ == "__main__":
    real = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # realisation number, 0 by default
    here = os.path.dirname(os.path.abspath(__file__))   # run/ folder
    data_dir = os.path.join(here, "data" if real == 0 else f"data_r{real}")
    per_event, totals = count(data_dir)
    save(data_dir, per_event, totals)
    print(f"realisation {real}: {totals['events']} events")
    print(f"  hours above {HAZARD_M} m per event: min {per_event.min()}, "
          f"median {np.median(per_event):g}, max {per_event.max()}")
    print(f"  summed over events: {totals['summed_hours']:,} h")
    print(f"  distinct: {totals['distinct_hours']:,} h, {totals['distinct_share_pct']:.2f}% "
          f"of the {totals['record_hours']:,} h record")
