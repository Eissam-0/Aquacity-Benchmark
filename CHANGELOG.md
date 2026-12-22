# Changes

## 1.1.0, 22 December 2026

* `run/flood_hours.py` counts the hours above 0.15 m for every event. Figure 3 (a) used to read
  `event_flood_hours.npy`, which no script in the repository wrote, so a run from scratch
  stopped at that figure. Stage D now counts the hours itself when the file is missing, and
  the command prints the totals given in the paper: 5,611 hours summed over the events and
  5,125 distinct hours.
* The WCA2D solver moved from `run/stage_a_generate.py` to `run/wca2d.py` with its code
  unchanged, so it can be tested on its own. It gives the same numbers bit for bit.
* Ten tests in `tests/`, which GitHub runs after every push.
* `run/check_xgb_repeatability.py` works from any folder.
* The README explains the tests, the flood hour counts and one more command for a run from
  scratch.
* More comments in the code.

## 1.0.0, 22 December 2026

First public version, with the code used for the paper.
