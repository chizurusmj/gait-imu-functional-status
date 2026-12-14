"""The analysed participants.

participants.csv lists the analysed participants, one row each:

    id             participant identifier (also the name of the recording folder)
    abnormal       1 = at least one functional test not passed, 0 = healthy control
    fall_injury    1 = fall or injury reported for the previous year, 0 = none
    age, female    covariates (female: 1 = woman, 0 = man)
    height_cm, weight_kg
    cs30, tug_s, failed_tests   optional; used only for the participant table and figure 2
                   (failed_tests: tests not passed joined by "+", e.g. "TUG+Balance")

Participants are kept in the order of their identifiers (sorted as text), which fixes the
cross-validation folds.
"""
import pandas as pd

from . import config as cfg


def load_cohort():
    cohort = pd.read_csv(cfg.PARTICIPANTS_CSV, dtype={"id": str})
    return cohort.sort_values("id").reset_index(drop=True)
