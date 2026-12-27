"""Load and clean the NHIS mental-health analysis sample."""

import numpy as np
import pandas as pd

from config import (
    DATA_FILE,
    FEATURES,
    K6_VARIABLES,
    SOURCE_COLUMNS,
)


INVALID_RESPONSE_CODES = {7: np.nan, 8: np.nan, 9: np.nan}


def _recode_favorable_direction(data):
    """Make higher response values represent more favorable outcomes.

    Mappings follow the response descriptions in the 2024 NHIS adult codebook.
    Frequency variables already progress from more frequent symptoms to
    never, so ANXFREQ, DEPFREQ, and LONELY retain their original valid codes.
    """

    # 1 = very satisfied, 4 = very dissatisfied.
    data["LSATIS4"] = data["LSATIS4"].map({1: 4, 2: 3, 3: 2, 4: 1})

    # Anxiety/depression intensity codes: 1 = a little, 2 = a lot,
    # 3 = between. Code 0 is assigned below when frequency is never.
    intensity_order = {0: 1, 1: 2, 2: 3, 3: 4}
    data["ANXLEVEL"] = data["ANXLEVEL"].map(intensity_order)
    data["DEPLEVEL"] = data["DEPLEVEL"].map(intensity_order)

    # K6 items: 1 = all of the time, 5 = none of the time.
    for column in K6_VARIABLES:
        data[column] = data[column].map({1: 5, 2: 4, 3: 3, 4: 2, 5: 1})

    # 1 = always get support, 5 = never get support.
    data["SUPPORT"] = data["SUPPORT"].map({1: 5, 2: 4, 3: 3, 4: 2, 5: 1})
    return data


def load_analysis_data():
    """Return the cleaned dataframe, feature matrix, and sleep target."""

    data = pd.read_csv(DATA_FILE, usecols=SOURCE_COLUMNS)
    data = data.rename(columns=lambda column: column.removesuffix("_A"))

    data = data[data["AGEP"].between(18, 65)].copy()
    data = data[data["SLPHOURS"].between(1, 24)].copy()

    # NHIS codes 7, 8, and 9 represent "Refused", "Not Ascertained", "Don't Know"
    columns_with_invalid_codes = [
        "LSATIS4",
        "ANXFREQ",
        "DEPFREQ",
        "SUPPORT",
        "LONELY",
    ]
    for column in columns_with_invalid_codes:
        data[column] = data[column].replace(INVALID_RESPONSE_CODES)

    # A missing level means no symptom when frequency is "never."
    data.loc[
        (data["DEPFREQ"] == 5) & data["DEPLEVEL"].isna(),
        "DEPLEVEL",
    ] = 0
    data["DEPLEVEL"] = data["DEPLEVEL"].replace(INVALID_RESPONSE_CODES)

    data.loc[
        (data["ANXFREQ"] == 5) & data["ANXLEVEL"].isna(),
        "ANXLEVEL",
    ] = 0
    data["ANXLEVEL"] = data["ANXLEVEL"].replace(INVALID_RESPONSE_CODES)

    # Preserve valid K6 codes 1-5; one-hot encoding only needs category labels.
    for column in K6_VARIABLES:
        data[column] = data[column].replace(INVALID_RESPONSE_CODES)

    data = _recode_favorable_direction(data)

    # Complete-case analysis avoids inventing mental-health responses.
    data = data.dropna(subset=FEATURES).reset_index(drop=True)
    features = data[FEATURES].copy()
    target = data["SLPHOURS"].copy()
    return data, features, target
