"""The time-feature arms: which columns each arm removes or scrambles.

BeyondArena's preprocessing encodes each datetime column with skrub's ``DatetimeEncoder``. The columns
that come out, and the other columns that carry time, fall into three groups:

* original: the time value itself, as one number. ``<date>_total_seconds`` for a datetime column, or a
  numeric time column passed through as a feature (``NUMERIC_TIME_COLUMNS``).
* added: the calendar encodings BeyondArena generates, every other ``<date>_*`` column (year, and the
  circular month, day, hour and weekday).
* proxies: columns of the dataset that are not date encodings but still give the date
  (``TIME_PROXY_COLUMNS``).

Arms (``base``, the benchmark's own features, is shared by every study: ``arms/base.py``):

=========  ============================================================================================
no_orig    original removed
no_added   added removed
no_both    original and added removed
shuffle    original and added permuted together across the training rows; test rows keep their values
no_time    original, added and proxies removed
=========  ============================================================================================

Time-part arms, which tell whether a model is misled by the time value (it lies past the training
range on a temporal split) or by the calendar cycles (with two or three years of training rows, a
slow drift can pass for a month effect). ``<date>_year`` goes with the time value:

=====================  ==================================================================================
cycles_only            original and year removed: the circular month, day, hour and weekday stay
seconds_only_no_proxy  added and proxies removed: only the time value stays (``no_added`` with proxies)
cycles_only_no_proxy   original, year and proxies removed: only the circular calendar stays
=====================  ==================================================================================

Random-removal controls (``RANDOM_ARMS``): ``random_<arm>_<draw>`` removes as many columns as ``<arm>``
(``no_both`` or ``no_time``) removes on the same split, drawn at random from every column, the time
columns included. They tell whether removing the time columns helps because of what those columns
carry, or only because the table gets smaller. ``random_nontime_<arm>_<draw>`` draws the same number
from the columns that are not time columns (original, added or proxies), so none of the removed
columns gives the date.

The column logic here is pure Python; the AutoGluon stage that applies it is in ``stage.py``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beyondarena_studies.arms.base import Arm

#: Numeric time columns that the datasets pass through as plain features (mercedes_benz: ``time_index``;
#: anes_voting: ``VCF0004``, the year of the survey).
NUMERIC_TIME_COLUMNS = frozenset({"time_index", "VCF0004"})

#: Datetime columns that describe the row, not when it was recorded. Every arm keeps them and their
#: encodings as ordinary features.
#:
#: * california_house_prices_2020: the house's listing date, previous sale date and construction year.
#:   The temporal split runs on ``time_index``, which has no relation to these dates (Spearman
#:   correlation within 0.06 on the training rows of ``r0f0``).
DATE_ATTRIBUTE_COLUMNS = frozenset({"Listed On", "Last Sold On", "Year built"})

#: Columns that still give the date once the encodings are gone. Removed by ``no_time`` only.
#:
#: * hotel_booking: the arrival date's own parts; together they give the exact day. ``LeadTime`` stays:
#:   it is a property of the booking, and without the arrival date it no longer gives the booking date.
#: * kick: ``VehYear``, since ``VehYear + VehicleAge`` gives the purchase year. ``VehicleAge`` stays.
#: * sberbank: the 95 macroeconomic indicators of the sale date, which take one value per timestamp:
#:   63 yearly, 5 quarterly, 18 monthly (``cpi``) and 9 that change within a month (exchange rates, stock
#:   indices, deposits).
#:   Found with ``diagnostics.date_determined_columns`` on the training rows of each of the first three
#:   splits (``r2f0`` lacks ``old_education_build_share`` and ``modern_education_share``, missing in its
#:   rows). The detector also finds ``baths_share``, ``heating_share`` and ``old_house_share``; the
#:   preprocessing drops them as duplicates of ``childbirth`` before any arm runs.
#:
#: Columns that only correlate with time (a car's price, a district's building age) are features of
#: the row, not of its timestamp, and stay.
TIME_PROXY_COLUMNS = frozenset(
    {
        # hotel_booking
        "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
        # kick
        "VehYear",
        # sberbank
        "oil_urals", "gdp_quart", "gdp_quart_growth", "cpi", "ppi", "gdp_deflator", "balance_trade",
        "balance_trade_growth", "net_capital_export", "gdp_annual", "gdp_annual_growth",
        "average_provision_of_build_contract", "average_provision_of_build_contract_moscow", "deposits_rate",
        "mortgage_value", "mortgage_growth", "mortgage_rate", "grp", "grp_growth", "income_per_cap",
        "real_dispos_income_per_cap_growth", "salary", "salary_growth", "fixed_basket", "retail_trade_turnover",
        "retail_trade_turnover_per_cap", "retail_trade_turnover_growth", "labor_force", "unemployment",
        "employment", "invest_fixed_capital_per_cap", "invest_fixed_assets", "profitable_enterpr_share",
        "unprofitable_enterpr_share", "share_own_revenues", "overdue_wages_per_cap", "fin_res_per_cap",
        "marriages_per_1000_cap", "divorce_rate", "construction_value", "invest_fixed_assets_phys",
        "pop_natural_increase", "pop_migration", "pop_total_inc", "mortality", "housing_fund_sqm",
        "lodging_sqm_per_cap", "sewerage_share", "gas_share", "hot_water_share", "electric_stove_share",
        "average_life_exp", "infant_mortarity_per_1000_cap", "perinatal_mort_per_1000_cap",
        "incidence_population", "rent_price_4+room_bus", "rent_price_3room_bus", "rent_price_2room_bus",
        "rent_price_1room_bus", "rent_price_3room_eco", "rent_price_2room_eco", "rent_price_1room_eco",
        "load_of_teachers_preschool_per_teacher", "child_on_acc_pre_school",
        "load_of_teachers_school_per_teacher", "students_state_oneshift", "provision_doctors",
        "provision_nurse", "load_on_doctors", "power_clinics", "hospital_beds_available_per_cap",
        "hospital_bed_occupancy_per_year", "turnover_catering_per_cap", "theaters_viewers_per_1000_cap",
        "seats_theather_rfmin_per_100000_cap", "museum_visitis_per_100_cap", "bandwidth_sports",
        "population_reg_sports_share", "students_reg_sports_share", "apartment_build", "apartment_fund_sqm",
        "usdrub", "eurrub", "brent", "rts", "micex", "micex_rgbi_tr", "micex_cbi_tr", "deposits_value",
        "deposits_growth", "childbirth", "water_pipes_share", "modern_education_share",
        "old_education_build_share", "provision_retail_space_sqm",
    }
)  # fmt: skip


@dataclass(frozen=True)
class TimeArm(Arm):
    """What an arm does to the time columns."""

    description: str
    drop_original: bool = False
    drop_added: bool = False
    #: Drop the ``<date>_year`` columns of the added group (implied by ``drop_added``).
    drop_year: bool = False
    drop_proxies: bool = False
    shuffle: bool = False

    def make_stage(self, *, seed: int, log_path: Path | None) -> Any:
        from beyondarena_studies.studies.time_ablation.stage import TimeArmGenerator

        return TimeArmGenerator(arm=self, seed=seed, log_path=str(log_path) if log_path else None)


TIME_ARMS: dict[str, TimeArm] = {
    "no_orig": TimeArm("original removed", drop_original=True),
    "no_added": TimeArm("added removed", drop_added=True),
    "no_both": TimeArm("original and added removed", drop_original=True, drop_added=True),
    "shuffle": TimeArm("original and added permuted jointly across the training rows", shuffle=True),
    "no_time": TimeArm("original, added and proxies removed", drop_original=True, drop_added=True, drop_proxies=True),
    "cycles_only": TimeArm("original and year removed", drop_original=True, drop_year=True),
    "seconds_only_no_proxy": TimeArm("added and proxies removed", drop_added=True, drop_proxies=True),
    "cycles_only_no_proxy": TimeArm(
        "original, year and proxies removed", drop_original=True, drop_year=True, drop_proxies=True
    ),
}


@dataclass(frozen=True)
class RandomDropArm(Arm):
    """Remove as many columns as the time arm ``matched`` removes, chosen at random.

    The pool is every column, or with ``non_time`` the columns that are not time columns.
    """

    matched: str
    draw: int
    description: str = ""  # after the fields without a default: Arm gives it one
    non_time: bool = False

    def make_stage(self, *, seed: int, log_path: Path | None) -> Any:
        from beyondarena_studies.studies.time_ablation.stage import TimeArmGenerator

        return TimeArmGenerator(arm=self, seed=seed, log_path=str(log_path) if log_path else None)


#: Three draws for each of the two arms that remove columns on every temporal dataset.
RANDOM_ARMS: dict[str, RandomDropArm] = {
    f"random_{matched}_{draw}": RandomDropArm(
        matched, draw, f"as many columns as {matched} removes, drawn at random from every column (draw {draw})"
    )
    for matched in ("no_both", "no_time")
    for draw in range(3)
} | {
    f"random_nontime_{matched}_{draw}": RandomDropArm(
        matched,
        draw,
        f"as many columns as {matched} removes, drawn at random from the columns that are not time columns"
        f" (draw {draw})",
        non_time=True,
    )
    for matched in ("no_both", "no_time")
    for draw in range(3)
}


def random_columns(columns: Iterable[str], n: int, draw: int) -> list[str]:
    """``n`` of ``columns`` drawn without replacement, fixed by ``draw``.

    The columns are sorted before the draw, so the result depends on the set of columns and not on
    their order: every model fitted on a split gets the same columns.
    """
    pool = sorted(columns)
    if n > len(pool):
        raise ValueError(f"cannot draw {n} columns out of {len(pool)}")
    picked = np.random.default_rng(draw).choice(len(pool), size=n, replace=False)
    return [pool[i] for i in sorted(picked)]


@dataclass(frozen=True)
class TimeColumns:
    """The time columns of one feature table, by group."""

    original: tuple[str, ...]
    added: tuple[str, ...]
    proxies: tuple[str, ...]


def classify_time_columns(columns: Iterable[str], datetime_columns: Iterable[str]) -> TimeColumns:
    """Sort the preprocessed ``columns`` into the three groups.

    ``datetime_columns`` are the raw datetime columns the encoder expanded (``arrival_date``), whose
    outputs are named ``<date>_<part>``. Those in ``DATE_ATTRIBUTE_COLUMNS`` are not time columns.
    """
    datetime_columns = [d for d in datetime_columns if d not in DATE_ATTRIBUTE_COLUMNS]
    original, added, proxies = [], [], []
    for column in columns:
        if column in NUMERIC_TIME_COLUMNS or any(column == f"{d}_total_seconds" for d in datetime_columns):
            original.append(column)
        elif any(column.startswith(f"{d}_") for d in datetime_columns):
            added.append(column)
        elif column in TIME_PROXY_COLUMNS:
            proxies.append(column)
    return TimeColumns(tuple(original), tuple(added), tuple(proxies))


def columns_to_drop(arm: TimeArm, time_columns: TimeColumns) -> list[str]:
    """The columns ``arm`` removes from both the training and the test rows."""
    drop: list[str] = []
    if arm.drop_original:
        drop += time_columns.original
    if arm.drop_added:
        drop += time_columns.added
    elif arm.drop_year:
        drop += [c for c in time_columns.added if c.endswith("_year")]
    if arm.drop_proxies:
        drop += time_columns.proxies
    return drop


def columns_to_shuffle(arm: TimeArm, time_columns: TimeColumns) -> list[str]:
    """The columns ``arm`` permutes, jointly, across the training rows."""
    return [*time_columns.original, *time_columns.added] if arm.shuffle else []
