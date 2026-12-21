from __future__ import annotations

import pytest

from beyondarena_studies.studies.time_ablation.arms import (
    RANDOM_ARMS,
    TIME_ARMS,
    TIME_PROXY_COLUMNS,
    TimeArm,
    TimeColumns,
    classify_time_columns,
    columns_to_drop,
    columns_to_shuffle,
    random_columns,
)

ARMS = {"base": TimeArm("no change"), **TIME_ARMS}

# Encoded columns of hotel_booking's two datetime columns, plus a proxy and two plain features.
HOTEL_COLUMNS = [
    "arrival_date_year",
    "arrival_date_month_circular_0",
    "arrival_date_total_seconds",
    "booking_date_total_seconds",
    "booking_date_weekday_circular_1",
    "ArrivalDateWeekNumber",
    "LeadTime",
    "Adults",
]


@pytest.fixture
def hotel():
    return classify_time_columns(HOTEL_COLUMNS, ["arrival_date", "booking_date"])


def test_classify_sorts_columns_into_groups(hotel):
    assert hotel.original == ("arrival_date_total_seconds", "booking_date_total_seconds")
    assert hotel.added == ("arrival_date_year", "arrival_date_month_circular_0", "booking_date_weekday_circular_1")
    assert hotel.proxies == ("ArrivalDateWeekNumber",)


def test_numeric_time_column_is_original():
    groups = classify_time_columns(["time_index", "X0"], [])
    assert groups.original == ("time_index",)
    assert groups.added == ()


def test_dates_that_describe_the_row_are_not_time_columns():
    columns = ["time_index", "Listed On_total_seconds", "Listed On_year", "Year built_year", "Beds"]
    groups = classify_time_columns(columns, ["Listed On", "Last Sold On", "Year built"])
    assert groups == TimeColumns(original=("time_index",), added=(), proxies=())
    assert columns_to_drop(TIME_ARMS["no_both"], groups) == ["time_index"]


@pytest.mark.parametrize(
    ("arm", "dropped"),
    [
        ("base", set()),
        ("no_orig", {"arrival_date_total_seconds", "booking_date_total_seconds"}),
        ("no_added", {"arrival_date_year", "arrival_date_month_circular_0", "booking_date_weekday_circular_1"}),
        ("shuffle", set()),
    ],
)
def test_columns_to_drop(hotel, arm, dropped):
    assert set(columns_to_drop(ARMS[arm], hotel)) == dropped


def test_no_both_is_no_orig_plus_no_added(hotel):
    both = set(columns_to_drop(ARMS["no_both"], hotel))
    assert both == set(columns_to_drop(ARMS["no_orig"], hotel)) | set(columns_to_drop(ARMS["no_added"], hotel))


def test_no_time_also_drops_proxies_and_keeps_plain_features(hotel):
    dropped = set(columns_to_drop(ARMS["no_time"], hotel))
    assert dropped == set(columns_to_drop(ARMS["no_both"], hotel)) | {"ArrivalDateWeekNumber"}
    assert "LeadTime" not in dropped and "Adults" not in dropped


def test_cycles_only_keeps_the_circular_calendar(hotel):
    kept = set(HOTEL_COLUMNS) - set(columns_to_drop(ARMS["cycles_only"], hotel))
    assert kept == {"arrival_date_month_circular_0", "booking_date_weekday_circular_1", "ArrivalDateWeekNumber"} | {
        "LeadTime",
        "Adults",
    }
    kept = set(HOTEL_COLUMNS) - set(columns_to_drop(ARMS["cycles_only_no_proxy"], hotel))
    assert kept == {"arrival_date_month_circular_0", "booking_date_weekday_circular_1", "LeadTime", "Adults"}


def test_seconds_only_no_proxy_keeps_the_time_value(hotel):
    kept = set(HOTEL_COLUMNS) - set(columns_to_drop(ARMS["seconds_only_no_proxy"], hotel))
    assert kept == {"arrival_date_total_seconds", "booking_date_total_seconds", "LeadTime", "Adults"}


def test_time_parts_split_no_time(hotel):
    # Both arms remove year and proxies; between them they remove everything no_time removes.
    seconds = set(columns_to_drop(ARMS["seconds_only_no_proxy"], hotel))
    cycles = set(columns_to_drop(ARMS["cycles_only_no_proxy"], hotel))
    assert seconds | cycles == set(columns_to_drop(ARMS["no_time"], hotel))
    assert seconds & cycles == {"arrival_date_year", "ArrivalDateWeekNumber"}


def test_shuffle_permutes_original_and_added_only(hotel):
    assert set(columns_to_shuffle(ARMS["shuffle"], hotel)) == set(hotel.original) | set(hotel.added)
    assert columns_to_shuffle(ARMS["no_both"], hotel) == []


def test_proxy_list_matches_the_documented_counts():
    # 4 hotel_booking columns, 1 kick column, 95 sberbank macroeconomic indicators.
    assert len(TIME_PROXY_COLUMNS) == 100
    assert {"VehYear", "cpi", "ArrivalDateYear", "usdrub", "deposits_value"} <= TIME_PROXY_COLUMNS
    assert "VehicleAge" not in TIME_PROXY_COLUMNS and "LeadTime" not in TIME_PROXY_COLUMNS


def test_random_arms_cover_three_draws_of_no_both_and_no_time_for_each_pool():
    expected = [
        f"random_{pool}{arm}_{draw}" for pool in ("", "nontime_") for arm in ("no_both", "no_time") for draw in range(3)
    ]
    assert sorted(RANDOM_ARMS) == sorted(expected)
    assert all(arm.matched in TIME_ARMS for arm in RANDOM_ARMS.values())
    assert all(arm.non_time == name.startswith("random_nontime_") for name, arm in RANDOM_ARMS.items())


def test_random_columns_depend_on_the_column_set_and_the_draw_only():
    drawn = random_columns(HOTEL_COLUMNS, 3, draw=0)
    assert len(drawn) == 3 and set(drawn) <= set(HOTEL_COLUMNS)
    assert random_columns(reversed(HOTEL_COLUMNS), 3, draw=0) == drawn  # order does not matter
    assert random_columns(HOTEL_COLUMNS, 3, draw=0) == drawn  # reproducible
    assert {tuple(random_columns(HOTEL_COLUMNS, 3, draw=d)) for d in range(3)} != {tuple(drawn)}


def test_random_columns_draw_from_every_column_time_included():
    # Over many draws every column, time columns included, gets drawn at least once.
    seen = {c for d in range(50) for c in random_columns(HOTEL_COLUMNS, 2, draw=d)}
    assert seen == set(HOTEL_COLUMNS)


def test_random_columns_refuse_more_than_available():
    with pytest.raises(ValueError):
        random_columns(["a", "b"], 3, draw=0)
