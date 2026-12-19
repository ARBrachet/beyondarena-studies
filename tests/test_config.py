from __future__ import annotations

from pathlib import Path

import pytest

from beyondarena_studies.config import BENCHMARK_SEED, Split, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "time_ablation"
ALL_CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*/*.toml"))


def test_split_round_trip():
    assert Split.parse("r2f0") == Split(2, 0)
    assert str(Split(1, 3)) == "r1f3"
    with pytest.raises(ValueError):
        Split.parse("2-0")


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_shipped_configs_load(path, tmp_path):
    config = load_config(path, root=tmp_path)
    assert "base" in config.arms
    assert config.output_dir.is_relative_to(tmp_path)
    assert config.single_fit_dir == config.output_dir / "single_fit"


SKIP_RULES = """
[[skip]]
model = "Seldon"
dataset = "sberbank_housing_market_forecasting-54316cfd1a18"
splits = ["r0f0", "r1f0"]
reason = "out of GPU memory"

[[skip]]
model = "Seldon"
dataset = "hotel_booking_demand-9541da6f5a2b"
splits = ["r0f0", "r1f0"]
arms = ["base"]
reason = "out of GPU memory (the arms with fewer columns fit)"
"""


def test_skip_rules_match_model_dataset_and_the_arms_and_splits_given(tmp_path):
    path = tmp_path / "skip.toml"
    path.write_text((CONFIGS / "study.toml").read_text(encoding="utf-8") + SKIP_RULES, encoding="utf-8")
    config = load_config(path, root=tmp_path)
    hotel = "hotel_booking_demand-9541da6f5a2b"
    assert config.skip_reason("Seldon", hotel, "base", Split(0, 0))
    assert config.skip_reason("Seldon", hotel, "no_both", Split(0, 0)) is None  # fewer columns fit
    assert config.skip_reason("Seldon", hotel, "base", Split(2, 0)) is None
    sberbank = "sberbank_housing_market_forecasting-54316cfd1a18"
    assert config.skip_reason("Seldon", sberbank, "no_time", Split(1, 0))  # every arm
    assert config.skip_reason("Seldon-Mini", sberbank, "no_time", Split(1, 0)) is None
    assert config.skip_reason("XGBoost", hotel, "base", Split(0, 0)) is None


def test_no_time_runs_on_proxy_datasets_only():
    config = load_config(CONFIGS / "study.toml")
    assert config.arm_applies("no_time", "kick-57821d387256")
    assert not config.arm_applies("no_time", "mercedes_benz_greener_manufacturing-da8ac0e00317")
    assert config.arm_applies("no_both", "mercedes_benz_greener_manufacturing-da8ac0e00317")


def test_shipped_configs_use_the_release():
    assert load_config(CONFIGS / "study.toml").source == "beyondarena"


def test_unknown_source_is_rejected(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text('name = "x"\nsource = "csv"\noutput_dir = "o"\ndatasets = []\nsplits = ["r0f0"]\narms = ["base"]\n')
    with pytest.raises(ValueError, match="unknown source"):
        load_config(path)


def test_unknown_arm_is_rejected(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text('name = "x"\noutput_dir = "o"\ndatasets = []\nsplits = ["r0f0"]\narms = ["base", "nope"]\n')
    with pytest.raises(ValueError, match="unknown arms"):
        load_config(path)


def test_planned_cells_follow_the_order_and_subset_given():
    from beyondarena_studies.pipeline.single_fit import planned_cells

    config = load_config(CONFIGS / "smoke.toml")
    cells = planned_cells(config, ["LightGBM"], arms=["shuffle", "base"])
    assert [c.arm for c in cells] == ["shuffle", "base"]
    with pytest.raises(ValueError, match="not in the configuration"):
        planned_cells(config, ["LightGBM"], arms=["no_time"])


def test_model_arms_restrict_the_cells_of_a_model(tmp_path):
    from beyondarena_studies.pipeline.single_fit import planned_cells

    text = (CONFIGS / "smoke.toml").read_text(encoding="utf-8")
    path = tmp_path / "model_arms.toml"
    path.write_text(text.replace("[hardware]", '[model_arms]\nSeldon-Mini = ["base", "no_both"]\n\n[hardware]'))
    config = load_config(path, root=tmp_path)
    assert {c.arm for c in planned_cells(config, ["Seldon-Mini"])} == {"base", "no_both"}
    assert "shuffle" in {c.arm for c in planned_cells(config, ["LightGBM"])}


def test_model_cells_give_a_bagged_model_the_benchmark_seed_only(tmp_path):
    from beyondarena_studies.pipeline.single_fit import model_cells

    text = (CONFIGS / "smoke.toml").read_text(encoding="utf-8")
    path = tmp_path / "seeds.toml"
    path.write_text(text.replace("seeds = [0]", "seeds = [3, 4]"), encoding="utf-8")
    config = load_config(path, root=tmp_path)
    assert config.seeds == (3, 4)
    single = model_cells(config, config.single_fit_models[0])
    bagged = model_cells(config, config.bagged_models[0])
    assert {c.seed for c in single} == {3, 4}
    assert {c.seed for c in bagged} == {BENCHMARK_SEED}
    assert len(bagged) == len(single) // 2


def test_unknown_key_is_refused(tmp_path):
    text = (CONFIGS / "smoke.toml").read_text(encoding="utf-8")
    path = tmp_path / "typo.toml"
    path.write_text(text.replace("single_fit_models", "single_fit_model"), encoding="utf-8")
    with pytest.raises(ValueError, match="single_fit_model"):
        load_config(path, root=tmp_path)
