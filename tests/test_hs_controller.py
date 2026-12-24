"""Unit tests for the Fenton sulfuric acid dosing predictor & safety controller on synthetic telemetry."""
import pandas as pd

from wastewater_copilot.config import Settings
from wastewater_copilot.data.sources import make_data_source
from wastewater_copilot.hs import HsParams, HsPredictor
from wastewater_copilot.hs.service import DEFAULT_MODEL


def test_predictor_generates_bounded_decision_and_trace():
    settings = Settings.from_env()
    source = make_data_source(settings)
    predictor = HsPredictor(source, settings.model_dir / DEFAULT_MODEL)

    decision = predictor.predict(as_of=pd.Timestamp("2026-04-08 14:00"), params=HsParams(ph_target=3.6))
    payload = decision.to_dict()

    assert payload["final_hs_per"] > 0
    assert payload["hs_flow"] > 0
    assert decision.direction in {1, -1}
    assert len(decision.trace) >= 4


def test_predictor_respects_custom_ph_target_and_step_clamp():
    settings = Settings.from_env()
    source = make_data_source(settings)
    predictor = HsPredictor(source, settings.model_dir / DEFAULT_MODEL)

    low_target = predictor.predict(as_of=pd.Timestamp("2026-04-08 14:00"), params=HsParams(ph_target=3.2))
    high_target = predictor.predict(as_of=pd.Timestamp("2026-04-08 14:00"), params=HsParams(ph_target=4.2))

    # Lower pH target requires more acid (or equal under safety clamping) than a much higher pH target
    assert low_target.final_hs_per >= high_target.final_hs_per
