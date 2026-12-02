import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.tree import DecisionTreeClassifier

from download_data import MEASURES, normalize_uci
from src.preprocess import encode_target, feature_selection_dt


def test_feature_importances_match_selected_names():
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(rng.normal(size=(100, 4)), columns=list("abcd"))
    target = (frame["d"] > 0).astype(int)
    names, values = feature_selection_dt(frame, target, top_k=2)
    tree = DecisionTreeClassifier(max_depth=5, random_state=42).fit(frame, target)
    expected = dict(zip(frame.columns, tree.feature_importances_))
    assert names[0] == "d"
    np.testing.assert_allclose(values, [expected[name] for name in names])


def test_uci_mapping_uses_names_and_preserves_ids():
    columns = [f"{measure.replace(' ', '_')}{group}" for group in (1, 2, 3) for measure in MEASURES]
    features = pd.DataFrame([np.arange(30), np.arange(30) + 1], columns=columns)
    dataset = SimpleNamespace(data=SimpleNamespace(
        features=features[columns[::-1]], targets=pd.DataFrame({"Diagnosis": ["M", "B"]}),
        ids=pd.DataFrame({"ID": [1001, 1002]}),
    ))
    result = normalize_uci(dataset)
    assert result["id"].tolist() == [1001, 1002]
    assert result["diagnosis"].tolist() == ["M", "B"]
    assert result["radius_mean"].tolist() == [0, 1]
    assert result["concave points_mean"].tolist() == [7, 8]
    assert result["fractal_dimension_worst"].tolist() == [29, 30]
    dataset.data.features = features.rename(columns={"radius1": "unknown"})
    with pytest.raises(ValueError, match="schema"):
        normalize_uci(dataset)


def test_unknown_target_is_rejected():
    with pytest.raises(ValueError, match="Target"):
        encode_target(pd.DataFrame({"diagnosis": ["M", "unknown"]}), "diagnosis")


def test_training_save_reload_predict_and_split_isolation(tmp_path, monkeypatch):
    import main as training
    from predict import predict_frame

    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    frame["diagnosis"] = ["B"] * 48 + ["M"] * 32
    data_path = tmp_path / "data.csv"
    frame.to_csv(data_path, index=False)
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    cfg["paths"]["data_file"] = str(data_path)
    cfg["paths"]["outputs_dir"] = str(tmp_path / "outputs")
    cfg["training"].update(epochs=1, batch_size=16)
    cfg["dt_feature_selection"]["top_k"] = 3
    cfg["lstm"].update(tier1_dense_units=4, lstm_units=3, tier3_dense_units=3)
    cfg["explainability"]["enabled"] = False
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))

    captured = {}
    build = training.build_hybrid_3tier_lstm
    smote = training.apply_smote

    def capture_build(**kwargs):
        captured["model"] = build(**kwargs)
        fit = captured["model"].fit

        def capture_fit(*args, **fit_kwargs):
            captured["validation_data"] = fit_kwargs["validation_data"]
            assert "validation_split" not in fit_kwargs
            return fit(*args, **fit_kwargs)

        captured["model"].fit = capture_fit
        return captured["model"]

    def capture_smote(values, target, **kwargs):
        captured["smote_rows"] = list(target.index)
        return smote(values, target, **kwargs)

    monkeypatch.setattr(training, "build_hybrid_3tier_lstm", capture_build)
    monkeypatch.setattr(training, "apply_smote", capture_smote)
    run = training.main(config_path)
    manifest = json.loads((run / "manifest.json").read_text())
    splits = manifest["split_row_positions"]
    train, val, test = [set(splits[name]) for name in ("train", "validation", "test")]
    assert not train & val and not train & test and not val & test
    assert train | val | test == set(range(len(frame)))
    assert set(captured["smote_rows"]) == train
    assert len(manifest["data_sha256"]) == 64
    assert "tensorflow" in {name.lower() for name in manifest["packages"]}
    schema = json.loads((run / "models/schema.json").read_text())
    selected = schema["feature_names"]
    scaler = joblib.load(run / "models/scaler.joblib")
    np.testing.assert_allclose(scaler.data_min_, frame.loc[sorted(train), selected].min())
    np.testing.assert_allclose(captured["validation_data"][0][:, 0, :],
                               scaler.transform(frame.loc[splits["validation"], selected]))
    np.testing.assert_array_equal(captured["validation_data"][1],
                                  (frame.loc[splits["validation"], "diagnosis"] == "M").astype(int))
    expected = captured["model"].predict(
        scaler.transform(frame[selected])[:, None, :], verbose=0).reshape(-1)
    # Reversed input columns must still use the saved feature order.
    actual = predict_frame(frame[frame.columns[::-1]], run / "models")
    np.testing.assert_allclose(actual["probability_positive"], expected, rtol=1e-5, atol=1e-6)
    assert set(actual["prediction"]) <= {"M", "B"}
    with pytest.raises(ValueError, match="Missing model features"):
        predict_frame(frame.drop(columns=[selected[0]]), run / "models")
    bad = frame.copy()
    bad.loc[0, selected[0]] = np.nan
    with pytest.raises(ValueError, match="finite"):
        predict_frame(bad, run / "models")
    assert (run / "reports/metrics.json").exists()
    assert (run / "figures/dt_feature_importances.png").exists()
