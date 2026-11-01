import io
from zipfile import ZipFile

import numpy as np
import pytest

from core.model_research.book_benchmark import fit_book_models, read_benchmark, score_book_models


def test_loader_uses_only_contemporaneous_book_rows_and_separate_labels(tmp_path):
    matrix = np.arange(149 * 30, dtype=float).reshape(149, 30) / 100
    matrix[-5:] = np.tile([1, 2, 3], 10)
    content = io.StringIO()
    np.savetxt(content, matrix)
    path = tmp_path / "books.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("train.txt", content.getvalue())
    features, labels = read_benchmark(path, "train.txt")
    assert features.shape == (30, 40)
    assert labels.shape == (30, 5)
    np.testing.assert_allclose(features, matrix[:40].T)
    np.testing.assert_array_equal(labels, matrix[-5:].T)


def test_loader_rejects_invalid_label_or_shape(tmp_path):
    path = tmp_path / "books.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("invalid.txt", "1 2 3\n" * 40)
    with pytest.raises(ValueError, match="149"):
        read_benchmark(path, "invalid.txt")


def test_book_models_do_not_fit_preprocessing_on_test_or_use_target_features():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(600, 40))
    target = np.where(features[:, 1] > 0.5, 1, np.where(features[:, 1] < -0.5, 3, 2))
    models = fit_book_models(features[:400], target[:400], stride=1, purge=10)
    assert set(models) == {"prior", "logistic_top", "logistic_depth", "boost_depth"}
    assert models["logistic_depth"].named_steps["standardscaler"].mean_.shape == (40,)
    np.testing.assert_allclose(
        models["logistic_depth"].named_steps["standardscaler"].mean_, features[:390].mean(axis=0)
    )
    scores, predictions = score_book_models(models, features[400:], target[400:])
    assert len(scores) == 4
    assert len(predictions) == 800
    assert (scores.log_loss >= 0).all()
    assert (predictions[["p_up", "p_flat", "p_down"]].sum(axis=1) - 1).abs().max() < 1e-8
    baseline = models["logistic_depth"].predict_proba(features[400:404])
    hostile = np.vstack([features[400:404], np.full((1, 40), 1e8)])
    np.testing.assert_allclose(baseline, models["logistic_depth"].predict_proba(hostile)[:4])


def test_book_runner_freezes_metadata_tracks_and_reloads_models(tmp_path):
    import joblib
    import pandas as pd

    from core.model_research.book_benchmark import TEST, TRAIN, run_book_study

    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(149, 600))
    matrix[-5:] = np.tile([1, 2, 3], 200)
    content = io.StringIO()
    np.savetxt(content, matrix)
    archive = tmp_path / "books.zip"
    with ZipFile(archive, "w") as output:
        for name in [TRAIN, *TEST.values()]:
            output.writestr(name, content.getvalue())
    result = run_book_study(archive, tmp_path / "study")
    scores = pd.read_csv(result / "scores.csv")
    assert len(scores) == 24
    assert set(scores.day) == {8, 9, 10}
    assert len(pd.read_csv(result / "test_summary.csv")) == 8
    assert (result / "mlflow.db").exists()
    model = joblib.load(result / "H10_logistic_top.joblib")
    assert model.predict_proba(matrix[:40, :4].T).shape == (4, 3)
