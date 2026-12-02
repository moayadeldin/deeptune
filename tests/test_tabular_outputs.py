from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from embed.tabular import gandalf_embeddings
from evaluators.tabular import evaluate_gandalf, evaluate_tabpfn


class SavedArgs:
    def save_args(self, path):
        path.mkdir(parents=True, exist_ok=True)


def test_gandalf_export_keeps_all_batches_and_fractional_labels(tmp_path, monkeypatch):
    frame = pd.DataFrame({'value': np.arange(23), 'target': np.arange(23) + .25})
    source = tmp_path / 'source.parquet'
    frame.to_parquet(source)

    class FittedModel:
        def __init__(self):
            self.model = nn.Module()
            self.model.backbone = nn.Identity()

        def predict(self, data, progress_bar=None):
            pd.testing.assert_frame_equal(data, frame)
            for start in range(0, len(data), 5):
                # Represents fitted preprocessing owned by predict(), rather
                # than an encoder independently fitted on the holdout data.
                values = torch.tensor((data.value.iloc[start:start + 5].to_numpy() - 10) / 5).reshape(-1, 1)
                self.model.backbone(values)

    monkeypatch.setattr(gandalf_embeddings.TabularModel, 'load_model', lambda _: FittedModel())
    directory, shape = gandalf_embeddings.embed(source, tmp_path, tmp_path, ['value'], [], 5,
                                                'target', SavedArgs(), None, device='cpu')
    result = pd.read_parquet(next(directory.glob('*.parquet')))
    assert shape == (23, 2)
    np.testing.assert_array_equal(result['label'], frame.target)
    np.testing.assert_allclose(result.iloc[:, 0], (frame.value - 10) / 5)


def test_finetuned_tabpfn_regression_returns_a_dictionary(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_tabpfn, 'load', lambda _: SimpleNamespace(predict=lambda frame: np.array([1., 2., 3.])))
    result = evaluate_tabpfn.evaluate_tabpfn(pd.DataFrame({'x': [0, 1, 2]}), pd.Series([1., 2., 4.]),
                                            tmp_path, SavedArgs(), tmp_path / 'model.joblib', 'reg', True)
    assert isinstance(result, dict)
    assert result['Mean Squared Error'] == 1 / 3


def test_tabpfn_classification_returns_fairness_metrics(tmp_path, monkeypatch):
    class Classifier:
        classes_ = np.array([0, 1])

        def predict(self, features):
            return np.array([1, 0, 0, 1])

        def predict_proba(self, features):
            return np.array([[.1, .9], [.8, .2], [.8, .2], [.1, .9]])

    monkeypatch.setattr(evaluate_tabpfn, 'load_fitted_tabpfn_model', lambda *args, **kwargs: Classifier())
    features = pd.DataFrame({'value': [0, 1, 2, 3], 'gender': [0, 0, 1, 1]})
    result = evaluate_tabpfn.evaluate_tabpfn(
        features,
        pd.Series([1, 0, 1, 0]),
        tmp_path,
        SavedArgs(),
        tmp_path / 'model',
        'cls',
        False,
        sensitive_attribute='gender',
        sensitive_attribute_mapping={'female': 0, 'male': 1},
    )

    assert result['equal_opportunity_gap'] == 1
    assert result['min_group_auroc'] == 0
    assert result['max_group_auroc'] == 1
    assert result['group_auroc_gap'] == 1
    assert result['tpr_group_female'] == 1
    assert result['tpr_group_male'] == 0


def test_gandalf_classification_returns_fairness_metrics(tmp_path, monkeypatch):
    class FittedModel:
        def evaluate(self, frame):
            return [{'test_loss': .2, 'test_accuracy': .75}]

        def predict(self, frame, progress_bar=None):
            return pd.DataFrame({
                'labels_prediction': [1, 0, 0, 1],
                'labels_0_probability': [.1, .8, .8, .1],
                'labels_1_probability': [.9, .2, .2, .9],
            })

    eval_dir = tmp_path / 'splits'
    eval_dir.mkdir()
    frame = pd.DataFrame({
        'labels': [1, 0, 1, 0],
        'gender': [0, 0, 1, 1],
    })
    eval_path = eval_dir / 'test.parquet'
    frame.to_parquet(eval_path)
    (eval_dir / 'sensitive_attribute_mapping.json').write_text(
        '{"female": 0, "male": 1}', encoding='utf-8'
    )
    monkeypatch.setattr(evaluate_gandalf.TabularModel, 'load_model', lambda _: FittedModel())
    args = SimpleNamespace(
        type='classification',
        target='labels',
        save_args=SavedArgs().save_args,
    )

    result = evaluate_gandalf.evaluate(
        eval_path, tmp_path, tmp_path / 'output', args, sensitive_attribute='gender'
    )

    assert result['equal_opportunity_gap'] == 1
    assert result['min_group_auroc'] == 0
    assert result['max_group_auroc'] == 1
    assert result['group_auroc_gap'] == 1
    assert result['tpr_group_female'] == 1
    assert result['tpr_group_male'] == 0
