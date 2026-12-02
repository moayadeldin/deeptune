import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluators.nlp import evaluate_gpt, evaluate_multilingualbert
from evaluators.vision.evaluator import TestTrainer as Evaluator
from helpers import print_fairness_metrics_table
from trainers.vision.trainer import Trainer


@pytest.mark.parametrize(
    'evaluator_module',
    [evaluate_gpt, evaluate_multilingualbert],
)
def test_nlp_evaluators_include_fairness_metrics_and_group_labels(
    evaluator_module, tmp_path, monkeypatch
):
    class FixtureDataset(torch.utils.data.Dataset):
        labels = [1, 0, 1, 0]
        sensitive = [0, 0, 1, 1]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return (
                {'input_ids': torch.tensor([index]), 'attention_mask': torch.tensor([1])},
                torch.tensor(self.labels[index]),
                {'gender': torch.tensor(self.sensitive[index])},
            )

    class FixtureModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('logits', torch.tensor([
                [0., 3.], [0., 2.], [3., 0.], [0., 3.],
            ]))

        def forward(self, input_ids, attention_mask=None, token_type_ids=None):
            return self.logits[input_ids[:, 0]]

    model = FixtureModel()
    monkeypatch.setattr(evaluator_module, 'TextDataset', lambda **kwargs: FixtureDataset())
    if evaluator_module is evaluate_gpt:
        monkeypatch.setattr(evaluator_module, 'load_gpt2_model_offline', lambda: (None, None))
        monkeypatch.setattr(evaluator_module, 'AdjustedGPT2Model', lambda **kwargs: model)
        monkeypatch.setattr(evaluator_module, 'load_finetuned_gpt2', lambda _: (model, None))
    else:
        monkeypatch.setattr(evaluator_module, 'CustomMultilingualBERT', lambda **kwargs: model)
        monkeypatch.setattr(evaluator_module, 'load_finetunedbert_model', lambda _: (None, None))

    eval_dir = tmp_path / 'splits'
    eval_dir.mkdir()
    (eval_dir / 'sensitive_attribute_mapping.json').write_text(
        json.dumps({'female': 0, 'male': 1})
    )
    args = type('Args', (), {
        'sensitive_attribute': 'gender',
        'save_args': lambda self, path: path.mkdir(parents=True, exist_ok=True),
    })()
    common = {
        'eval_df': eval_dir / 'test.parquet',
        'out': tmp_path / 'output',
        'model_weights': tmp_path / 'weights',
        'batch_size': 4,
        'freeze_backbone': False,
        'args': args,
        'model_str': 'nlp',
    }
    if evaluator_module is evaluate_gpt:
        result = evaluator_module.evaluate(**common)
    else:
        result = evaluator_module.evaluate(
            **common, num_classes=2, added_layers=1, embed_size=4, use_peft=False
        )

    assert result['equal_opportunity_gap'] == 1
    assert result['min_group_auroc'] == 0
    assert result['max_group_auroc'] == 1
    assert result['group_auroc_gap'] == 1
    assert result['tpr_group_female'] == 1
    assert result['tpr_group_male'] == 0
    saved = json.loads(next((tmp_path / 'output').glob('test_output_*/full_metrics.json')).read_text())
    assert saved['tpr_group_female'] == 1 and saved['tpr_group_male'] == 0


def test_fairness_metrics_table_displays_gap_and_auroc(capsys):
    print_fairness_metrics_table({
        'equal_opportunity_gap': 0.125,
        'auroc': 0.875,
        'min_group_auroc': 0.75,
        'max_group_auroc': 0.9,
        'group_auroc_gap': 0.15,
        'tpr_group_female': 0.8,
        'tpr_group_male': 0.9,
    })

    output = capsys.readouterr().out
    assert 'Equal Opportunity Gap' in output
    assert '0.125' in output
    assert 'AUROC' in output
    assert '0.875' in output
    assert 'Minimum Group AUROC' in output and '0.75' in output
    assert 'Maximum Group AUROC' in output and '0.9' in output
    assert 'Group AUROC Gap' in output and '0.15' in output
    assert 'TPR Group Female' in output and '0.8' in output
    assert 'TPR Group Male' in output and '0.9' in output


def test_fairness_metrics_table_is_skipped_when_fairness_not_enabled(capsys):
    print_fairness_metrics_table({'auroc': 0.875})

    assert capsys.readouterr().out == ''


def test_binary_auroc_and_accuracy_are_saved(tmp_path):
    features = torch.tensor([[6., 0.], [0., 6.], [4., 0.], [0., 4.]])
    loader = DataLoader(TensorDataset(features, torch.tensor([0, 1, 0, 1])), batch_size=3)
    result = Evaluator(nn.Identity(), 3, loader, 'cls', tmp_path, device='cpu').test()
    assert result['accuracy'] == 1
    assert result['auroc'] == 1
    assert json.loads((tmp_path / 'full_metrics.json').read_text()) == result


def test_sensitive_group_tpr_metrics_use_mapping_names(tmp_path):
    samples = [
        (torch.tensor([8., 0.]), torch.tensor(1), {'gender': torch.tensor(0)}),
        (torch.tensor([0., 8.]), torch.tensor(0), {'gender': torch.tensor(0)}),
        (torch.tensor([0., 8.]), torch.tensor(1), {'gender': torch.tensor(1)}),
        (torch.tensor([8., 0.]), torch.tensor(0), {'gender': torch.tensor(1)}),
    ]
    loader = DataLoader(samples, batch_size=4)
    result = Evaluator(
        nn.Identity(),
        4,
        loader,
        'cls',
        tmp_path,
        device='cpu',
        sensitive_attribute='gender',
        sensitive_attribute_mapping={'female': 0, 'male': 1},
    ).test()

    assert result['tpr_group_female'] == 0
    assert result['tpr_group_male'] == 1
    assert 'tpr_group_0' not in result and 'tpr_group_1' not in result
    assert result['min_group_auroc'] == 0
    assert result['max_group_auroc'] == 1
    assert result['group_auroc_gap'] == 1
    saved_metrics = json.loads((tmp_path / 'full_metrics.json').read_text())
    assert saved_metrics['min_group_auroc'] == 0
    assert saved_metrics['max_group_auroc'] == 1
    assert saved_metrics['group_auroc_gap'] == 1


def test_regression_metrics_are_returned_and_use_sample_weighted_loss(tmp_path):
    features = torch.tensor([[1.], [2.], [3.]])
    labels = torch.tensor([1., 2., 0.])
    loader = DataLoader(TensorDataset(features, labels), batch_size=2)
    result = Evaluator(nn.Identity(), 2, loader, 'reg', tmp_path, device='cpu').test()
    assert result['loss'] == 3
    assert result['mae'] == 1
    assert result['rmse'] == pytest.approx(3 ** .5)
    assert (tmp_path / 'full_metrics.json').is_file()


def test_regression_validation_compares_matching_shapes(tmp_path):
    model = nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1)
    loader = DataLoader(TensorDataset(torch.tensor([[1.], [2.]]), torch.tensor([1., 2.])), batch_size=2)
    trainer = Trainer(model, loader, loader, .001, 'reg', 1, tmp_path)
    assert trainer.validate() == 0
    model.weight.data.zero_()
    assert trainer.validate() == pytest.approx(2.5)
