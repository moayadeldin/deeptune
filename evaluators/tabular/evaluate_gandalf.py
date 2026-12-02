import options
from pytorch_tabular import TabularModel
import pandas as pd
import numpy as np
import json
from cli import DeepTuneVisionOptions
from pathlib import Path
from options import UNIQUE_ID
from utils import get_model_cls,RunType,set_seed,save_process_times
import time
import os
from sklearn.metrics import roc_auc_score
from fairness.metrics import (calculate_equal_opportunity_gap,
                              calculate_group_auroc_metrics, calculate_tpr)


def evaluate(
    eval_df: Path,
    model_weights: Path,
    out:Path,
    args: DeepTuneVisionOptions,
    model_str='GANDALF',
    sensitive_attribute=None,
):
    
    TEST_OUTPUT_DIR = (out / f"test_output_{model_str}_{UNIQUE_ID}")

    model_weights = os.path.join(model_weights, 'GANDALF_model')

    eval_df_path = Path(eval_df)
    eval_df = pd.read_parquet(eval_df_path)

    start_time = time.time()

    loaded_model = TabularModel.load_model(model_weights)
    result_dic = loaded_model.evaluate(eval_df)
    mapping = {
    "test_loss": "loss",
    "test_loss_0": "loss",
    "test_accuracy": "accuracy",
}
    result_dic = result_dic[0]  # extract dictionary from list
    result_dic = {mapping.get(k, k): v for k, v in result_dic.items() if k not in ["test_loss_0"]}

    sensitive_attribute = sensitive_attribute or getattr(args, 'sensitive_attribute', None)
    if sensitive_attribute:
        task_type = getattr(args, 'type', None)
        if task_type is None:
            task_type = 'regression' if getattr(args, 'mode', None) == 'reg' else 'classification'
        if task_type != 'classification':
            raise ValueError('Fairness detection is only available for classification.')
        if sensitive_attribute not in eval_df.columns:
            raise ValueError(
                f"Sensitive attribute {sensitive_attribute!r} was not found in the evaluation dataset."
            )

        target_column = (
            'labels'
            if 'labels' in eval_df.columns
            else getattr(args, 'tabular_target_column', 'labels')
        )
        prediction_df = loaded_model.predict(eval_df, progress_bar=None)
        prediction_column = f'{target_column}_prediction'
        if prediction_column not in prediction_df.columns:
            raise ValueError(
                f"GANDALF predictions are missing the expected {prediction_column!r} column."
            )

        probability_columns = [
            column for column in prediction_df.columns
            if column.startswith(f'{target_column}_') and column.endswith('_probability')
        ]
        if not probability_columns:
            raise ValueError('GANDALF did not return class probabilities needed for fairness AUROC metrics.')

        def class_sort_key(column):
            class_name = column[len(target_column) + 1:-len('_probability')]
            try:
                return (0, float(class_name))
            except ValueError:
                return (1, class_name)

        probability_columns.sort(key=class_sort_key)
        labels = eval_df[target_column].to_numpy()
        predictions = prediction_df[prediction_column].to_numpy()
        probabilities = prediction_df[probability_columns].to_numpy()
        sensitive = eval_df[sensitive_attribute].to_numpy()

        result_dic['equal_opportunity_gap'] = calculate_equal_opportunity_gap(
            labels, predictions, sensitive
        )
        try:
            scores = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities
            result_dic['auroc'] = float(roc_auc_score(labels, scores, multi_class='ovr'))
        except ValueError:
            result_dic['auroc'] = None
        result_dic.update(calculate_group_auroc_metrics(labels, probabilities, sensitive))

        mapping_path = Path(eval_df_path).parent / 'sensitive_attribute_mapping.json'
        sensitive_mapping = (
            json.loads(mapping_path.read_text(encoding='utf-8'))
            if mapping_path.exists()
            else {}
        )
        group_names = {
            int(group_id): group_name
            for group_name, group_id in sensitive_mapping.items()
            if isinstance(group_id, int)
        }
        for group_id in (0, 1):
            group_name = group_names.get(group_id, str(group_id))
            result_dic[f'tpr_group_{group_name}'] = calculate_tpr(
                labels[sensitive == group_id], predictions[sensitive == group_id]
            )

    # print(result_dic)
    # print(f'Test Accuracy iS ', result_dic[0]['test_accuracy'])
    end_time = time.time()
    total_time = end_time - start_time
    args.save_args(TEST_OUTPUT_DIR)
    with open(TEST_OUTPUT_DIR / "full_metrics.json", 'w') as f:
        json.dump(result_dic, f, indent=4)
    save_process_times(epoch_times=1, total_duration=total_time, outdir=TEST_OUTPUT_DIR, process="evaluation")

    return result_dic


def main():

    args = DeepTuneVisionOptions(RunType.EVAL)

    TEST_PATH = args.eval_df
    MODEL_WEIGHTS = args.model_weights
    OUT = args.out
    MODEL_STR = 'GANDALF'


    evaluate(
        eval_df=TEST_PATH,
        model_weights=MODEL_WEIGHTS,
        out=OUT,
        args=args,
        model_str=MODEL_STR
    )

if __name__ == "__main__":
    
    main()