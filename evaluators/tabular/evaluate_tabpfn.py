from tabpfn.model_loading import load_fitted_tabpfn_model
from pathlib import Path
from options import DEVICE
from options import UNIQUE_ID
from cli import DeepTuneVisionOptions
from utils import save_process_times
from utils import RunType
from joblib import load
import torch
from tqdm import tqdm
import json
import pandas as pd
from sklearn.metrics import (accuracy_score, mean_squared_error, mean_absolute_error,
                             roc_auc_score)
from fairness.metrics import (calculate_equal_opportunity_gap,
                              calculate_group_auroc_metrics, calculate_tpr)

import numpy as np
def main():

    args = DeepTuneVisionOptions(RunType.TabPFNEVAL)
    TARGET = args.target_column
    OUT = args.out
    FINETUNING_MODE = args.finetuning_mode
    EVAL_PATH = args.eval_df
    MODEL_WEIGHTS = args.model_weights
    MODE = args.mode

    eval_df = pd.read_parquet(EVAL_PATH)
    X_eval = eval_df.drop(columns=[TARGET])
    y_eval = eval_df[TARGET]
    mapping_path = Path(EVAL_PATH).parent / 'sensitive_attribute_mapping.json'
    sensitive_attribute_mapping = (
        json.loads(mapping_path.read_text(encoding='utf-8'))
        if mapping_path.exists()
        else {}
    )


    if MODE == 'cls':
        evaluate_tabpfn(
            X_eval=X_eval,
            y_eval=y_eval,
            out=OUT,
            model_path=MODEL_WEIGHTS,
            mode=MODE,
            args = args,            finetuning_mode=FINETUNING_MODE,
            model_str='TABPFN',
            sensitive_attribute=args.sensitive_attribute,
            sensitive_attribute_mapping=sensitive_attribute_mapping,
        )


    elif MODE == 'reg':
        evaluate_tabpfn(
            X_eval=X_eval,
            y_eval=y_eval,
            out=OUT,
            model_path=MODEL_WEIGHTS,
            mode=MODE,
            args = args,
            finetuning_mode=FINETUNING_MODE,
            model_str='TABPFN',
            sensitive_attribute=args.sensitive_attribute,
            sensitive_attribute_mapping=sensitive_attribute_mapping,
        )

    else:
        raise ValueError(f"Unsupported evaluation mode: {MODE}. Supported modes are 'cls' and 'reg'.")
    
def evaluate_tabpfn(
        X_eval,
        y_eval,
    out,
        args,
        model_path,
        mode,
        finetuning_mode,
        model_str='TABPFN',
        sensitive_attribute=None,
        sensitive_attribute_mapping=None,
):
        sensitive_attribute = sensitive_attribute or getattr(args, 'sensitive_attribute', None)
        if sensitive_attribute and mode != 'cls':
            raise ValueError('Fairness detection is only available for classification.')

        if mode == 'cls':
            if finetuning_mode:

                clf = load(Path(model_path))
                eval_results = clf.predict(X_eval)
                accuracy = accuracy_score(y_eval, eval_results)
                print(f"Evaluation Accuracy: {accuracy * 100:.2f}%")

                result_dic ={
                        "accuracy": accuracy * 100,
                    }

            else:
                clf = load_fitted_tabpfn_model(model_path, device=DEVICE)
                eval_results = clf.predict(X_eval)
                accuracy = accuracy_score(y_eval, eval_results)
                print(f"Evaluation Accuracy: {accuracy * 100:.2f}%")

                result_dic = {
                        "accuracy": accuracy * 100,
                    }

            if sensitive_attribute:
                if sensitive_attribute not in X_eval.columns:
                    raise ValueError(
                        f"Sensitive attribute {sensitive_attribute!r} was not found in the evaluation dataset."
                    )

                probabilities = np.asarray(clf.predict_proba(X_eval))
                model_classes = list(getattr(clf, 'classes_', np.unique(y_eval)))
                ordered_classes = sorted(model_classes)
                if probabilities.ndim != 2 or probabilities.shape[1] != len(ordered_classes):
                    raise ValueError('TabPFN returned class probabilities with an unexpected shape.')
                class_indices = [model_classes.index(label) for label in ordered_classes]
                probabilities = probabilities[:, class_indices]

                labels = np.asarray(y_eval)
                predictions = np.asarray(eval_results)
                sensitive = X_eval[sensitive_attribute].to_numpy()
                result_dic['equal_opportunity_gap'] = calculate_equal_opportunity_gap(
                    labels, predictions, sensitive
                )
                try:
                    scores = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities
                    result_dic['auroc'] = float(
                        roc_auc_score(labels, scores, multi_class='ovr')
                    )
                except ValueError:
                    result_dic['auroc'] = None
                result_dic.update(
                    calculate_group_auroc_metrics(labels, probabilities, sensitive)
                )

                group_names = {
                    int(group_id): group_name
                    for group_name, group_id in (sensitive_attribute_mapping or {}).items()
                    if isinstance(group_id, int)
                }
                for group_id in (0, 1):
                    group_name = group_names.get(group_id, str(group_id))
                    result_dic[f'tpr_group_{group_name}'] = calculate_tpr(
                        labels[sensitive == group_id], predictions[sensitive == group_id]
                    )

        elif mode == 'reg':
            if finetuning_mode:
                reg = load(Path(model_path))

                eval_results = reg.predict(X_eval, output_type='mean')

                # Convert predictions and targets to tensors
                preds = torch.tensor(
                    np.asarray(eval_results).reshape(-1),
                    dtype=torch.float32,
                    device=DEVICE
                )

                targets = torch.tensor(
                    np.asarray(y_eval).reshape(-1),
                    dtype=torch.float32,
                    device=DEVICE
                )

                # Same loss function used during training
                loss_fn = torch.nn.MSELoss()

                mse = loss_fn(preds, targets).item()

                mae = torch.nn.functional.l1_loss(preds, targets).item()

                print(f"Evaluation MSE: {mse:.6f}")
                print(f"Evaluation MAE: {mae:.6f}")

                result_dic = {
                    "Mean Squared Error": mse,
                    "Mean Absolute Error": mae,
                }
                
            else:
                reg = load_fitted_tabpfn_model(model_path, device=DEVICE)
                eval_results = reg.predict(X_eval)
                mse = mean_squared_error(y_eval, eval_results)
                mae = mean_absolute_error(y_eval, eval_results)
                print(f"Evaluation MSE: {mse:.4f}")
                print(f"Evaluation MAE: {mae:.4f}")

                result_dic ={
                        "Mean Squared Error": mse,
                        "Mean Absolute Error": mae,
                    }
        else:
            raise ValueError(f"Unsupported evaluation mode: {mode}. Supported modes are 'cls' and 'reg'.")
        
        EVAL_OUTPUT_DIR = (out / f"eval_output_{model_str}_{mode}_{UNIQUE_ID}")
        args.save_args(EVAL_OUTPUT_DIR)
        with open(EVAL_OUTPUT_DIR / "full_metrics.json", 'w') as f:
            json.dump(result_dic, f, indent=4)
        save_process_times(epoch_times="For TabPFN we only track total time", total_duration="N/A", outdir=EVAL_OUTPUT_DIR, process="evaluation")
        print(f"Evaluation results saved to {EVAL_OUTPUT_DIR / 'full_metrics.json'}")

        return result_dic




if __name__ == "__main__":
    main()




