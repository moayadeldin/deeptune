import numpy as np
from sklearn.metrics import roc_auc_score


def calculate_tpr(ground_truth, prediction):
    ground_truth = np.asarray(ground_truth)
    prediction = np.asarray(prediction)
    actual_positives = ground_truth == 1
    positive_count = np.sum(actual_positives)
    if positive_count == 0:
        raise ValueError("Cannot calculate TPR for a group without positive labels.")
    true_positives = prediction[actual_positives] == 1
    return float(np.sum(true_positives) / positive_count)

def calculate_equal_opportunity_gap(ground_truth, prediction, sensitive_attribute):
    ground_truth = np.asarray(ground_truth)
    prediction = np.asarray(prediction)
    sensitive_attribute = np.asarray(sensitive_attribute)
    if not (len(ground_truth) == len(prediction) == len(sensitive_attribute)):
        raise ValueError("Ground truth, predictions, and sensitive attribute must have equal lengths.")

    groups = np.unique(sensitive_attribute)
    if len(groups) != 2 or not np.array_equal(groups, np.array([0, 1])):
        raise ValueError("The sensitive attribute must contain exactly the binary values 0 and 1.")

    tpr_group_0 = calculate_tpr(
        ground_truth[sensitive_attribute == 0],
        prediction[sensitive_attribute == 0],
    )
    tpr_group_1 = calculate_tpr(
        ground_truth[sensitive_attribute == 1],
        prediction[sensitive_attribute == 1],
    )
    return float(abs(tpr_group_0 - tpr_group_1))


def calculate_group_auroc_metrics(ground_truth, probabilities, sensitive_attribute):
    """Calculate AUROC per sensitive group and the range between group AUROCs."""
    ground_truth = np.asarray(ground_truth)
    probabilities = np.asarray(probabilities)
    sensitive_attribute = np.asarray(sensitive_attribute)
    if not (len(ground_truth) == len(probabilities) == len(sensitive_attribute)):
        raise ValueError("Ground truth, probabilities, and sensitive attribute must have equal lengths.")

    groups = np.unique(sensitive_attribute)
    if len(groups) != 2 or not np.array_equal(groups, np.array([0, 1])):
        raise ValueError("The sensitive attribute must contain exactly the binary values 0 and 1.")

    group_aurocs = []
    for group in groups:
        group_labels = ground_truth[sensitive_attribute == group]
        group_probabilities = probabilities[sensitive_attribute == group]
        try:
            scores = (
                group_probabilities[:, 1]
                if group_probabilities.ndim == 2 and group_probabilities.shape[1] == 2
                else group_probabilities
            )
            group_aurocs.append(float(roc_auc_score(
                group_labels, scores, multi_class='ovr'
            )))
        except ValueError:
            group_aurocs.append(None)

    available_aurocs = [value for value in group_aurocs if value is not None]
    if len(available_aurocs) != len(groups):
        minimum = maximum = gap = None
    else:
        minimum = min(available_aurocs)
        maximum = max(available_aurocs)
        gap = float(maximum - minimum)

    return {
        'min_group_auroc': minimum,
        'max_group_auroc': maximum,
        'group_auroc_gap': gap,
    }
