"""Helpers that turn the binary model's raw score into a label.

## This file is separate from the Streamlit page so we can test the labeling
## rules without starting the web app or loading TensorFlow.
"""

import os

## The training notebook's last model is ResNet50 with a single sigmoid unit.
## A score above 0.5 means tumor; at or below 0.5 means no tumor. This matches
## the notebook's Flask demo, which used a strict greater-than check.
TUMOR_THRESHOLD = 0.5

## Preferred weight files, in order. model_retrained.h5 is the class-weighted
## model the notebook evaluated at 83.9% test accuracy. model.h5 is the first
## save from the earlier training cell. Neither file is in the GitHub repo.
MODEL_FILENAMES = ("model_retrained.h5", "model.h5")


def find_model_path(start_dir):
    ## Look next to the app, in Models/, and one folder up in Models/.
    ## That covers a local run from Streamlit/ and a Docker run from /app.
    roots = [
        start_dir,
        os.path.join(start_dir, "Models"),
        os.path.join(start_dir, "..", "Models"),
    ]
    for root in roots:
        for name in MODEL_FILENAMES:
            path = os.path.abspath(os.path.join(root, name))
            if os.path.isfile(path):
                return path
    return None


def tumor_probability(pred):
    ## pred is the raw model output. After training it must be one number:
    ## the probability that the image shows a tumor.
    ## If the output has any other size, raise an error instead of inventing
    ## extra classes such as glioma or pituitary.
    values = _as_flat_list(pred)
    if len(values) != 1:
        raise ValueError(
            "This app expects a single tumor-vs-no-tumor score, but the model "
            f"returned {len(values)} values. No 4-class labels are applied."
        )
    score = float(values[0])
    if score < 0.0 or score > 1.0:
        raise ValueError(
            f"Tumor probability {score} is outside 0 to 1, so it is not a valid sigmoid score."
        )
    return score


def _as_flat_list(pred):
    if hasattr(pred, "numpy"):
        pred = pred.numpy()
    if hasattr(pred, "reshape"):
        return pred.reshape(-1).tolist()
    if isinstance(pred, (list, tuple)):
        if len(pred) == 1 and isinstance(pred[0], (list, tuple)):
            return list(pred[0])
        return list(pred)
    return [pred]


def label_from_tumor_probability(probability, threshold=TUMOR_THRESHOLD):
    ## Same wording idea as the notebook: "Tumor Detected" or "No Tumor",
    ## with confidence equal to the probability of the chosen label.
    if probability > threshold:
        return "Tumor detected", probability
    return "No tumor", 1.0 - probability
