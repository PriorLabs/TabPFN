#  Copyright (c) Prior Labs GmbH 2026.

"""Example of fine-tuning a TabPFN classifier using the FinetunedTabPFNClassifier wrapper.

Note: We recommend running the fine-tuning script on a CUDA-enabled GPU with 80 GB of VRAM.

Multi-GPU: torchrun --nproc-per-node=N examples/finetune_classifier.py
Note: Only call fit() once per torchrun session. For multiple finetuning runs, use
separate torchrun invocations.
"""

import gc
import logging
import os
import warnings

import numpy as np
import sklearn.datasets
import torch
import torch.distributed as dist
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from tabpfn import TabPFNClassifier
from tabpfn.finetuning import main_process_first
from tabpfn.finetuning.finetuned_classifier import (
    FinetunedTabPFNClassifier,
)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"google\.api_core\._python_version_support",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# =============================================================================
# Fine-tuning Configuration
# For details and more options see FinetunedTabPFNClassifier
#
# These settings work well for the Higgs dataset.
# For other datasets, you may need to adjust these settings to get good results.
# =============================================================================

# Training hyperparameters
NUM_EPOCHS = 100
LEARNING_RATE = 1e-5
N_FINETUNE_CTX_PLUS_QUERY_SAMPLES = 50_000
EARLY_STOPPING_PATIENCE = 15

# Ensemble configuration
# number of estimators to use during finetuning
NUM_ESTIMATORS_FINETUNE = 4
# number of estimators to use during trian time validation
NUM_ESTIMATORS_VALIDATION = 4
# number of estimators to use during final inference
NUM_ESTIMATORS_FINAL_INFERENCE = 4

# Reproducibility
RANDOM_STATE = 0

# FAST_TEST_MODE=1, set by the repo's example tests, runs a tiny configuration on
# synthetic data that finishes in seconds, on CPU when there is no GPU.
FAST_TEST_MODE = os.environ.get("FAST_TEST_MODE") == "1"
if FAST_TEST_MODE:
    NUM_EPOCHS = 1
    N_FINETUNE_CTX_PLUS_QUERY_SAMPLES = 200
    NUM_ESTIMATORS_FINETUNE = 1
    NUM_ESTIMATORS_VALIDATION = 1
    NUM_ESTIMATORS_FINAL_INFERENCE = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def calculate_roc_auc(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """Calculate ROC AUC with binary vs. multiclass handling."""
    if len(np.unique(y_true)) == 2:
        return roc_auc_score(y_true, y_pred_proba[:, 1])  # pyright: ignore[reportReturnType]
    return roc_auc_score(y_true, y_pred_proba, multi_class="ovr")  # pyright: ignore[reportReturnType]


def main() -> None:
    is_main_process = int(os.environ.get("LOCAL_RANK", "0")) == 0

    # We use the "Higgs" dataset (see https://www.openml.org/search?type=data&sort=runs&id=44129&status=active)
    # but only take a random subset of 100k samples for this example.
    # Under torchrun, the main process downloads the dataset first and the
    # other ranks then read it from the warm sklearn cache — otherwise every
    # rank would download it, and not all sklearn fetchers write their cache
    # atomically.
    if FAST_TEST_MODE:
        X_all, y_all = sklearn.datasets.make_classification(
            n_samples=500, n_features=24, random_state=RANDOM_STATE
        )
    else:
        with main_process_first():
            data = sklearn.datasets.fetch_openml(
                data_id=44129, as_frame=True, parser="auto"
            )

        _, X_all, _, y_all = train_test_split(
            data.data,
            data.target,
            test_size=100_000,
            random_state=RANDOM_STATE,
            stratify=data.target,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.1, random_state=RANDOM_STATE, stratify=y_all
    )

    if is_main_process:
        print(
            f"Loaded {len(X_train):,} samples for training and "
            f"{len(X_test):,} samples for testing."
        )

        # 2. Initial model evaluation on test set
        base_clf = TabPFNClassifier(
            device=[f"cuda:{i}" for i in range(torch.cuda.device_count())] or DEVICE,
            n_estimators=NUM_ESTIMATORS_FINAL_INFERENCE,
            ignore_pretraining_limits=True,
            random_state=RANDOM_STATE,
        )
        base_clf.fit(X_train, y_train)

        base_pred_proba = base_clf.predict_proba(X_test)
        roc_auc = calculate_roc_auc(y_test, base_pred_proba)
        log_loss_score = log_loss(y_test, base_pred_proba)

        print(f"📊 Default TabPFN Test ROC: {roc_auc:.4f}")
        print(f"📊 Default TabPFN Test Log Loss: {log_loss_score:.4f}\n")

        del base_clf
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Initialize and run fine-tuning
    if is_main_process:
        print("--- 2. Initializing and Fitting Model ---\n")

    # Instantiate the wrapper with your desired hyperparameters
    # To enable WandB logging, pass an experiment_logger:
    # .  from tabpfn.finetuning.logging import WandbLogger
    #   experiment_logger=WandbLogger(project="my-project", run_name="my-run", entity="my-entity")
    finetuned_clf = FinetunedTabPFNClassifier(
        device=DEVICE,
        epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_warmup_only=True,
        eval_metric="log_loss",
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        n_finetune_ctx_plus_query_samples=N_FINETUNE_CTX_PLUS_QUERY_SAMPLES,
        n_estimators_finetune=NUM_ESTIMATORS_FINETUNE,
        n_estimators_validation=NUM_ESTIMATORS_VALIDATION,
        n_estimators_final_inference=NUM_ESTIMATORS_FINAL_INFERENCE,
        random_state=RANDOM_STATE,
    )

    # 4. Call .fit() to start the fine-tuning process on the training data
    finetuned_clf.fit(X_train, y_train)

    # 5. Evaluate the fine-tuned model
    if is_main_process:
        print("\n--- 3. Evaluating Model on Held-out Test Set ---\n")
        y_pred_proba = finetuned_clf.predict_proba(X_test)

        roc_auc = calculate_roc_auc(y_test, y_pred_proba)
        loss = log_loss(y_test, y_pred_proba)

        print(f"📊 Finetuned TabPFN Test ROC: {roc_auc:.4f}")
        print(f"📊 Finetuned TabPFN Test Log Loss: {loss:.4f}")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    if not FAST_TEST_MODE and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Please run the script on a CUDA-enabled GPU."
        )
    main()
