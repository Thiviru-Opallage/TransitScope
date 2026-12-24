"""Fit and compare the CNN and catalog-guided baselines on identical host splits."""

import hashlib
import io
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from transitscope.evaluation import best_threshold, evaluate, grouped_splits
from transitscope.model import TransitNet, encode
from transitscope.preprocess import GLOBAL_BINS, LOCAL_BINS, PREPROCESS_VERSION


def _box_snr(views: np.ndarray) -> np.ndarray:
    """Signed central-box contrast using observed local bins and robust noise."""
    scores = []
    for flux, observed in views:
        phase = (np.arange(len(flux)) + 0.5) / len(flux) - 0.5
        inside = (np.abs(phase) <= 0.1) & observed.astype(bool)
        outside = (np.abs(phase) >= 0.2) & observed.astype(bool)
        if inside.sum() < 2 or outside.sum() < 3:
            scores.append(0.0)
            continue
        center = np.median(flux[outside])
        noise = max(0.001, 1.4826 * np.median(np.abs(flux[outside] - center)))
        score = (center - np.median(flux[inside])) * np.sqrt(inside.sum()) / noise
        scores.append(np.arcsinh(score))
    return np.array(scores)[:, None]


def train(dataset: Path, output: Path, *, epochs: int = 25, batch_size: int = 64,
          seed: int = 42, folds: int = 8, learning_rate: float = 0.001,
          tracking_uri: str | None = None) -> dict:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive.")
    output.mkdir(parents=True, exist_ok=True)
    data_bytes = dataset.read_bytes()
    dataset_hash = hashlib.sha256(data_bytes).hexdigest()
    with np.load(io.BytesIO(data_bytes), allow_pickle=False) as data:
        labels, hosts, identifiers = (data[key] for key in ("labels", "hosts", "identifiers"))
        global_views, local_views = data["global_views"], data["local_views"]
        manifest = json.loads(data["manifest"].item())
    if manifest["preprocess_version"] != PREPROCESS_VERSION:
        raise ValueError("Dataset uses an incompatible preprocessing version.")
    splits = grouped_splits(labels, hosts, seed, folds)
    training, validation = splits["train"], splits["validation"]
    calibration, test = splits["calibration"], splits["test"]
    split_names = np.empty(len(labels), dtype="<U11")
    for name, indices in splits.items():
        split_names[indices] = name
    pd.DataFrame({"koi": identifiers, "kic": hosts, "label": labels,
                  "partition": split_names}).to_csv(output / "splits.csv", index=False)
    settings = dict(epochs=epochs, batch_size=batch_size, seed=seed, folds=folds,
                    learning_rate=learning_rate, dataset_sha256=dataset_hash)
    mlflow = None
    if tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("TransitScope Kepler vetting")
    with mlflow.start_run() if mlflow else nullcontext():
        if mlflow:
            mlflow.log_params(settings)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        model = TransitNet()
        global_tensor, local_tensor = encode(global_views), encode(local_views)
        targets = torch.from_numpy(labels.astype(np.float32))
        train_labels = labels[training]
        weight = float((train_labels == 0).sum() / (train_labels == 1).sum())
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        loader = DataLoader(TensorDataset(global_tensor[training], local_tensor[training],
                                          targets[training]), batch_size=batch_size,
                            shuffle=True, generator=torch.Generator().manual_seed(seed))
        best_loss = float("inf")
        best_state = None
        history = []
        for epoch in range(epochs):
            model.train()
            losses = []
            for global_batch, local_batch, label_batch in loader:
                optimizer.zero_grad()
                loss = criterion(model(global_batch, local_batch), label_batch)
                loss.backward()
                optimizer.step()
                losses.append((loss.item(), len(label_batch)))
            model.eval()
            with torch.inference_mode():
                logits = model(global_tensor[validation], local_tensor[validation])
                validation_loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, targets[validation]
                ).item()
            training_loss = sum(loss * size for loss, size in losses) / len(training)
            history.append({"epoch": epoch + 1, "train_loss": training_loss,
                            "validation_loss": validation_loss})
            if mlflow:
                mlflow.log_metrics({"train_loss": training_loss,
                                    "validation_loss": validation_loss}, step=epoch + 1)
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if best_state is None:
            raise RuntimeError("Training did not produce a finite validation loss.")
        model.load_state_dict(best_state)
        with torch.inference_mode():
            logits = model(global_tensor, local_tensor).numpy()[:, None]
        features = np.concatenate((global_tensor.flatten(1), local_tensor.flatten(1)), axis=1)
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                        class_weight="balanced", random_state=seed, n_jobs=2)
        forest.fit(features[training], labels[training])
        raw_scores = {
            "cnn": logits,
            "random_forest": forest.predict_proba(features)[:, 1:],
            "box_contrast": _box_snr(local_views),
        }
        scores = {}
        comparison = {"koi": identifiers[test], "kic": hosts[test], "label": labels[test]}
        for name, raw in raw_scores.items():
            platt = LogisticRegression(random_state=seed)
            platt.fit(raw[calibration], labels[calibration])
            threshold = best_threshold(labels[calibration], platt.predict_proba(raw[calibration])[:, 1])
            probabilities = platt.predict_proba(raw[test])[:, 1]
            comparison[name] = probabilities
            scores[name] = evaluate(labels[test], probabilities, threshold, output / f"{name}.png")
            if name == "cnn":
                checkpoint = dict(
                    state_dict=best_state, slope=float(platt.coef_[0, 0]),
                    intercept=float(platt.intercept_[0]), threshold=threshold,
                    preprocess_version=PREPROCESS_VERSION, bins=[GLOBAL_BINS, LOCAL_BINS],
                    dataset_sha256=dataset_hash,
                    training_signals=len(training), calibration_signals=len(calibration),
                    held_out_signals=len(test),
                )
                torch.save(checkpoint, output / "checkpoint.pt.tmp")
                (output / "checkpoint.pt.tmp").replace(output / "checkpoint.pt")
            if mlflow:
                mlflow.log_metrics({f"test_{name}_{k}": v for k, v in scores[name].items()
                                    if isinstance(v, float)})
        pd.DataFrame(comparison).to_csv(output / "test_predictions.csv", index=False)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        report = {"settings": settings, "dataset": manifest, "models": scores,
                  "partitions": {name: {"signals": len(indices),
                                        "hosts": len(np.unique(hosts[indices]))}
                                 for name, indices in splits.items()}}
        (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if mlflow:
            for name in ("checkpoint.pt", "metrics.json", "splits.csv", "test_predictions.csv",
                         "history.csv", "cnn.png", "random_forest.png", "box_contrast.png"):
                mlflow.log_artifact(str(output / name))
    return report
