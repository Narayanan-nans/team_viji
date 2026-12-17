"""Replaceable sklearn model training pipeline."""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_VERSION, extract_features
from .preprocessing import clean_dataset, sliding_windows, validate_dataset


def build_feature_table(frame: pd.DataFrame, sample_rate: int = 50) -> tuple[pd.DataFrame, pd.Series]:
    validate_dataset(frame)
    frame = clean_dataset(frame)
    records, labels = [], []
    for window in sliding_windows(frame, sample_rate, max(1, sample_rate // 2)):
        label = str(window["label"].mode().iloc[0])
        records.append(extract_features(window))
        labels.append(label)
    if len(records) < 4 or len(set(labels)) < 2:
        raise ValueError("Not enough balanced windows to train a useful model")
    return pd.DataFrame(records), pd.Series(labels)


def train_random_forest(frame: pd.DataFrame, sample_rate: int = 50) -> tuple[Any, dict]:
    features, labels = build_feature_table(frame, sample_rate)
    stratify = labels if labels.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(features, labels, test_size=0.25, random_state=42, stratify=stratify)
    model = Pipeline([("scale", StandardScaler()), ("classifier", RandomForestClassifier(n_estimators=120, random_state=42, class_weight="balanced"))])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    average = "weighted"
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, average=average, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, average=average, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, average=average, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=sorted(labels.unique())).tolist(),
        "labels": sorted(labels.unique()), "sample_count": int(len(frame)), "window_count": int(len(features)),
    }
    return model, metrics

