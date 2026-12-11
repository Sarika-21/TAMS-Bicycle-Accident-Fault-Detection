from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "Outputs" / "tams_v2_outputs"
DATASET_PATH = ROOT / "data" / "CycleCrash" / "dataset.csv"
CONFIG_PATH = OUTPUT_DIR / "tams_v2_config.json"
WEIGHTS_PATH = OUTPUT_DIR / "tams_v2_weights.pth"
SEED = 42


class TemporalCNN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 64, n_filters: int = 3) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        1,
                        out_ch,
                        kernel_size=min(in_ch, 15),
                        padding=min(in_ch, 15) // 2,
                    ),
                    nn.BatchNorm1d(out_ch),
                    nn.Tanh(),
                )
                for _ in range(n_filters)
            ]
        )
        self.proj = nn.Linear(out_ch * n_filters * in_ch, 256)
        self.bn = nn.LayerNorm(256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _ = x.shape
        outputs = [conv(x.unsqueeze(1)).reshape(batch_size, -1) for conv in self.convs]
        concatenated = torch.cat(outputs, dim=-1)
        expected = self.proj.in_features
        if concatenated.shape[-1] != expected:
            concatenated = F.adaptive_avg_pool1d(
                concatenated.unsqueeze(1), expected
            ).squeeze(1)
        return self.bn(self.proj(concatenated))


class NonStationaryAttention(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + 1e-6
        normalized = (x - mean) / std
        normalized = normalized * self.scale + self.shift
        attended, _ = self.attn(normalized, normalized, normalized)
        x = self.norm(x + attended)
        x = self.norm2(x + self.ffn(x))
        return x.squeeze(1)


class ParallelNN(nn.Module):
    def __init__(self, in_dim: int, n_axes: int = 6, hidden: int = 120) -> None:
        super().__init__()
        chunk = max(1, in_dim // n_axes)
        self.chunks = chunk
        self.n_axes = n_axes
        self.fcs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(chunk, hidden), nn.ELU())
                for _ in range(n_axes)
            ]
        )
        self.out_dim = hidden * n_axes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, dimensions = x.shape
        chunk = dimensions // self.n_axes
        chunks = torch.split(x[:, : chunk * self.n_axes], chunk, dim=-1)
        outputs = [fc(part) for fc, part in zip(self.fcs, chunks)]
        return torch.cat(outputs, dim=-1)


class TAMS_V2(nn.Module):
    def __init__(
        self, in_dim: int, task_n_classes: dict[str, int], dropout: float = 0.3
    ) -> None:
        super().__init__()
        self.task_n = task_n_classes
        self.tcnn = TemporalCNN(in_dim, out_ch=64, n_filters=3)
        self.nsa = NonStationaryAttention(d_model=256, n_heads=8, dropout=dropout)
        self.pnn = ParallelNN(in_dim=256, n_axes=6, hidden=120)
        pnn_out = self.pnn.out_dim
        self.skip = nn.Linear(in_dim, pnn_out)
        self.fuse = nn.Sequential(nn.LayerNorm(pnn_out), nn.Dropout(dropout))
        self.heads = nn.ModuleDict(
            {
                task: nn.Sequential(
                    nn.Linear(pnn_out, 256),
                    nn.GELU(),
                    nn.Dropout(dropout * 0.5),
                    nn.Linear(256, class_count),
                )
                for task, class_count in task_n_classes.items()
            }
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        temporal = self.nsa(self.tcnn(x))
        parallel = self.pnn(temporal)
        residual = torch.tanh(self.skip(x))
        fused = self.fuse(parallel + residual)
        return {task: head(fused) for task, head in self.heads.items()}


class CycleCrashValidationData:
    """Rebuild the notebook's feature engineering and validation normalization."""

    def __init__(self, csv_path: Path, expected_features: list[str]) -> None:
        source = pd.read_csv(csv_path)
        self.source_rows = len(source)
        self.link_count = (
            int(source["Link"].nunique(dropna=True)) if "Link" in source.columns else 0
        )
        self.raw_fault_counts = {
            str(label): int(count)
            for label, count in source["Fault"].fillna("Missing").astype(str).value_counts().items()
        }

        column_map = {column.lower(): column for column in source.columns}
        fault_column = column_map.get("fault")
        if fault_column is None:
            raise ValueError("CycleCrash dataset is missing its Fault column.")

        source[fault_column] = source[fault_column].astype(str).str.strip()
        data = source[source[fault_column].isin(["0", "1"])].reset_index(drop=True)
        if data.empty:
            raise ValueError("CycleCrash has no rows with supported Fault labels 0 or 1.")

        task_columns = {
            task: column_map[name.lower()]
            for task, name in {
                "collision": "Collision",
                "risk": "Risk",
                "severity": "Severity",
                "fault": "Fault",
            }.items()
            if name.lower() in column_map
        }
        task_label_columns: dict[str, str] = {}
        self.label_encoders: dict[str, LabelEncoder] = {}
        for task, column in task_columns.items():
            label_column = f"{task}_label"
            encoder = LabelEncoder()
            data[label_column] = encoder.fit_transform(
                data[column].fillna("unknown").astype(str)
            )
            task_label_columns[task] = label_column
            self.label_encoders[task] = encoder

        if list(task_columns) != ["fault"]:
            raise ValueError(
                "The saved checkpoint expects only the notebook's binary fault task, "
                "but the current dataset task schema differs."
            )

        exclude_columns = set(task_columns.values())
        exclude_columns.update(task_label_columns.values())
        for column in data.columns:
            lower = column.lower()
            if any(
                token in lower
                for token in (
                    "id",
                    "link",
                    "url",
                    "file name",
                    "filename",
                    "youtube",
                    "identifier timestamp",
                    "identifier coordinates",
                )
            ):
                exclude_columns.add(column)

        all_feature_columns = [
            column
            for column in data.columns
            if column not in exclude_columns and not column.startswith("_")
        ]
        numeric_raw = [
            column
            for column in all_feature_columns
            if data[column].dtype in ["int64", "float64", "int32", "float32"]
        ]
        categorical = [
            column for column in all_feature_columns if column not in numeric_raw
        ]
        numeric = [
            column
            for column in numeric_raw
            if column.lower() not in ["id", "counter"]
        ]

        for column in categorical:
            encoded_values = data[column].fillna("__MISSING__").astype(str)
            encoder = LabelEncoder()
            data[f"_ord_{column}"] = encoder.fit_transform(encoded_values)

            target_stats = data.groupby(encoded_values)["fault_label"].agg(
                ["mean", "count"]
            )
            global_mean = data["fault_label"].mean()
            target_stats["smoothed"] = (
                target_stats["count"] * target_stats["mean"] + 10 * global_mean
            ) / (target_stats["count"] + 10)
            data[f"_tgt_{column}"] = encoded_values.map(
                target_stats["smoothed"].to_dict()
            ).astype(np.float32)
            data[f"_freq_{column}"] = encoded_values.map(
                encoded_values.value_counts(normalize=True).to_dict()
            ).astype(np.float32)

        missing_columns = []
        for column in all_feature_columns:
            if data[column].isna().mean() > 0.01:
                missing_column = f"_miss_{column}"
                data[missing_column] = data[column].isna().astype(np.float32)
                missing_columns.append(missing_column)

        numeric_interactions = []
        for left_index in range(len(numeric)):
            for right_index in range(left_index + 1, len(numeric)):
                left, right = numeric[left_index], numeric[right_index]
                interaction = f"_numx_{left[:8]}_{right[:8]}"
                data[interaction] = (
                    data[left].fillna(0) * data[right].fillna(0)
                ).astype(np.float32)
                numeric_interactions.append(interaction)

        categorical_interactions = []
        for left, right in (
            ("Object Involved", "Cyclist Direction"),
            ("Object Involved", "Object Involved in Accident Direction"),
            ("Cyclist Direction", "Object Involved in Accident Direction"),
        ):
            left_encoded, right_encoded = f"_ord_{left}", f"_ord_{right}"
            if left_encoded not in data.columns or right_encoded not in data.columns:
                continue
            interaction = f"_catx_{left[:8]}_{right[:8]}"
            max_right = int(data[right_encoded].max()) + 1
            interaction_values = data[left_encoded] * max_right + data[right_encoded]
            interaction_encoder = LabelEncoder()
            data[interaction] = interaction_encoder.fit_transform(interaction_values)
            categorical_interactions.append(interaction)

            target_stats = data.groupby(data[interaction].astype(str))[
                "fault_label"
            ].agg(["mean", "count"])
            global_mean = data["fault_label"].mean()
            target_stats["smoothed"] = (
                target_stats["count"] * target_stats["mean"] + 10 * global_mean
            ) / (target_stats["count"] + 10)
            target_interaction = f"_catx_tgt_{left[:6]}_{right[:6]}"
            data[target_interaction] = data[interaction].astype(str).map(
                target_stats["smoothed"].to_dict()
            ).astype(np.float32)
            categorical_interactions.append(target_interaction)

        feature_columns = (
            numeric
            + [f"_ord_{column}" for column in categorical]
            + [f"_tgt_{column}" for column in categorical]
            + [f"_freq_{column}" for column in categorical]
            + missing_columns
            + numeric_interactions
            + categorical_interactions
        )
        feature_columns = [
            column for column in feature_columns if column in data.columns
        ]
        if feature_columns != expected_features:
            raise ValueError(
                "The reconstructed preprocessing features do not match "
                "tams_v2_config.json. Refusing to send mismatched input to the model."
            )

        training_frame, validation_frame = train_test_split(
            data,
            test_size=0.2,
            random_state=SEED,
            stratify=data["fault_label"],
        )
        training_x = training_frame[feature_columns].fillna(0).to_numpy(
            dtype=np.float32
        )
        training_y = training_frame["fault_label"].to_numpy()
        class_counts = np.bincount(training_y)
        neighbors = min(5, int(class_counts.min()) - 1)
        if neighbors < 1:
            raise ValueError("Not enough training examples to reproduce notebook SMOTE.")
        resampled_x, _ = SMOTE(
            random_state=SEED, k_neighbors=neighbors
        ).fit_resample(training_x, training_y)
        mean = resampled_x.mean(axis=0)
        std = resampled_x.std(axis=0) + 1e-8

        self.feature_columns = feature_columns
        self.validation_frame = validation_frame.reset_index(drop=True)
        validation_x = self.validation_frame[feature_columns].fillna(0).to_numpy(
            dtype=np.float32
        )
        self.validation_x = (validation_x - mean) / std
        self.fault_column = fault_column
        self.id_column = column_map.get("id")
        if self.id_column is None:
            raise ValueError("CycleCrash dataset is missing its record Id column.")
        self.class_labels = list(self.label_encoders["fault"].classes_)
        self.binary_label_counts = {
            label: int(count)
            for label, count in data[fault_column].value_counts().items()
        }
        video_extensions = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
        test_video_dir = ROOT / "data" / "test_videos"
        self.local_video_count = (
            sum(1 for path in test_video_dir.rglob("*") if path.suffix.lower() in video_extensions)
            if test_video_dir.exists()
            else 0
        )
        self.summary = {
            "metadata_rows": self.source_rows,
            "distinct_video_links": self.link_count,
            "labeled_binary_records": sum(self.binary_label_counts.values()),
            "fault_label_counts": self.binary_label_counts,
            "local_video_files": self.local_video_count,
            "held_out_validation_records": len(self.validation_frame),
        }

    def find_record(self, record_id: int) -> int:
        ids = pd.to_numeric(self.validation_frame[self.id_column], errors="coerce")
        matches = np.flatnonzero(ids.to_numpy() == record_id)
        if len(matches) != 1:
            raise ValueError(
                "Record not found in the held-out validation set. Choose a listed record."
            )
        return int(matches[0])

    def list_records(self, search: str = "", limit: int = 40) -> list[dict[str, Any]]:
        search_lower = search.strip().lower()
        records: list[dict[str, Any]] = []
        for _, row in self.validation_frame.iterrows():
            record_id = int(row[self.id_column])
            summary_values = [
                str(row.get(column, ""))
                for column in (
                    self.fault_column,
                    "Object Involved",
                    "Cyclist Direction",
                    "Camera Position",
                )
            ]
            if search_lower and search_lower not in (
                str(record_id) + " " + " ".join(summary_values)
            ).lower():
                continue
            records.append(
                {
                    "record_id": record_id,
                    "object": _json_value(row.get("Object Involved")),
                    "cyclist_direction": _json_value(row.get("Cyclist Direction")),
                    "camera_position": _json_value(row.get("Camera Position")),
                    "duration_seconds": _json_value(row.get("Duration")),
                }
            )
            if len(records) >= limit:
                break
        return records

    def get_record_metadata(self, validation_index: int) -> dict[str, Any]:
        row = self.validation_frame.iloc[validation_index]
        return {
            "object": _json_value(row.get("Object Involved")),
            "cyclist_direction": _json_value(row.get("Cyclist Direction")),
            "camera_position": _json_value(row.get("Camera Position")),
            "duration_seconds": _json_value(row.get("Duration")),
            "time_of_collision": _json_value(row.get("Time of Collision")),
            "right_of_way": _json_value(row.get("Right of Way")),
        }


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _display_feature_name(name: str) -> str:
    if name.startswith("_ord_"):
        return f"{name[5:]} · ordinal encoded"
    if name.startswith("_tgt_"):
        return f"{name[5:]} · target encoded"
    if name.startswith("_freq_"):
        return f"{name[6:]} · frequency encoded"
    if name.startswith("_miss_"):
        return f"{name[6:]} · missing-value flag"
    if name.startswith("_numx_"):
        short_names = {
            "Duration": "Duration",
            "Vulnerab": "Vulnerability Score",
            "Abnormal": "Abnormality",
            "Age": "Age",
            "Competit": "Competitive Biking?",
        }
        parts = name[6:].split("_")
        decoded = [short_names.get(part, part) for part in parts]
        return " × ".join(decoded) + " · numeric interaction"
    if name.startswith("_catx_tgt_"):
        return "Object Involved × Cyclist Direction · target encoded"
    if name.startswith("_catx_"):
        return "Object Involved × Cyclist Direction · categorical interaction"
    return name


class TamsPredictor:
    def __init__(
        self,
        config_path: Path = CONFIG_PATH,
        weights_path: Path = WEIGHTS_PATH,
        dataset_path: Path = DATASET_PATH,
    ) -> None:
        for path in (config_path, weights_path, dataset_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required TAMS artifact not found: {path}")

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if self.config.get("model") != "TAMS_V2":
            raise ValueError("Unsupported model artifact in tams_v2_config.json.")
        if self.config.get("task_n_classes") != {"fault": 2}:
            raise ValueError("The saved checkpoint is not a two-label fault classifier.")
        self.class_labels = self.config.get("label_classes", {}).get("fault", [])
        if self.class_labels != ["0", "1"]:
            raise ValueError("Expected the saved raw fault labels to be ['0', '1'].")

        self.preprocessor = CycleCrashValidationData(
            dataset_path, self.config["feat_cols"]
        )
        model = TAMS_V2(
            in_dim=int(self.config["in_dim"]),
            task_n_classes=self.config["task_n_classes"],
            dropout=0.3,
        )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        self.model = model
        self.validation_metrics = self.evaluate_validation()

    def list_records(self, search: str = "", limit: int = 40) -> list[dict[str, Any]]:
        return self.preprocessor.list_records(search, limit)

    def predict_record(self, record_id: int) -> dict[str, Any]:
        index = self.preprocessor.find_record(record_id)
        features = (
            torch.from_numpy(self.preprocessor.validation_x[index])
            .unsqueeze(0)
            .requires_grad_(True)
        )
        started = time.perf_counter()
        with torch.enable_grad():
            logits = self.model(features)["fault"][0]
            probabilities = torch.softmax(logits.detach(), dim=-1).cpu().numpy()
        predicted_index = int(np.argmax(probabilities))
        inference_ms = (time.perf_counter() - started) * 1000
        gradients = torch.autograd.grad(logits[predicted_index], features)[0]
        saliency = gradients.abs().squeeze().cpu().numpy()
        saliency_total = float(saliency.sum())
        ranked_features = np.argsort(saliency)[::-1][:5]
        source_row = self.preprocessor.validation_frame.iloc[index]
        top_features = [
            {
                "name": _display_feature_name(
                    self.preprocessor.feature_columns[int(feature_index)]
                ),
                "saliency_share_percent": (
                    float(saliency[feature_index] / saliency_total * 100)
                    if saliency_total > 0
                    else 0.0
                ),
            }
            for feature_index in ranked_features
        ]
        predicted_label = self.class_labels[predicted_index]
        actual_label = str(
            source_row[self.preprocessor.fault_column]
        )
        return {
            "record_id": record_id,
            "predicted_label": predicted_label,
            "actual_label": actual_label,
            "correct": predicted_label == actual_label,
            "confidence": float(probabilities[predicted_index]),
            "probabilities": {
                label: float(probabilities[position])
                for position, label in enumerate(self.class_labels)
            },
            "inference_ms": inference_ms,
            "processing_ms": (time.perf_counter() - started) * 1000,
            "metadata": self.preprocessor.get_record_metadata(index),
            "top_features": top_features,
            "explanation_method": (
                "Normalized absolute gradient saliency over engineered metadata features; "
                "not SHAP, causal evidence, or video analysis."
            ),
            "model_input": "Engineered CycleCrash metadata (49 features); no video pixels",
        }

    def evaluate_validation(self) -> dict[str, Any]:
        features = torch.from_numpy(self.preprocessor.validation_x)
        actual = self.preprocessor.validation_frame["fault_label"].to_numpy()
        with torch.inference_mode():
            logits = self.model(features)["fault"]
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
        predicted = probabilities.argmax(axis=1)
        matrix = confusion_matrix(actual, predicted, labels=[0, 1])
        return {
            "samples": int(len(actual)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "precision_weighted": float(
                precision_score(actual, predicted, average="weighted", zero_division=0)
            ),
            "recall_weighted": float(
                recall_score(actual, predicted, average="weighted", zero_division=0)
            ),
            "f1_weighted": float(
                f1_score(actual, predicted, average="weighted", zero_division=0)
            ),
            "mcc": float(matthews_corrcoef(actual, predicted)),
            "auc": float(roc_auc_score(actual, probabilities[:, 1])),
            "confusion_matrix": {
                "labels": self.class_labels,
                "counts": matrix.tolist(),
            },
            "split": "Notebook 80/20 stratified held-out split",
            "inference_input": "49 engineered metadata features",
        }
