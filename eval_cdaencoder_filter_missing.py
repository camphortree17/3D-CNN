#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import gc
import importlib.machinery
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageFile, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import torch_npu  # noqa: F401
    TORCH_NPU_AVAILABLE = True
except Exception:
    TORCH_NPU_AVAILABLE = False


# =========================
# Basic utilities
# =========================
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def setup_logger(log_file: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger("eval_cdaencoder")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        ensure_dir(log_file.parent)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def resolve_device(device_cfg: str) -> torch.device:
    device_cfg = str(device_cfg).lower().strip()

    if device_cfg != "auto":
        if device_cfg.startswith("npu"):
            if not hasattr(torch, "npu"):
                raise RuntimeError("当前 PyTorch 未检测到 torch.npu，请确认 torch_npu 已正确安装")
            try:
                torch.npu.set_device(device_cfg)
            except Exception:
                pass
            return torch.device(device_cfg)
        return torch.device(device_cfg)

    if hasattr(torch, "npu"):
        try:
            if torch.npu.is_available():
                torch.npu.set_device("npu:0")
                return torch.device("npu:0")
        except Exception:
            pass

    if torch.cuda.is_available():
        return torch.device("cuda:0")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def save_json(data: Dict[str, object], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# =========================
# Image transform
# =========================
class SimpleImageTransform:
    def __init__(self, image_height: int, image_width: int, normalize: bool = False):
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.normalize = bool(normalize)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        image = image.resize((self.image_width, self.image_height), Image.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        if self.normalize:
            tensor = (tensor - self.mean) / self.std
        return tensor


# =========================
# Dataset
# =========================
class MinuteAlignedWindowDataset(Dataset):
    """
    按“分钟”对齐构造窗口，忽略秒数。

    缺图处理策略：
    - 不再使用前一张/后一张补图；
    - 不再使用黑图占位；
    - 若窗口内任一历史时刻 image_path 为空、文件不存在，则直接过滤该窗口；
    - 若运行时图片读取失败，则返回 None，并由 collate_skip_none 丢弃该样本；
    - 保留 mask 字段以兼容现有模型接口，但过滤后正常样本的 mask 全为 1。
    """

    def __init__(
        self,
        csv_path: Path,
        history_minutes: int,
        forecast_horizon_minutes: int,
        sampling_interval_minutes: int,
        timestamp_col: str,
        image_path_col: str,
        target_col: str,
        transform: SimpleImageTransform,
        logger: logging.Logger,
        split_name: str = "test",
        drop_windows_with_missing_images: bool = True,
    ):
        self.csv_path = Path(csv_path)
        self.history_minutes = int(history_minutes)
        self.forecast_horizon_minutes = int(forecast_horizon_minutes)
        self.sampling_interval_minutes = int(sampling_interval_minutes)
        self.sequence_length = int(self.history_minutes // self.sampling_interval_minutes)
        if self.sequence_length <= 0:
            raise ValueError("sequence_length 必须大于 0")

        self.timestamp_col = str(timestamp_col)
        self.image_path_col = str(image_path_col)
        self.target_col = str(target_col)
        self.transform = transform
        self.logger = logger
        self.split_name = str(split_name)
        self.drop_windows_with_missing_images = bool(drop_windows_with_missing_images)

        self.path_exists_cache: Dict[str, bool] = {}
        self.image_tensor_cache: Dict[str, torch.Tensor] = {}
        self.runtime_dropped_missing_or_unreadable = 0

        self.df = pd.read_csv(self.csv_path)
        if self.df.empty:
            raise ValueError(f"数据文件为空: {self.csv_path}")

        required_cols = {self.timestamp_col, self.image_path_col, self.target_col}
        missing_cols = required_cols - set(self.df.columns)
        if missing_cols:
            raise ValueError(f"数据缺少必要列: {sorted(missing_cols)}")

        self._prepare_dataframe()
        self._prepare_image_flags()
        self._build_windows()

        if not self.windows:
            raise ValueError(f"未在 {self.csv_path} 中构建出任何有效样本窗口")

    @staticmethod
    def _normalize_image_path(value):
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        elif not isinstance(value, str):
            value = str(value)
        value = value.strip()
        if value == "" or value.lower() in {"nan", "none", "null", "<na>"}:
            return None
        return value

    def _prepare_dataframe(self) -> None:
        raw_rows = len(self.df)
        self.df = self.df[[self.timestamp_col, self.image_path_col, self.target_col]].copy()
        self.df[self.timestamp_col] = pd.to_datetime(self.df[self.timestamp_col], errors="coerce")
        self.df[self.target_col] = pd.to_numeric(self.df[self.target_col], errors="coerce")
        self.df[self.image_path_col] = self.df[self.image_path_col].apply(self._normalize_image_path)

        missing_timestamp = int(self.df[self.timestamp_col].isna().sum())
        missing_target = int(self.df[self.target_col].isna().sum())
        missing_image = int(self.df[self.image_path_col].isna().sum())

        self.df = self.df.dropna(subset=[self.timestamp_col]).copy()
        self.df["timestamp_minute"] = self.df[self.timestamp_col].dt.floor("min")
        self.df = self.df.sort_values(["timestamp_minute", self.timestamp_col]).reset_index(drop=True)

        before_dedup = len(self.df)
        self.df = self.df.drop_duplicates(subset=["timestamp_minute"], keep="last").reset_index(drop=True)
        dropped_duplicate_minutes = before_dedup - len(self.df)

        self.logger.info(
            "[%s] CSV读取完成: raw_rows=%d, after_time_clean=%d, missing(timestamp=%d, target=%d, image_path=%d), unique_minutes=%d, dropped_duplicate_minutes=%d",
            self.split_name,
            raw_rows,
            len(self.df),
            missing_timestamp,
            missing_target,
            missing_image,
            len(self.df),
            dropped_duplicate_minutes,
        )
        self.logger.info(
            "[%s] 时间范围: %s -> %s",
            self.split_name,
            str(self.df["timestamp_minute"].iloc[0]),
            str(self.df["timestamp_minute"].iloc[-1]),
        )

        diffs = self.df["timestamp_minute"].diff().dropna()
        if len(diffs) > 0:
            top_counts = diffs.value_counts().head(8)
            self.logger.info(
                "[%s] 相邻分钟间隔Top8: %s",
                self.split_name,
                ", ".join(f"{str(k)}:{int(v)}" for k, v in top_counts.items()),
            )
            target_delta = pd.Timedelta(minutes=self.sampling_interval_minutes)
            match_count = int((diffs == target_delta).sum())
            self.logger.info(
                "[%s] 目标采样间隔=%s, 相邻记录中恰好匹配该间隔的数量=%d / %d",
                self.split_name,
                str(target_delta),
                match_count,
                len(diffs),
            )

    def _path_exists(self, path) -> bool:
        path = self._normalize_image_path(path)
        if path is None:
            return False
        if path not in self.path_exists_cache:
            self.path_exists_cache[path] = Path(path).exists()
        return self.path_exists_cache[path]

    def _prepare_image_flags(self) -> None:
        raw_paths = self.df[self.image_path_col].tolist()
        exists_flags = [self._path_exists(p) for p in raw_paths]
        rows_missing_image_after_clean = int(sum(p is None for p in raw_paths))
        rows_nonmissing_but_not_exists = int(sum((p is not None) and (not ex) for p, ex in zip(raw_paths, exists_flags)))
        rows_with_existing_image = int(sum(exists_flags))
        rows_without_existing_image = int(len(exists_flags) - rows_with_existing_image)

        self.df["image_exists"] = exists_flags
        self.minute_to_index = {ts: i for i, ts in enumerate(self.df["timestamp_minute"].tolist())}

        self.logger.info(
            "[%s] 缺图统计: rows_missing_image_after_clean=%d, rows_nonmissing_but_not_exists=%d, rows_with_existing_image=%d, rows_without_existing_image=%d, drop_windows_with_missing_images=%s",
            self.split_name,
            rows_missing_image_after_clean,
            rows_nonmissing_but_not_exists,
            rows_with_existing_image,
            rows_without_existing_image,
            str(self.drop_windows_with_missing_images),
        )

    def _build_windows(self) -> None:
        timestamps = self.df["timestamp_minute"].tolist()
        targets = self.df[self.target_col].tolist()
        image_exists = self.df["image_exists"].tolist()
        delta = pd.Timedelta(minutes=self.sampling_interval_minutes)

        self.windows: List[Dict[str, object]] = []
        anchors_total = len(self.df)
        anchors_with_valid_target = 0
        dropped_missing_anchor_target = 0
        dropped_missing_required_minutes = 0
        dropped_missing_images = 0
        missing_examples: List[str] = []
        missing_image_examples: List[str] = []

        for anchor_idx, anchor_minute in enumerate(timestamps):
            anchor_target = targets[anchor_idx]
            if pd.isna(anchor_target):
                dropped_missing_anchor_target += 1
                continue
            anchors_with_valid_target += 1

            selected_indices: List[int] = []
            missing_required = None

            for offset in range(self.sequence_length - 1, -1, -1):
                required_minute = anchor_minute - offset * delta
                idx = self.minute_to_index.get(required_minute)
                if idx is None:
                    missing_required = required_minute
                    break
                selected_indices.append(idx)

            if missing_required is not None:
                dropped_missing_required_minutes += 1
                if len(missing_examples) < 5:
                    missing_examples.append(
                        f"anchor={anchor_minute}, missing_required_minute={missing_required}"
                    )
                continue

            missing_image_indices = [idx for idx in selected_indices if not image_exists[idx]]
            if self.drop_windows_with_missing_images and missing_image_indices:
                dropped_missing_images += 1
                if len(missing_image_examples) < 5:
                    first_missing_idx = missing_image_indices[0]
                    missing_image_examples.append(
                        f"anchor={anchor_minute}, missing_image_count={len(missing_image_indices)}, first_missing_minute={timestamps[first_missing_idx]}"
                    )
                continue

            self.windows.append(
                {
                    "indices": selected_indices,
                    "target": float(anchor_target),
                    "start_timestamp": timestamps[selected_indices[0]],
                    "end_timestamp": anchor_minute,
                    "target_timestamp": anchor_minute + pd.Timedelta(minutes=self.forecast_horizon_minutes),
                }
            )

        theoretical_max_if_continuous = max(0, anchors_with_valid_target - self.sequence_length + 1)
        self.logger.info(
            "[%s] 窗口构建完成: sequence_length=%d, sampling_interval_minutes=%d, anchors_total=%d, anchors_with_valid_target=%d, theoretical_max_if_continuous=%d, valid_windows=%d",
            self.split_name,
            self.sequence_length,
            self.sampling_interval_minutes,
            anchors_total,
            anchors_with_valid_target,
            theoretical_max_if_continuous,
            len(self.windows),
        )
        self.logger.info(
            "[%s] 窗口损失统计: dropped_missing_anchor_target=%d, dropped_missing_required_minutes=%d, dropped_missing_images=%d",
            self.split_name,
            dropped_missing_anchor_target,
            dropped_missing_required_minutes,
            dropped_missing_images,
        )
        if missing_examples:
            self.logger.info("[%s] 缺失关键时间点示例: %s", self.split_name, " | ".join(missing_examples))
        if missing_image_examples:
            self.logger.info("[%s] 缺图窗口过滤示例: %s", self.split_name, " | ".join(missing_image_examples))

    def _load_required_image(self, path: Optional[str]) -> torch.Tensor:
        path = self._normalize_image_path(path)
        if path is None or not self._path_exists(path):
            self.runtime_dropped_missing_or_unreadable += 1
            raise FileNotFoundError(f"缺失图片路径或文件不存在: {path}")
        if path in self.image_tensor_cache:
            return self.image_tensor_cache[path].clone()
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
            self.image_tensor_cache[path] = tensor
            return tensor.clone()
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            self.runtime_dropped_missing_or_unreadable += 1
            raise RuntimeError(f"图片读取失败: {path}") from exc

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int):
        item = self.windows[index]
        frames: List[torch.Tensor] = []
        frame_mask: List[float] = []

        try:
            for idx in item["indices"]:
                raw_path = self.df.iloc[idx][self.image_path_col]
                tensor = self._load_required_image(raw_path)
                frames.append(tensor)
                frame_mask.append(1.0)
        except (FileNotFoundError, RuntimeError):
            return None

        images = torch.stack(frames, dim=0)
        mask = torch.tensor(frame_mask, dtype=torch.float32)
        target = torch.tensor(item["target"], dtype=torch.float32)
        return {
            "images": images,
            "mask": mask,
            "target": target,
            "start_timestamp": str(item["start_timestamp"]),
            "end_timestamp": str(item["end_timestamp"]),
            "target_timestamp": str(item["target_timestamp"]),
        }


# =========================
# Model / scaler
# =========================
class StandardTargetScaler:
    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean = float(mean)
        self.std = float(std) if float(std) > 1e-12 else 1.0

    def inverse_transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor * self.std + self.mean


class IdentityTargetScaler:
    def inverse_transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


class CDAEncoderRegressor(nn.Module):
    def __init__(self, encoder_config, encoder_cls, decoder_hidden_dims: List[int]):
        super().__init__()
        self.encoder = encoder_cls(encoder_config)
        feature_dim = int(encoder_config.out_features)

        layers: List[nn.Module] = []
        input_dim = feature_dim
        dropout = float(getattr(encoder_config, "dropout", 0.0))
        for hidden_dim in decoder_hidden_dims:
            hidden_dim = int(hidden_dim)
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.decoder = nn.Sequential(*layers)

    def forward(self, images: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        encoder_outputs = self.encoder(images, mask=mask)
        embeddings = encoder_outputs["embeddings"]
        if mask is None:
            pooled = embeddings.mean(dim=1)
        else:
            if mask.dim() != 2:
                raise ValueError("mask 必须为 [B, T]")
            mask = mask.to(dtype=embeddings.dtype, device=embeddings.device)
            mask_expanded = mask.unsqueeze(-1)
            valid_counts = mask_expanded.sum(dim=1).clamp_min(1.0)
            pooled = (embeddings * mask_expanded).sum(dim=1) / valid_counts
        return self.decoder(pooled).squeeze(-1)


def load_cda_modules(package_dir: Path):
    config_file = package_dir / "config.py"
    candidate_model_files = [
        package_dir / "embeddinger.py",
        package_dir / "embeddings.py",
        package_dir / "CDAEmbeddinger.py",
    ]

    if not config_file.exists():
        raise FileNotFoundError(f"未找到 config.py: {config_file}")

    model_file = None
    for candidate in candidate_model_files:
        if candidate.exists():
            model_file = candidate
            break
    if model_file is None:
        raise FileNotFoundError("未找到 embeddinger.py / embeddings.py / CDAEmbeddinger.py")

    package_name = "cdaencoder_runtime_pkg_eval"
    if package_name not in sys.modules:
        pseudo_pkg = importlib.util.module_from_spec(
            importlib.machinery.ModuleSpec(package_name, loader=None)
        )
        pseudo_pkg.__path__ = [str(package_dir)]
        sys.modules[package_name] = pseudo_pkg

    config_spec = importlib.util.spec_from_file_location(f"{package_name}.config", str(config_file))
    config_module = importlib.util.module_from_spec(config_spec)
    sys.modules[f"{package_name}.config"] = config_module
    assert config_spec.loader is not None
    config_spec.loader.exec_module(config_module)

    model_module_name = model_file.stem
    model_spec = importlib.util.spec_from_file_location(f"{package_name}.{model_module_name}", str(model_file))
    model_module = importlib.util.module_from_spec(model_spec)
    sys.modules[f"{package_name}.{model_module_name}"] = model_module
    assert model_spec.loader is not None
    model_spec.loader.exec_module(model_module)

    return config_module.CDAEmbeddingerConfig, model_module.CDAEmbeddinger


# =========================
# Evaluation helpers
# =========================
def collate_skip_none(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    return {
        "images": torch.stack([x["images"] for x in batch], dim=0),
        "mask": torch.stack([x["mask"] for x in batch], dim=0),
        "target": torch.stack([x["target"] for x in batch], dim=0),
        "start_timestamp": [x["start_timestamp"] for x in batch],
        "end_timestamp": [x["end_timestamp"] for x in batch],
        "target_timestamp": [x["target_timestamp"] for x in batch],
    }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    scaler,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    model.eval()
    all_targets: List[np.ndarray] = []
    all_predictions: List[np.ndarray] = []
    all_rows: List[Dict[str, object]] = []

    device_type = getattr(device, "type", "cpu")
    autocast_enabled = bool(use_amp and device_type in {"cuda", "npu"})

    for batch in data_loader:
        if batch is None:
            continue

        images = batch["images"].to(device, non_blocking=False)
        targets = batch["target"].to(device, non_blocking=False)
        masks = batch["mask"].to(device, non_blocking=False)

        if autocast_enabled:
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=True):
                pred_scaled = model(images, mask=masks)
        else:
            pred_scaled = model(images, mask=masks)

        predictions = scaler.inverse_transform_tensor(pred_scaled)

        targets_np = targets.detach().cpu().numpy()
        preds_np = predictions.detach().cpu().numpy()
        all_targets.append(targets_np)
        all_predictions.append(preds_np)

        for i in range(len(targets_np)):
            all_rows.append(
                {
                    "start_timestamp": batch["start_timestamp"][i],
                    "end_timestamp": batch["end_timestamp"][i],
                    "target_timestamp": batch["target_timestamp"][i],
                    "target": float(targets_np[i]),
                    "prediction": float(preds_np[i]),
                }
            )

    if len(all_targets) == 0:
        raise RuntimeError("评估阶段没有收集到任何有效 batch，请检查数据集和图片候选")

    return (
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_predictions, axis=0),
        pd.DataFrame(all_rows),
    )


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_pred - y_true

    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))

    y_max = float(np.max(y_true)) if len(y_true) > 0 else 1.0
    y_max = y_max if abs(y_max) > 1e-12 else 1.0
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "nrmse": float(rmse / y_max),
        "nmae": float(mae / y_max),
        "y_max": y_max,
    }


def compute_winkler_metrics(
    val_true: np.ndarray,
    val_pred: np.ndarray,
    test_true: np.ndarray,
    test_pred: np.ndarray,
    alpha: float = 0.1,
    lower_bound: float = 0.0,
) -> Dict[str, float]:
    """
    使用验证集绝对残差分位数进行 conformal calibration，
    在测试集物理尺度上计算 Winkler Score、覆盖率和平均区间宽度。
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha 必须在 (0, 1) 内，当前 alpha={alpha}")

    val_true = np.asarray(val_true, dtype=np.float64).reshape(-1)
    val_pred = np.asarray(val_pred, dtype=np.float64).reshape(-1)
    test_true = np.asarray(test_true, dtype=np.float64).reshape(-1)
    test_pred = np.asarray(test_pred, dtype=np.float64).reshape(-1)

    if len(val_true) == 0 or len(val_pred) == 0:
        raise ValueError("验证集为空，无法校准 WS 区间")
    if len(val_true) != len(val_pred):
        raise ValueError(f"验证集 y_true/y_pred 长度不一致: {len(val_true)} vs {len(val_pred)}")
    if len(test_true) != len(test_pred):
        raise ValueError(f"测试集 y_true/y_pred 长度不一致: {len(test_true)} vs {len(test_pred)}")

    residual = np.abs(val_true - val_pred)
    q_radius = float(np.quantile(residual, 1.0 - float(alpha)))

    lower = np.maximum(float(lower_bound), test_pred - q_radius)
    upper = test_pred + q_radius
    width = upper - lower

    below = test_true < lower
    above = test_true > upper
    inside = (~below) & (~above)

    ws = width.copy()
    ws[below] += (2.0 / float(alpha)) * (lower[below] - test_true[below])
    ws[above] += (2.0 / float(alpha)) * (test_true[above] - upper[above])

    return {
        "ws": float(np.mean(ws)),
        "coverage": float(np.mean(inside)),
        "sharpness": float(np.mean(width)),
        "ws_alpha": float(alpha),
        "ws_q_radius": float(q_radius),
        "ws_q_low": float(-q_radius),
        "ws_q_high": float(q_radius),
        "interval_enabled": True,
        "interval_lower_bound": float(lower_bound),
        "interval_width_mean": float(np.mean(width)),
        "interval_lower_mean": float(np.mean(lower)),
        "interval_upper_mean": float(np.mean(upper)),
    }


def build_dataset_and_loader(
    csv_path: Path,
    split_name: str,
    data_cfg: Dict[str, object],
    eval_cfg: Dict[str, object],
    transform: SimpleImageTransform,
    logger: logging.Logger,
    device: torch.device,
) -> Tuple[MinuteAlignedWindowDataset, DataLoader]:
    history_minutes = int(data_cfg["history_minutes"])
    forecast_horizon_minutes = int(data_cfg.get("forecast_horizon_minutes", 15))
    sampling_interval_minutes = int(data_cfg["sampling_interval_minutes"])

    dataset_start = time.perf_counter()
    dataset = MinuteAlignedWindowDataset(
        csv_path=csv_path,
        history_minutes=history_minutes,
        forecast_horizon_minutes=forecast_horizon_minutes,
        sampling_interval_minutes=sampling_interval_minutes,
        timestamp_col=str(data_cfg["timestamp_col"]),
        image_path_col=str(data_cfg["image_path_col"]),
        target_col=str(data_cfg["target_col"]),
        transform=transform,
        logger=logger,
        split_name=split_name,
        drop_windows_with_missing_images=bool(data_cfg.get("drop_windows_with_missing_images", True)),
    )
    logger.info("%s集窗口数: %d, 数据集初始化耗时=%.2fs", split_name, len(dataset), time.perf_counter() - dataset_start)

    batch_size = int(eval_cfg.get("batch_size", 8))
    num_workers = int(eval_cfg.get("num_workers", 0))
    pin_memory = bool(eval_cfg.get("pin_memory", False)) and getattr(device, "type", "cpu") != "npu"

    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": max(0, num_workers),
        "pin_memory": pin_memory,
        "drop_last": False,
        "collate_fn": collate_skip_none,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        prefetch_factor = int(eval_cfg.get("prefetch_factor", 2))
        if prefetch_factor > 0:
            loader_kwargs["prefetch_factor"] = prefetch_factor

    data_loader = DataLoader(**loader_kwargs)
    logger.info("%s DataLoader 构建完成: batch_size=%d, num_workers=%d, pin_memory=%s", split_name, batch_size, num_workers, pin_memory)
    return dataset, data_loader


def plot_prediction_curve(
    prediction_df: pd.DataFrame,
    save_path: Path,
    max_plot_points: int = 0,
    x_axis_col: str = "target_timestamp",
) -> None:
    if prediction_df.empty:
        raise ValueError("prediction_df 为空，无法绘图")

    df_plot = prediction_df.copy()
    if x_axis_col not in df_plot.columns:
        x_axis_col = "target_timestamp"

    df_plot[x_axis_col] = pd.to_datetime(df_plot[x_axis_col])
    df_plot = df_plot.sort_values(x_axis_col).reset_index(drop=True)

    total_points = len(df_plot)
    if int(max_plot_points) > 0 and total_points > int(max_plot_points):
        sample_idx = np.linspace(0, total_points - 1, int(max_plot_points), dtype=int)
        df_plot = df_plot.iloc[sample_idx].reset_index(drop=True)

    fig_width = max(12, min(24, len(df_plot) / 80))
    plt.figure(figsize=(fig_width, 6))
    plt.plot(df_plot[x_axis_col], df_plot["target"], label="test_true")
    plt.plot(df_plot[x_axis_col], df_plot["prediction"], label="test_pred")
    plt.xlabel("time")
    plt.ylabel("power")
    plt.title("Actual vs Prediction on Test Set")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    ensure_dir(save_path.parent)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# =========================
# Main
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained CDAEncoder on test dataset")
    parser.add_argument("--config", type=str, default="eval.yaml", help="评估配置文件路径")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    config_path = resolve_path(script_dir, args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log_dir = resolve_path(script_dir, cfg["paths"]["log_dir"])
    log_file = log_dir / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logger(log_file)
    total_start = time.perf_counter()

    device = resolve_device(cfg.get("device", "auto"))
    logger.info("开始评估, 配置文件: %s", config_path)
    logger.info("使用设备: %s", device)
    logger.info("torch_npu 导入状态: %s", "success" if TORCH_NPU_AVAILABLE else "failed_or_not_installed")

    paths_cfg = cfg["paths"]
    checkpoint_path = resolve_path(script_dir, paths_cfg["checkpoint_path"])
    test_csv_key = "test_csv" if "test_csv" in paths_cfg else "val_csv"
    test_csv = resolve_path(script_dir, paths_cfg[test_csv_key])
    val_csv = resolve_path(script_dir, paths_cfg["val_csv"]) if "val_csv" in paths_cfg else None
    result_dir = resolve_path(script_dir, paths_cfg["result_dir"])
    ensure_dir(result_dir)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    saved_model_cfg = checkpoint.get("model_cfg")
    saved_scaler_cfg = checkpoint.get("target_scaler", {"type": "none", "mean": 0.0, "std": 1.0})

    data_cfg = cfg["data"]
    model_cfg = saved_model_cfg if saved_model_cfg is not None else cfg["model"]
    eval_cfg = cfg["evaluation"]

    history_minutes = int(data_cfg["history_minutes"])
    forecast_horizon_minutes = int(data_cfg.get("forecast_horizon_minutes", 15))
    sampling_interval_minutes = int(data_cfg["sampling_interval_minutes"])
    sequence_length = int(history_minutes // sampling_interval_minutes)
    logger.info(
        "时间模式: history_minutes=%d, forecast_horizon_minutes=%d, sampling_interval_minutes=%d, sequence_length=%d",
        history_minutes,
        forecast_horizon_minutes,
        sampling_interval_minutes,
        sequence_length,
    )
    logger.info("缺图策略: filter_missing_image_windows, drop_windows_with_missing_images=%s", str(bool(data_cfg.get("drop_windows_with_missing_images", True))))

    transform = SimpleImageTransform(
        image_height=int(data_cfg["image_height"]),
        image_width=int(data_cfg["image_width"]),
        normalize=bool(data_cfg.get("normalize_images", False)),
    )

    dataset, data_loader = build_dataset_and_loader(
        csv_path=test_csv,
        split_name="test",
        data_cfg=data_cfg,
        eval_cfg=eval_cfg,
        transform=transform,
        logger=logger,
        device=device,
    )

    val_loader = None
    if val_csv is not None:
        _, val_loader = build_dataset_and_loader(
            csv_path=val_csv,
            split_name="val",
            data_cfg=data_cfg,
            eval_cfg=eval_cfg,
            transform=transform,
            logger=logger,
            device=device,
        )
    else:
        logger.warning("未在 paths 中提供 val_csv，无法执行验证集残差校准 WS 计算。")

    CDAEmbeddingerConfig, CDAEmbeddinger = load_cda_modules(script_dir)
    encoder_config = CDAEmbeddingerConfig(
        in_channels=int(model_cfg["in_channels"]),
        input_height=int(model_cfg["input_height"]),
        input_width=int(model_cfg["input_width"]),
        num_filters=int(model_cfg["num_filters"]),
        kernel_size=int(model_cfg["kernel_size"]),
        pool_size=int(model_cfg["pool_size"]),
        pool_stride=int(model_cfg["pool_stride"]),
        dense_size=int(model_cfg["dense_size"]),
        out_features=int(model_cfg["out_features"]),
        dropout=float(model_cfg["dropout"]),
        activation=str(model_cfg["activation"]),
    )
    model = CDAEncoderRegressor(
        encoder_config=encoder_config,
        encoder_cls=CDAEmbeddinger,
        decoder_hidden_dims=list(model_cfg.get("decoder_hidden_dims", [256, 64])),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    scaler_type = str(saved_scaler_cfg.get("type", "none")).lower()
    if scaler_type == "standard":
        scaler = StandardTargetScaler(
            mean=float(saved_scaler_cfg.get("mean", 0.0)),
            std=float(saved_scaler_cfg.get("std", 1.0)),
        )
        logger.info("载入目标值标准化参数: mean=%.6f, std=%.6f", scaler.mean, scaler.std)
    else:
        scaler = IdentityTargetScaler()
        logger.info("checkpoint 中未启用目标值标准化")

    gc.collect()
    if hasattr(torch, "npu"):
        try:
            torch.npu.empty_cache()
        except Exception:
            pass

    eval_start = time.perf_counter()

    val_y_true = None
    val_y_pred = None
    if val_loader is not None:
        val_y_true, val_y_pred, _ = evaluate_loader(
            model=model,
            data_loader=val_loader,
            device=device,
            scaler=scaler,
            use_amp=bool(eval_cfg.get("enable_amp", True)),
        )
        logger.info("验证集 WS 校准预测完成: val_samples=%d", len(val_y_true))

    y_true, y_pred, prediction_df = evaluate_loader(
        model=model,
        data_loader=data_loader,
        device=device,
        scaler=scaler,
        use_amp=bool(eval_cfg.get("enable_amp", True)),
    )
    metrics = calculate_metrics(y_true, y_pred)

    metrics["interval_enabled"] = False
    if val_y_true is not None and val_y_pred is not None:
        ws_alpha = float(eval_cfg.get("ws_alpha", 0.1))
        ws_metrics = compute_winkler_metrics(
            val_true=val_y_true,
            val_pred=val_y_pred,
            test_true=y_true,
            test_pred=y_pred,
            alpha=ws_alpha,
            lower_bound=float(eval_cfg.get("ws_lower_bound", 0.0)),
        )
        metrics.update(ws_metrics)

    logger.info(
        "评估完成: MAE=%.6f, MSE=%.6f, RMSE=%.6f, NRMSE=%.6f, NMAE=%.6f, y_max=%.6f, 耗时=%.2fs",
        metrics["mae"],
        metrics["mse"],
        metrics["rmse"],
        metrics["nrmse"],
        metrics["nmae"],
        metrics["y_max"],
        time.perf_counter() - eval_start,
    )
    if metrics.get("interval_enabled", False):
        logger.info(
            "WS区间指标: WS=%.6f, Coverage=%.6f, Sharpness=%.6f, alpha=%.6f, q_radius=%.6f",
            metrics["ws"],
            metrics["coverage"],
            metrics["sharpness"],
            metrics["ws_alpha"],
            metrics["ws_q_radius"],
        )

    prediction_path = None
    if bool(eval_cfg.get("save_predictions", True)):
        export_df = prediction_df.copy()
        export_df = export_df.rename(columns={"prediction": "y_pred", "target": "y_true"})[
            ["target_timestamp", "y_pred", "y_true"]
        ]
        prediction_path = result_dir / str(eval_cfg.get("predictions_name", "test_predictions.csv"))
        export_df.to_csv(prediction_path, index=False, encoding="utf-8")
        logger.info("预测结果已保存: %s", prediction_path)

    plot_path = None
    if bool(eval_cfg.get("plot_predictions", True)):
        plot_start = time.perf_counter()
        plot_path = result_dir / str(eval_cfg.get("plot_name", "test_results.png"))
        plot_prediction_curve(
            prediction_df=prediction_df,
            save_path=plot_path,
            max_plot_points=int(eval_cfg.get("max_plot_points", 0)),
            x_axis_col=str(eval_cfg.get("plot_x_axis", "target_timestamp")),
        )
        logger.info("预测曲线图已保存: %s, 绘图耗时=%.2fs", plot_path, time.perf_counter() - plot_start)

    metrics_path = result_dir / str(eval_cfg.get("metrics_name", "test_metrics.json"))
    save_json(metrics, metrics_path)
    save_json(
        {
            "config_path": str(config_path),
            "checkpoint_path": str(checkpoint_path),
            "test_csv": str(test_csv),
            "val_csv": str(val_csv) if val_csv is not None else None,
            "num_samples": int(len(prediction_df)),
            "prediction_csv": str(prediction_path) if prediction_path is not None else None,
            "plot_path": str(plot_path) if plot_path is not None else None,
            "log_file": str(log_file),
            "interval_enabled": bool(metrics.get("interval_enabled", False)),
            "total_time_sec": time.perf_counter() - total_start,
        },
        result_dir / "eval_summary.json",
    )
    logger.info("评估流程完成，总耗时 %.2fs", time.perf_counter() - total_start)
    logger.info("评估指标文件: %s", metrics_path)


if __name__ == "__main__":
    main()
