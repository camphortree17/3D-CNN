#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import contextlib
import importlib.machinery
import importlib.util
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageFile, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import torch_npu  # type: ignore  # noqa: F401
except Exception:
    torch_npu = None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def setup_logger(log_file: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger("train_cdaencoder")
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch, "npu"):
        try:
            if torch.npu.is_available():
                torch.npu.manual_seed(seed)
                torch.npu.manual_seed_all(seed)
        except Exception:
            pass


def resolve_device(device_cfg: str) -> torch.device:
    device_cfg = str(device_cfg).lower().strip()

    if device_cfg != "auto":
        if device_cfg.startswith("npu") and hasattr(torch, "npu"):
            try:
                torch.npu.set_device(device_cfg)
            except Exception:
                pass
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


def is_npu_device(device: torch.device) -> bool:
    return getattr(device, "type", "") == "npu"


def synchronize_device(device: torch.device) -> None:
    if getattr(device, "type", "") == "cuda":
        torch.cuda.synchronize(device)
    elif getattr(device, "type", "") == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()


def resolve_pin_memory(device: torch.device, requested_pin_memory: bool) -> bool:
    if is_npu_device(device):
        return False
    return bool(requested_pin_memory)


class NullScaler:
    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def step(self, optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        return None

    def unscale_(self, optimizer) -> None:
        return None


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


class MinuteAlignedWindowDataset(Dataset):
    """
    分钟级对齐的图像时序窗口数据集。

    缺图处理策略：
    1. 不再使用前一张/后一张补图；
    2. image_path 为空、文件不存在、或图片读取失败时，直接使用黑图占位；
    3. 同时返回逐时间步 mask：有效图像=1，缺失图像=0；
    4. 窗口是否有效只取决于时间戳是否连续、anchor target 是否存在，不再因缺图丢弃窗口；
    5. 这样既可评估缺图数据集，也可直接用缺图数据集重新训练。
    """

    def __init__(
        self,
        csv_path: Path,
        sequence_length: int,
        sampling_interval_minutes: int,
        forecast_horizon_minutes: int,
        timestamp_col: str,
        image_path_col: str,
        target_col: str,
        transform: SimpleImageTransform,
        cache_images_in_memory: bool = False,
        image_cache_size: int = 0,
        logger: Optional[logging.Logger] = None,
        split_name: str = "dataset",
        keep_all_missing_windows: bool = True,
    ):
        self.csv_path = Path(csv_path)
        self.sequence_length = int(sequence_length)
        self.sampling_interval_minutes = int(sampling_interval_minutes)
        self.forecast_horizon_minutes = int(forecast_horizon_minutes)
        self.timestamp_col = str(timestamp_col)
        self.image_path_col = str(image_path_col)
        self.target_col = str(target_col)
        self.transform = transform
        self.cache_images_in_memory = bool(cache_images_in_memory)
        self.image_cache_size = max(0, int(image_cache_size))
        self.image_cache: Dict[str, torch.Tensor] = {}
        self.image_cache_order: List[str] = []
        self.logger = logger
        self.split_name = str(split_name)
        self.keep_all_missing_windows = bool(keep_all_missing_windows)

        self.path_exists_cache: Dict[str, bool] = {}
        self.stats: Dict[str, int] = {
            "raw_rows": 0,
            "raw_missing_timestamp": 0,
            "raw_missing_target": 0,
            "raw_missing_image_path": 0,
            "rows_after_time_clean": 0,
            "time_clean_removed": 0,
            "unique_minutes": 0,
            "dropped_duplicate_minutes": 0,
            "rows_missing_image_after_clean": 0,
            "rows_nonmissing_but_not_exists": 0,
            "rows_with_existing_image": 0,
            "rows_without_existing_image": 0,
            "anchors_total": 0,
            "anchors_with_valid_target": 0,
            "valid_windows": 0,
            "windows_dropped_missing_anchor_target": 0,
            "windows_dropped_missing_required_minutes": 0,
            "windows_dropped_all_missing_images": 0,
        }
        self.examples: Dict[str, List[str]] = {
            "missing_required_minutes": [],
            "all_missing_window": [],
        }
        self.runtime_stats: Dict[str, int] = {
            "runtime_exact_ok": 0,
            "runtime_missing_placeholder": 0,
            "runtime_unreadable_placeholder": 0,
        }

        self.df = pd.read_csv(self.csv_path)
        self.stats["raw_rows"] = int(len(self.df))
        if self.df.empty:
            raise ValueError(f"数据文件为空: {self.csv_path}")

        required_cols = {self.timestamp_col, self.image_path_col, self.target_col}
        missing_cols = required_cols - set(self.df.columns)
        if missing_cols:
            raise ValueError(f"数据缺少必要列: {sorted(missing_cols)}")

        self.df = self.df[[self.timestamp_col, self.image_path_col, self.target_col]].copy()
        self.stats["raw_missing_timestamp"] = int(pd.isna(self.df[self.timestamp_col]).sum())
        self.stats["raw_missing_target"] = int(pd.isna(self.df[self.target_col]).sum())
        self.stats["raw_missing_image_path"] = int(pd.isna(self.df[self.image_path_col]).sum())

        self.df[self.timestamp_col] = pd.to_datetime(self.df[self.timestamp_col], errors="coerce")
        self.df[self.target_col] = pd.to_numeric(self.df[self.target_col], errors="coerce")
        self.df[self.image_path_col] = self.df[self.image_path_col].apply(self._normalize_image_path)

        self.df = (
            self.df.dropna(subset=[self.timestamp_col])
            .sort_values(self.timestamp_col)
            .reset_index(drop=True)
        )
        self.stats["rows_after_time_clean"] = int(len(self.df))
        self.stats["time_clean_removed"] = int(self.stats["raw_rows"] - self.stats["rows_after_time_clean"])

        self.df["timestamp_minute"] = self.df[self.timestamp_col].dt.floor("min")
        before_dedup = len(self.df)
        self.df = self.df.drop_duplicates(subset=["timestamp_minute"], keep="last").reset_index(drop=True)
        self.stats["dropped_duplicate_minutes"] = int(before_dedup - len(self.df))
        self.stats["unique_minutes"] = int(len(self.df))

        self.black_image = torch.zeros(3, self.transform.image_height, self.transform.image_width, dtype=torch.float32)

        self._prepare_image_flags()
        self._log_dataset_overview()

        self.windows: List[Dict[str, object]] = []
        self._build_windows()
        self.stats["valid_windows"] = int(len(self.windows))
        self._log_window_summary()
        if not self.windows:
            raise ValueError(f"未在 {self.csv_path} 中构建出任何有效样本窗口")

    def _log(self, level: str, message: str, *args) -> None:
        if self.logger is None:
            return
        getattr(self.logger, level)(f"[{self.split_name}] " + message, *args)

    def _append_example(self, key: str, text: str, limit: int = 8) -> None:
        if len(self.examples[key]) < limit:
            self.examples[key].append(text)

    @staticmethod
    def _normalize_image_path(value) -> Optional[str]:
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
        if value is None:
            return None
        value = str(value).strip()
        if value == "" or value.lower() in {"nan", "none", "null", "<na>"}:
            return None
        return value

    def _path_exists(self, path: Optional[str]) -> bool:
        path = self._normalize_image_path(path)
        if path is None:
            return False
        if path not in self.path_exists_cache:
            try:
                self.path_exists_cache[path] = Path(path).exists()
            except Exception:
                self.path_exists_cache[path] = False
        return self.path_exists_cache[path]

    def _prepare_image_flags(self) -> None:
        raw_paths: List[Optional[str]] = [self._normalize_image_path(v) for v in self.df[self.image_path_col].tolist()]
        self.df[self.image_path_col] = raw_paths
        exists_flags: List[bool] = []
        nonmissing_but_not_exists = 0
        for path in raw_paths:
            exists = self._path_exists(path)
            exists_flags.append(exists)
            if path is not None and not exists:
                nonmissing_but_not_exists += 1
        self.df["image_exists"] = exists_flags
        self.stats["rows_missing_image_after_clean"] = int(sum(path is None for path in raw_paths))
        self.stats["rows_nonmissing_but_not_exists"] = int(nonmissing_but_not_exists)
        self.stats["rows_with_existing_image"] = int(sum(exists_flags))
        self.stats["rows_without_existing_image"] = int(len(exists_flags) - sum(exists_flags))

    def _log_dataset_overview(self) -> None:
        self._log(
            "info",
            "CSV读取完成: raw_rows=%d, missing(timestamp=%d,target=%d,image_path=%d), after_time_clean=%d, time_clean_removed=%d, unique_minutes=%d, dropped_duplicate_minutes=%d",
            self.stats["raw_rows"],
            self.stats["raw_missing_timestamp"],
            self.stats["raw_missing_target"],
            self.stats["raw_missing_image_path"],
            self.stats["rows_after_time_clean"],
            self.stats["time_clean_removed"],
            self.stats["unique_minutes"],
            self.stats["dropped_duplicate_minutes"],
        )
        self._log(
            "info",
            "缺图统计: rows_missing_image_after_clean=%d, rows_nonmissing_but_not_exists=%d, rows_with_existing_image=%d, rows_without_existing_image=%d, keep_all_missing_windows=%s",
            self.stats["rows_missing_image_after_clean"],
            self.stats["rows_nonmissing_but_not_exists"],
            self.stats["rows_with_existing_image"],
            self.stats["rows_without_existing_image"],
            str(self.keep_all_missing_windows),
        )
        if len(self.df) > 0:
            self._log(
                "info",
                "时间范围: %s -> %s",
                str(self.df[self.timestamp_col].iloc[0]),
                str(self.df[self.timestamp_col].iloc[-1]),
            )
        minute_series = self.df["timestamp_minute"]
        deltas = minute_series.diff().dropna()
        if len(deltas) > 0:
            delta_counts = deltas.value_counts().head(8)
            delta_desc = ", ".join([f"{str(k)}:{int(v)}" for k, v in delta_counts.items()])
            self._log("info", "相邻分钟间隔Top8: %s", delta_desc)
            expected_delta = pd.Timedelta(minutes=self.sampling_interval_minutes)
            exact_match_count = int((deltas == expected_delta).sum())
            self._log(
                "info",
                "目标采样间隔=%s, 相邻记录中恰好匹配该间隔的数量=%d / %d",
                str(expected_delta),
                exact_match_count,
                int(len(deltas)),
            )

    def _build_windows(self) -> None:
        timestamps = self.df[self.timestamp_col].tolist()
        minute_keys = self.df["timestamp_minute"].tolist()
        targets = pd.to_numeric(self.df[self.target_col], errors="coerce").tolist()
        target_valid = self.df[self.target_col].notna().tolist()
        image_exists = self.df["image_exists"].tolist()
        minute_to_index = {minute_key: idx for idx, minute_key in enumerate(minute_keys)}
        interval_delta = pd.Timedelta(minutes=self.sampling_interval_minutes)

        self.stats["anchors_total"] = int(len(minute_keys))
        self.stats["anchors_with_valid_target"] = int(sum(target_valid))
        for anchor_idx, anchor_minute in enumerate(minute_keys):
            if not target_valid[anchor_idx]:
                self.stats["windows_dropped_missing_anchor_target"] += 1
                continue
            selected_indices: List[int] = []
            missing_required = False
            missing_minute = None
            for offset in range(self.sequence_length - 1, -1, -1):
                required_minute = anchor_minute - offset * interval_delta
                matched_idx = minute_to_index.get(required_minute)
                if matched_idx is None:
                    missing_required = True
                    missing_minute = required_minute
                    break
                selected_indices.append(matched_idx)

            if missing_required:
                self.stats["windows_dropped_missing_required_minutes"] += 1
                self._append_example(
                    "missing_required_minutes",
                    f"anchor={anchor_minute}, missing_required_minute={missing_minute}",
                )
                continue

            if (not self.keep_all_missing_windows) and all(not image_exists[idx] for idx in selected_indices):
                self.stats["windows_dropped_all_missing_images"] += 1
                self._append_example(
                    "all_missing_window",
                    f"anchor={anchor_minute}, reason=all_images_missing_in_window",
                )
                continue

            self.windows.append(
                {
                    "selected_indices": tuple(selected_indices),
                    "target": float(targets[anchor_idx]),
                    "start_timestamp": timestamps[selected_indices[0]],
                    "end_timestamp": timestamps[anchor_idx],
                }
            )

    def _log_window_summary(self) -> None:
        max_possible = max(0, self.stats["unique_minutes"] - self.sequence_length + 1)
        self._log(
            "info",
            "窗口构建完成: sequence_length=%d, sampling_interval_minutes=%d, anchors_total=%d, anchors_with_valid_target=%d, theoretical_max_if_continuous=%d, valid_windows=%d",
            self.sequence_length,
            self.sampling_interval_minutes,
            self.stats["anchors_total"],
            self.stats["anchors_with_valid_target"],
            max_possible,
            self.stats["valid_windows"],
        )
        self._log(
            "info",
            "窗口损失统计: dropped_missing_anchor_target=%d, dropped_missing_required_minutes=%d, dropped_all_missing_images=%d",
            self.stats["windows_dropped_missing_anchor_target"],
            self.stats["windows_dropped_missing_required_minutes"],
            self.stats["windows_dropped_all_missing_images"],
        )
        if self.examples["missing_required_minutes"]:
            self._log("info", "缺失关键时间点示例: %s", " | ".join(self.examples["missing_required_minutes"][:5]))
        if self.examples["all_missing_window"]:
            self._log("info", "全缺图窗口示例: %s", " | ".join(self.examples["all_missing_window"][:5]))

    def __len__(self) -> int:
        return len(self.windows)

    def _cache_get(self, path: str) -> Optional[torch.Tensor]:
        if not self.cache_images_in_memory:
            return None
        tensor = self.image_cache.get(path)
        if tensor is None:
            return None
        return tensor

    def _cache_put(self, path: str, tensor: torch.Tensor) -> None:
        if not self.cache_images_in_memory or self.image_cache_size <= 0:
            return
        if path in self.image_cache:
            return
        self.image_cache[path] = tensor
        self.image_cache_order.append(path)
        while len(self.image_cache_order) > self.image_cache_size:
            old_key = self.image_cache_order.pop(0)
            self.image_cache.pop(old_key, None)

    def _read_path_to_tensor(self, path: str) -> torch.Tensor:
        cached = self._cache_get(path)
        if cached is not None:
            return cached

        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        self._cache_put(path, tensor)
        return tensor

    def _load_image_or_placeholder(self, path: Optional[str]) -> Tuple[torch.Tensor, float]:
        path = self._normalize_image_path(path)
        if path is None or not self._path_exists(path):
            self.runtime_stats["runtime_missing_placeholder"] += 1
            return self.black_image.clone(), 0.0
        try:
            tensor = self._read_path_to_tensor(path)
            self.runtime_stats["runtime_exact_ok"] += 1
            return tensor, 1.0
        except (FileNotFoundError, OSError, UnidentifiedImageError, ValueError):
            self.runtime_stats["runtime_unreadable_placeholder"] += 1
            return self.black_image.clone(), 0.0

    def __getitem__(self, index: int) -> Optional[Dict[str, object]]:
        item = self.windows[index]
        selected_indices: Sequence[int] = item["selected_indices"]
        frames: List[torch.Tensor] = []
        frame_mask: List[float] = []

        for idx in selected_indices:
            raw_path = self.df.iloc[idx][self.image_path_col]
            tensor, valid_flag = self._load_image_or_placeholder(raw_path)
            frames.append(tensor)
            frame_mask.append(valid_flag)

        images = torch.stack(frames, dim=0)
        mask = torch.tensor(frame_mask, dtype=torch.float32)
        target = torch.tensor(item["target"], dtype=torch.float32)
        return {
            "images": images,
            "mask": mask,
            "target": target,
            "start_timestamp": str(item["start_timestamp"]),
            "end_timestamp": str(item["end_timestamp"]),
        }

    def get_targets_array(self) -> np.ndarray:
        return np.asarray([item["target"] for item in self.windows], dtype=np.float32)


class StandardTargetScaler:
    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean = float(mean)
        self.std = float(std) if float(std) > 1e-12 else 1.0

    def transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor - self.mean) / self.std

    def inverse_transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor * self.std + self.mean

    def state_dict(self) -> Dict[str, float]:
        return {"type": "standard", "mean": self.mean, "std": self.std}


class IdentityTargetScaler:
    def transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def inverse_transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def state_dict(self) -> Dict[str, float]:
        return {"type": "none", "mean": 0.0, "std": 1.0}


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

    package_name = "cdaencoder_runtime_pkg"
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


def build_optimizer(model: nn.Module, training_cfg: Dict[str, object]):
    optimizer_name = str(training_cfg.get("optimizer", "adamw")).lower()
    lr = float(training_cfg.get("lr", 1e-3))
    weight_decay = float(training_cfg.get("weight_decay", 0.0))

    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        momentum = float(training_cfg.get("momentum", 0.9))
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, training_cfg: Dict[str, object], total_epochs: int):
    scheduler_name = str(training_cfg.get("scheduler", "none")).lower()
    min_lr = float(training_cfg.get("min_lr", 1e-6))

    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(total_epochs)),
            eta_min=min_lr,
        )
    if scheduler_name == "step":
        step_size = int(training_cfg.get("step_size", 10))
        gamma = float(training_cfg.get("gamma", 0.1))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, step_size), gamma=gamma)
    return None


def build_criterion(training_cfg: Dict[str, object], device: torch.device, logger: logging.Logger):
    loss_name = str(training_cfg.get("loss", "mse")).lower()
    if loss_name == "huber" and is_npu_device(device):
        logger.warning("HuberLoss 在当前 NPU 后端可能回退到 CPU，已自动切换为 MSELoss")
        loss_name = "mse"
    if loss_name == "mae" or loss_name == "l1":
        return nn.L1Loss()
    if loss_name == "huber":
        huber_delta = float(training_cfg.get("huber_delta", 1.0))
        return nn.HuberLoss(delta=huber_delta)
    return nn.MSELoss()


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    y_max = max(float(np.max(y_true)), 1e-12)
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "nrmse": float(rmse / y_max),
        "nmae": float(mae / y_max),
        "y_max": float(y_max),
    }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    target_scaler,
    logger: logging.Logger,
    split_name: str,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    model.eval()
    all_targets: List[np.ndarray] = []
    all_predictions: List[np.ndarray] = []
    all_rows: List[Dict[str, object]] = []
    start_time = time.perf_counter()
    dropped_batches = 0

    for batch in data_loader:
        if batch is None:
            dropped_batches += 1
            continue
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        pred_scaled = model(images, mask=masks)
        pred = target_scaler.inverse_transform_tensor(pred_scaled)

        targets_np = targets.detach().cpu().numpy()
        predictions_np = pred.detach().cpu().numpy()
        all_targets.append(targets_np)
        all_predictions.append(predictions_np)

        for i in range(len(targets_np)):
            all_rows.append(
                {
                    "start_timestamp": batch["start_timestamp"][i],
                    "end_timestamp": batch["end_timestamp"][i],
                    "target": float(targets_np[i]),
                    "prediction": float(predictions_np[i]),
                }
            )

    if not all_targets:
        raise RuntimeError(f"{split_name} 阶段所有 batch 都被丢弃，无法评估")

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_predictions, axis=0)
    metrics = calculate_metrics(y_true, y_pred)
    logger.info(
        "%s 完成: samples=%d, dropped_batches=%d, MAE=%.6f, MSE=%.6f, RMSE=%.6f, NRMSE=%.6f, NMAE=%.6f, y_max=%.6f, 耗时=%.2fs",
        split_name,
        len(y_true),
        dropped_batches,
        metrics["mae"],
        metrics["mse"],
        metrics["rmse"],
        metrics["nrmse"],
        metrics["nmae"],
        metrics["y_max"],
        time.perf_counter() - start_time,
    )
    return metrics, pd.DataFrame(all_rows)


def collate_skip_none(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return default_collate(batch)


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer,
    criterion,
    device: torch.device,
    grad_scaler,
    target_scaler,
    clip_grad_norm: Optional[float],
    print_freq: int,
    logger: logging.Logger,
    epoch: int,
    autocast_context,
    profile_sync_timing: bool,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    seen_samples = 0
    processed_steps = 0
    dropped_batches = 0
    data_time_sum = 0.0
    compute_time_sum = 0.0
    epoch_start = time.perf_counter()
    loop_end = time.perf_counter()

    for step, batch in enumerate(data_loader, start=1):
        data_time = time.perf_counter() - loop_end

        if batch is None:
            dropped_batches += 1
            loop_end = time.perf_counter()
            if step % max(1, int(print_freq)) == 0:
                logger.warning("Epoch[%d] Step[%d/%d] 当前 batch 全部因坏图被丢弃", epoch, step, len(data_loader))
            continue

        data_time_sum += data_time
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        targets_scaled = target_scaler.transform_tensor(targets)
        masks = batch["mask"].to(device, non_blocking=True)

        if profile_sync_timing:
            synchronize_device(device)
        compute_start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with autocast_context():
            masks = batch["mask"].to(device, non_blocking=True)
            predictions_scaled = model(images, mask=masks)
            loss = criterion(predictions_scaled, targets_scaled)

        grad_scaler.scale(loss).backward()
        if clip_grad_norm is not None and float(clip_grad_norm) > 0:
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad_norm))
        grad_scaler.step(optimizer)
        grad_scaler.update()

        if profile_sync_timing:
            synchronize_device(device)
        compute_time = time.perf_counter() - compute_start
        compute_time_sum += compute_time
        processed_steps += 1

        batch_size = int(images.size(0))
        batch_frames = int(images.size(0) * images.size(1))
        step_total = max(data_time + compute_time, 1e-12)
        running_loss += float(loss.item()) * batch_size
        seen_samples += batch_size
        loop_end = time.perf_counter()

        if step % max(1, int(print_freq)) == 0 or step == len(data_loader):
            logger.info(
                "Epoch[%d] Step[%d/%d] loss=%.6f avg_loss=%.6f data_time=%.3fs compute_time=%.3fs samples/s=%.2f frames/s=%.2f",
                epoch,
                step,
                len(data_loader),
                float(loss.item()),
                running_loss / max(seen_samples, 1),
                data_time,
                compute_time,
                batch_size / step_total,
                batch_frames / step_total,
            )

    if processed_steps == 0:
        raise RuntimeError("当前 epoch 没有任何有效 batch 被训练，请检查图像路径与候选替代逻辑")

    epoch_loss = running_loss / max(seen_samples, 1)
    avg_data_time = data_time_sum / max(processed_steps, 1)
    avg_compute_time = compute_time_sum / max(processed_steps, 1)
    elapsed = time.perf_counter() - epoch_start
    logger.info(
        "Epoch[%d] 训练完成: avg_loss=%.6f avg_data_time=%.3fs avg_compute_time=%.3fs dropped_batches=%d epoch_time=%.2fs",
        epoch,
        epoch_loss,
        avg_data_time,
        avg_compute_time,
        dropped_batches,
        elapsed,
    )
    return {
        "train_loss": epoch_loss,
        "avg_data_time": avg_data_time,
        "avg_compute_time": avg_compute_time,
        "dropped_batches": dropped_batches,
        "epoch_time": elapsed,
    }


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool,
    prefetch_factor: int,
) -> DataLoader:
    effective_num_workers = max(0, int(num_workers))
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=effective_num_workers,
        pin_memory=bool(pin_memory),
        persistent_workers=bool(effective_num_workers > 0),
        drop_last=False,
        collate_fn=collate_skip_none,
    )
    if effective_num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(2, int(prefetch_factor))
    return DataLoader(**loader_kwargs)


def save_json(data: Dict[str, object], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer,
    scheduler,
    train_cfg: Dict[str, object],
    model_cfg: Dict[str, object],
    data_cfg: Dict[str, object],
    target_scaler,
    best_val_rmse: float,
    history: List[Dict[str, object]],
) -> None:
    ensure_dir(path.parent)
    checkpoint = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "training_cfg": train_cfg,
        "model_cfg": model_cfg,
        "data_cfg": data_cfg,
        "target_scaler": target_scaler.state_dict(),
        "best_val_rmse": float(best_val_rmse),
        "history": history,
    }
    torch.save(checkpoint, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CDAEncoder for minute-aligned GHI forecasting")
    parser.add_argument("--config", type=str, default="train.yaml", help="训练配置文件路径")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    config_path = resolve_path(script_dir, args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log_dir = resolve_path(script_dir, cfg["paths"]["log_dir"])
    log_file = log_dir / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logger = setup_logger(log_file)

    total_start = time.perf_counter()
    logger.info("开始训练, 配置文件: %s", config_path)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    logger.info("随机种子: %d", seed)
    logger.info("使用设备: %s", device)
    logger.info("torch_npu 导入状态: %s", "success" if torch_npu is not None else "failed_or_not_installed")

    paths_cfg = cfg["paths"]
    train_csv = resolve_path(script_dir, paths_cfg["train_csv"])
    val_csv = resolve_path(script_dir, paths_cfg["val_csv"])
    model_dir = resolve_path(script_dir, paths_cfg["model_dir"])
    result_dir = resolve_path(script_dir, paths_cfg["result_dir"])
    ensure_dir(model_dir)
    ensure_dir(result_dir)

    data_cfg = dict(cfg["data"])
    model_cfg = cfg["model"]
    training_cfg = cfg["training"]
    save_cfg = cfg["save"]

    history_minutes = int(data_cfg["history_minutes"])
    forecast_horizon_minutes = int(data_cfg.get("forecast_horizon_minutes", 15))
    sampling_interval_minutes = int(data_cfg["sampling_interval_minutes"])
    if history_minutes % sampling_interval_minutes != 0:
        raise ValueError("history_minutes 必须能被 sampling_interval_minutes 整除")
    sequence_length = history_minutes // sampling_interval_minutes
    if sequence_length <= 0:
        raise ValueError("sequence_length 必须大于 0")
    data_cfg["sequence_length"] = int(sequence_length)

    logger.info(
        "时间模式: history_minutes=%d, forecast_horizon_minutes=%d, sampling_interval_minutes=%d, sequence_length=%d",
        history_minutes,
        forecast_horizon_minutes,
        sampling_interval_minutes,
        sequence_length,
    )
    logger.info("缺图策略: black_image_with_mask, keep_all_missing_windows=%s", str(bool(data_cfg.get("keep_all_missing_windows", True))))

    transform = SimpleImageTransform(
        image_height=int(data_cfg["image_height"]),
        image_width=int(data_cfg["image_width"]),
        normalize=bool(data_cfg.get("normalize_images", False)),
    )

    data_start = time.perf_counter()
    train_dataset = MinuteAlignedWindowDataset(
        csv_path=train_csv,
        sequence_length=sequence_length,
        sampling_interval_minutes=sampling_interval_minutes,
        forecast_horizon_minutes=forecast_horizon_minutes,
        timestamp_col=data_cfg["timestamp_col"],
        image_path_col=data_cfg["image_path_col"],
        target_col=data_cfg["target_col"],
        transform=transform,
        cache_images_in_memory=bool(data_cfg.get("cache_images_in_memory", False)),
        image_cache_size=int(data_cfg.get("image_cache_size", 0)),
        logger=logger,
        split_name="train",
        keep_all_missing_windows=bool(data_cfg.get("keep_all_missing_windows", True)),
    )
    val_dataset = MinuteAlignedWindowDataset(
        csv_path=val_csv,
        sequence_length=sequence_length,
        sampling_interval_minutes=sampling_interval_minutes,
        forecast_horizon_minutes=forecast_horizon_minutes,
        timestamp_col=data_cfg["timestamp_col"],
        image_path_col=data_cfg["image_path_col"],
        target_col=data_cfg["target_col"],
        transform=transform,
        cache_images_in_memory=bool(data_cfg.get("cache_images_in_memory", False)),
        image_cache_size=int(data_cfg.get("image_cache_size", 0)),
        logger=logger,
        split_name="val",
        keep_all_missing_windows=bool(data_cfg.get("keep_all_missing_windows", True)),
    )
    logger.info(
        "数据集构建完成: train_windows=%d, val_windows=%d, dropped_duplicate_minutes(train=%d, val=%d), 耗时=%.2fs",
        len(train_dataset),
        len(val_dataset),
        train_dataset.stats["dropped_duplicate_minutes"],
        val_dataset.stats["dropped_duplicate_minutes"],
        time.perf_counter() - data_start,
    )

    if str(training_cfg.get("target_normalization", "standard")).lower() == "standard":
        train_targets = train_dataset.get_targets_array()
        target_scaler = StandardTargetScaler(float(train_targets.mean()), float(train_targets.std()))
        logger.info("目标值标准化启用: mean=%.6f, std=%.6f", target_scaler.mean, target_scaler.std)
    else:
        target_scaler = IdentityTargetScaler()
        logger.info("目标值标准化关闭")

    pin_memory = resolve_pin_memory(device, bool(training_cfg.get("pin_memory", True)))
    num_workers = int(training_cfg.get("num_workers", 4))
    prefetch_factor = int(training_cfg.get("prefetch_factor", 2))
    train_shuffle = bool(training_cfg.get("train_shuffle", False))
    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=int(training_cfg["batch_size"]),
        num_workers=num_workers,
        shuffle=train_shuffle,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )
    val_loader = build_dataloader(
        dataset=val_dataset,
        batch_size=8,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )
    logger.info(
        "DataLoader 构建完成: pin_memory=%s, num_workers=%d, prefetch_factor=%d, train_shuffle=%s, cache_images_in_memory=%s, image_cache_size=%d",
        pin_memory,
        num_workers,
        prefetch_factor,
        train_shuffle,
        bool(data_cfg.get("cache_images_in_memory", False)),
        int(data_cfg.get("image_cache_size", 0)),
    )

    model_start = time.perf_counter()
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
    model.to(device)
    logger.info("模型构建完成，耗时=%.2fs", time.perf_counter() - model_start)

    optimizer = build_optimizer(model, training_cfg)
    scheduler = build_scheduler(optimizer, training_cfg, total_epochs=int(training_cfg["epochs"]))
    criterion = build_criterion(training_cfg, device, logger)

    enable_amp = bool(training_cfg.get("enable_amp", True))
    logger.info("优化器: %s", optimizer.__class__.__name__)
    logger.info("损失函数: %s", criterion.__class__.__name__)
    logger.info("学习率调度器: %s", scheduler.__class__.__name__ if scheduler is not None else "None")
    logger.info("AMP: %s", enable_amp)

    if enable_amp and getattr(device, "type", "") in {"cuda", "npu"}:
        torch_grad_scaler = torch.amp.GradScaler(device.type)
        autocast_context = lambda: torch.autocast(device_type=device.type, dtype=torch.float16)
    else:
        torch_grad_scaler = NullScaler()
        autocast_context = lambda: contextlib.nullcontext()

    best_val_rmse = math.inf
    best_epoch = -1
    epochs_without_improve = 0
    history: List[Dict[str, object]] = []
    patience = int(training_cfg.get("early_stopping_patience", 10))
    best_ckpt_path = model_dir / str(save_cfg.get("best_checkpoint_name", "checkpoint_best.pth"))
    last_ckpt_path = model_dir / str(save_cfg.get("last_checkpoint_name", "checkpoint_last.pth"))

    for epoch in range(1, int(training_cfg["epochs"]) + 1):
        logger.info("=" * 80)
        logger.info("开始 Epoch %d / %d", epoch, int(training_cfg["epochs"]))

        train_stats = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_scaler=torch_grad_scaler,
            target_scaler=target_scaler,
            clip_grad_norm=training_cfg.get("clip_grad_norm", None),
            print_freq=int(training_cfg.get("print_freq", 20)),
            logger=logger,
            epoch=epoch,
            autocast_context=autocast_context,
            profile_sync_timing=bool(training_cfg.get("profile_sync_timing", True)),
        )

        val_metrics, _ = evaluate_loader(
            model=model,
            data_loader=val_loader,
            device=device,
            target_scaler=target_scaler,
            logger=logger,
            split_name="Val",
        )

        current_lr = float(optimizer.param_groups[0]["lr"])
        history_row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_stats["train_loss"],
            "train_avg_data_time": train_stats["avg_data_time"],
            "train_avg_compute_time": train_stats["avg_compute_time"],
            "train_dropped_batches": train_stats["dropped_batches"],
            "val_mae": val_metrics["mae"],
            "val_mse": val_metrics["mse"],
            "val_rmse": val_metrics["rmse"],
            "val_nrmse": val_metrics["nrmse"],
            "val_nmae": val_metrics["nmae"],
            "val_y_max": val_metrics["y_max"],
        }
        history.append(history_row)

        save_checkpoint(
            path=last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_cfg=training_cfg,
            model_cfg=model_cfg,
            data_cfg=data_cfg,
            target_scaler=target_scaler,
            best_val_rmse=best_val_rmse,
            history=history,
        )

        improved = val_metrics["rmse"] < best_val_rmse
        if improved:
            best_val_rmse = float(val_metrics["rmse"])
            best_epoch = epoch
            epochs_without_improve = 0
            save_checkpoint(
                path=best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_cfg=training_cfg,
                model_cfg=model_cfg,
                data_cfg=data_cfg,
                target_scaler=target_scaler,
                best_val_rmse=best_val_rmse,
                history=history,
            )
            logger.info("保存新的最优模型: %s (best_val_rmse=%.6f)", best_ckpt_path, best_val_rmse)
        else:
            epochs_without_improve += 1
            logger.info(
                "Val RMSE 未提升: current=%.6f, best=%.6f, patience=%d/%d",
                val_metrics["rmse"],
                best_val_rmse,
                epochs_without_improve,
                patience,
            )

        if scheduler is not None:
            scheduler.step()

        if patience > 0 and epochs_without_improve >= patience:
            logger.info("触发早停: 连续 %d 个 epoch 验证集指标未提升", patience)
            break

    history_df = pd.DataFrame(history)
    history_path = result_dir / str(save_cfg.get("train_history_name", "train_history.csv"))
    history_df.to_csv(history_path, index=False, encoding="utf-8")

    summary = {
        "config_path": str(config_path),
        "log_file": str(log_file),
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "num_train_windows": int(len(train_dataset)),
        "num_val_windows": int(len(val_dataset)),
        "best_epoch": int(best_epoch),
        "best_val_rmse": float(best_val_rmse),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "total_epochs_ran": int(len(history)),
        "total_time_sec": float(time.perf_counter() - total_start),
        "train_dataset_stats": train_dataset.stats,
        "val_dataset_stats": val_dataset.stats,
    }
    save_json(summary, result_dir / str(save_cfg.get("summary_name", "train_summary.json")))

    if history:
        best_row = min(history, key=lambda x: x["val_rmse"])
        best_metrics = {
            "best_epoch": int(best_row["epoch"]),
            "val_mae": float(best_row["val_mae"]),
            "val_mse": float(best_row["val_mse"]),
            "val_rmse": float(best_row["val_rmse"]),
            "val_nrmse": float(best_row["val_nrmse"]),
            "val_nmae": float(best_row["val_nmae"]),
        }
        save_json(best_metrics, result_dir / str(save_cfg.get("best_val_metrics_name", "best_val_metrics.json")))

    logger.info("训练流程结束，总耗时 %.2fs", time.perf_counter() - total_start)
    logger.info("训练历史已保存: %s", history_path)
    logger.info("最佳模型: %s", best_ckpt_path)
    logger.info("最后模型: %s", last_ckpt_path)


if __name__ == "__main__":
    main()
