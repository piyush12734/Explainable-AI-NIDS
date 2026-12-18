"""Safe dataset adaptation into the model's canonical 77-feature schema.

Only aliases with equivalent CICFlowMeter semantics are mapped. The adapter
never invents values or substitutes a merely correlated feature.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


# Canonical CICIDS2017 feature -> known equivalent header names found in
# CICFlowMeter exports and common CSV variants (including CICIDS2018).
ALIASES: dict[str, tuple[str, ...]] = {
    "Destination Port": ("Dst Port", "dst_port", "DestinationPort"),
    "Flow Duration": ("Flow Duration", "flow_duration"),
    "Total Fwd Packets": ("Tot Fwd Pkts", "Total Fwd Pkts", "tot_fwd_pkts"),
    "Total Backward Packets": ("Tot Bwd Pkts", "Total Bwd Pkts", "tot_bwd_pkts"),
    "Total Length of Fwd Packets": ("TotLen Fwd Pkts", "Total Length of Fwd Pkts", "totlen_fwd_pkts"),
    "Total Length of Bwd Packets": ("TotLen Bwd Pkts", "Total Length of Bwd Packets", "totlen_bwd_pkts"),
    "Fwd Packet Length Max": ("Fwd Pkt Len Max", "Fwd Pkt Length Max"),
    "Fwd Packet Length Min": ("Fwd Pkt Len Min", "Fwd Pkt Length Min"),
    "Fwd Packet Length Mean": ("Fwd Pkt Len Mean", "Fwd Pkt Length Mean"),
    "Fwd Packet Length Std": ("Fwd Pkt Len Std", "Fwd Pkt Length Std"),
    "Bwd Packet Length Max": ("Bwd Pkt Len Max", "Bwd Pkt Length Max"),
    "Bwd Packet Length Min": ("Bwd Pkt Len Min", "Bwd Pkt Length Min"),
    "Bwd Packet Length Mean": ("Bwd Pkt Len Mean", "Bwd Pkt Length Mean"),
    "Bwd Packet Length Std": ("Bwd Pkt Len Std", "Bwd Pkt Length Std"),
    "Flow Bytes/s": ("Flow Byts/s", "flow_bytes_s"),
    "Flow Packets/s": ("Flow Pkts/s", "flow_packets_s"),
    "FIN Flag Count": ("FIN Flag Cnt",),
    "SYN Flag Count": ("SYN Flag Cnt",),
    "RST Flag Count": ("RST Flag Cnt",),
    "PSH Flag Count": ("PSH Flag Cnt",),
    "ACK Flag Count": ("ACK Flag Cnt",),
    "URG Flag Count": ("URG Flag Cnt",),
    "ECE Flag Count": ("ECE Flag Cnt",),
    "Fwd IAT Total": ("Fwd IAT Tot",),
    "Bwd IAT Total": ("Bwd IAT Tot",),
    "Packet Length Mean": ("Packet Len Mean", "Pkt Len Mean"),
    "Packet Length Std": ("Packet Len Std", "Pkt Len Std"),
    "Packet Length Variance": ("Packet Len Variance", "Pkt Len Var"),
    "Average Packet Size": ("Pkt Size Avg",),
    "Min Packet Length": ("Pkt Len Min", "min packet length"),
    "Max Packet Length": ("Pkt Len Max", "max packet length"),
    "Fwd Packets/s": ("Fwd Pkts/s",),
    "Bwd Packets/s": ("Bwd Pkts/s",),
    "Fwd Header Length": ("Fwd Header Len",),
    "Bwd Header Length": ("Bwd Header Len",),
    "Avg Fwd Segment Size": ("Fwd Seg Size Avg",),
    "Avg Bwd Segment Size": ("Bwd Seg Size Avg",),
    "Fwd Avg Bytes/Bulk": ("Fwd Avg Bytes Bulk", "Fwd Byts/b Avg"),
    "Fwd Avg Packets/Bulk": ("Fwd Avg Pkts Bulk", "Fwd Pkts/b Avg"),
    "Fwd Avg Bulk Rate": ("Fwd Blk Rate Avg",),
    "Bwd Avg Bytes/Bulk": ("Bwd Avg Bytes Bulk", "Bwd Byts/b Avg"),
    "Bwd Avg Packets/Bulk": ("Bwd Avg Pkts Bulk", "Bwd Pkts/b Avg"),
    "Bwd Avg Bulk Rate": ("Bwd Blk Rate Avg",),
    "Subflow Fwd Packets": ("Subflow Fwd Pkts",),
    "Subflow Fwd Bytes": ("Subflow Fwd Byts",),
    "Subflow Bwd Packets": ("Subflow Bwd Pkts",),
    "Subflow Bwd Bytes": ("Subflow Bwd Byts",),
    "Init_Win_bytes_forward": ("Init Fwd Win Byts", "Init_Win_bytes_forward"),
    "Init_Win_bytes_backward": ("Init Bwd Win Byts", "Init_Win_bytes_backward"),
    "act_data_pkt_fwd": ("Act Data Pkt Fwd", "Fwd Act Data Pkts"),
    "min_seg_size_forward": ("Fwd Seg Size Min",),
}


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _dataset_kind(columns: list[str], mapped_count: int) -> tuple[str, str]:
    normed = {_norm(c) for c in columns}
    if {"srcip", "sport", "dstip", "dsport", "sttl", "dttl"}.issubset(normed):
        return "unsw_nb15", "UNSW-NB15 uses a different flow-feature schema; its fields are not interchangeable with CICFlowMeter features."
    if {"flowid", "srcip", "dstip", "timestamp"}.issubset(normed) and mapped_count >= 35:
        return "cicids2018", "CICIDS2018-style CICFlowMeter export detected. Only equivalent feature headers are mapped."
    if mapped_count >= 60:
        return "cicids2017_or_cicflowmeter", "CICIDS2017/CICFlowMeter-compatible feature layout detected."
    return "generic", "Generic CSV detected. Exact/known aliases are mapped; unsupported features are not fabricated."


@dataclass
class AdaptResult:
    dataframe: pd.DataFrame
    dataset_type: str
    mapped_features: list[dict[str, str]]
    missing_features: list[str]
    ignored_columns: list[str]
    message: str

    @property
    def compatible(self) -> bool:
        return not self.missing_features

    def report(self) -> dict[str, Any]:
        return {
            "dataset_type": self.dataset_type,
            "compatible": self.compatible,
            "mapped_feature_count": len(self.mapped_features),
            "required_feature_count": len(self.mapped_features) + len(self.missing_features),
            "missing_features": self.missing_features,
            "mapped_features": self.mapped_features,
            "ignored_columns": self.ignored_columns,
            "message": self.message,
        }


def adapt_dataframe(
    source: pd.DataFrame,
    feature_names: list[str],
    manual_mapping: dict[str, str] | None = None,
) -> AdaptResult:
    """Map a source dataframe to exact model columns; do not impute or guess."""
    if source.empty:
        raise ValueError("CSV contains no data rows")
    manual_mapping = manual_mapping or {}
    invalid_targets = sorted(set(manual_mapping.values()) - set(feature_names))
    if invalid_targets:
        raise ValueError(f"Manual mapping contains unknown model feature(s): {invalid_targets[:5]}")
    unknown_sources = sorted(set(manual_mapping) - set(map(str, source.columns)))
    if unknown_sources:
        raise ValueError(f"Manual mapping refers to missing source column(s): {unknown_sources[:5]}")

    # Source -> canonical target. Explicit mappings take precedence.
    source_to_target: dict[str, str] = dict(manual_mapping)
    target_to_source: dict[str, str] = {target: source_name for source_name, target in manual_mapping.items()}
    if len(target_to_source) != len(manual_mapping):
        raise ValueError("Two source columns cannot map to the same model feature")

    normalized_sources: dict[str, list[str]] = {}
    for col in source.columns:
        normalized_sources.setdefault(_norm(col), []).append(str(col))

    for target in feature_names:
        if target in target_to_source:
            continue
        candidates = (target, *ALIASES.get(target, ()))
        matches: list[str] = []
        for candidate in candidates:
            matches.extend(normalized_sources.get(_norm(candidate), []))
        matches = list(dict.fromkeys(matches))
        # Do not guess when a source file has duplicate semantic aliases.
        matches = [m for m in matches if m not in source_to_target]
        if len(matches) == 1:
            source_to_target[matches[0]] = target
            target_to_source[target] = matches[0]

    mapped_targets = set(target_to_source)
    missing = [name for name in feature_names if name not in mapped_targets]
    dataset_type, message = _dataset_kind(list(map(str, source.columns)), len(mapped_targets))

    mapped = [{"source": target_to_source[name], "target": name} for name in feature_names if name in target_to_source]
    ignored = [str(c) for c in source.columns if str(c) not in source_to_target and _norm(c) not in {"label", "class", "attack", "attackcat", "flowid", "srcip", "dstip", "srcport", "sport", "protocol", "timestamp", "stime", "ltime"}]

    if missing:
        return AdaptResult(pd.DataFrame(), dataset_type, mapped, missing, ignored, message)

    output = pd.DataFrame(index=source.index)
    for target in feature_names:
        source_name = target_to_source[target]
        raw = source[source_name]
        numeric = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & numeric.isna()
        if invalid.any():
            examples = raw[invalid].astype(str).head(3).tolist()
            raise ValueError(f"Source column '{source_name}' mapped to '{target}' contains non-numeric values: {examples}")
        output[target] = numeric.replace([np.inf, -np.inf], np.nan)

    return AdaptResult(output[feature_names], dataset_type, mapped, [], ignored, message)
