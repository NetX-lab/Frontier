"""The I-01 change from the D54 Step reference to checkpoint-derived precision."""

OPERATIONS = frozenset({
    "attn_pre_proj", "attn_post_proj", "mlp_up_proj", "mlp_down_proj",
    "share_expert_up_proj", "share_expert_down_proj",
})
OLD_HASH = "3f6ef3d32d9e2c99450f505dc0246d07729a625fda4d17abd5d42d0d21893d06"
NEW_HASH = "10c7602b15940e67ac7882a927ca9c2b8d0f77eb0d4893b060fbb77fb692c25d"


class PrecisionMismatch(ValueError):
    pass


def update_baseline_rows(rows: list[list[str]]) -> None:
    header = rows[0] if rows else []
    if any(header.count(name) != 1 for name in ("operation", "precision")):
        raise PrecisionMismatch("expected one operation and one precision column")
    operation, precision = header.index("operation"), header.index("precision")
    seen = set()
    for row in rows[1:]:
        if len(row) != len(header):
            raise PrecisionMismatch("invalid column count in baseline precision metadata")
        name = row[operation]
        if name in OPERATIONS:
            if name in seen or row[precision] != "FP8":
                raise PrecisionMismatch(f"expected exactly one FP8 baseline row for {name}")
            row[precision] = "BF16"
            seen.add(name)
    if seen != OPERATIONS:
        raise PrecisionMismatch(f"missing baseline operations: {sorted(OPERATIONS - seen)}")


def update_baseline_metrics(metrics: dict) -> dict:
    quant = metrics.get("quantization_config") if isinstance(metrics, dict) else None
    if not isinstance(quant, dict) or type(quant.get("custom_operation_count")) is not int or quant["custom_operation_count"] != 7:
        raise PrecisionMismatch("expected baseline quantization_config.custom_operation_count = 7")
    if quant.get("config_hash") != OLD_HASH:
        raise PrecisionMismatch(f"expected baseline quantization_config.config_hash = {OLD_HASH}")
    quant.update(custom_operation_count=1, config_hash=NEW_HASH)
    return metrics
