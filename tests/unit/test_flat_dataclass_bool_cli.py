#!/usr/bin/env python3
"""Regression tests for boolean CLI options built by create_flat_dataclass."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import List

import pytest

from frontier.config.flat_dataclass import create_flat_dataclass


@dataclass
class BoolCliConfig:
    enabled: bool = field(default=False, metadata={"help": "Enable feature."})
    count: int = field(default=1, metadata={"help": "Item count."})
    flags: List[bool] = field(default_factory=lambda: [True, False])


@dataclass
class OuterBoolCliConfig:
    inner: BoolCliConfig = field(default_factory=BoolCliConfig)


def test_create_from_cli_args_parses_boolean_optional_flags(monkeypatch) -> None:
    flat_cls = create_flat_dataclass(OuterBoolCliConfig)

    monkeypatch.setattr(sys, "argv", ["prog"])
    defaults = flat_cls.create_from_cli_args().reconstruct_original_dataclass()
    assert defaults.inner.enabled is False
    assert defaults.inner.count == 1
    assert defaults.inner.flags == [True, False]

    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--bool_cli_config_enabled", "--bool_cli_config_count", "3"],
    )
    enabled = flat_cls.create_from_cli_args().reconstruct_original_dataclass()
    assert enabled.inner.enabled is True
    assert enabled.inner.count == 3

    monkeypatch.setattr(sys, "argv", ["prog", "--no-bool_cli_config_enabled"])
    disabled = flat_cls.create_from_cli_args().reconstruct_original_dataclass()
    assert disabled.inner.enabled is False


def test_create_from_cli_args_parses_list_of_bools_literally(monkeypatch) -> None:
    flat_cls = create_flat_dataclass(OuterBoolCliConfig)

    monkeypatch.setattr(sys, "argv", ["prog", "--bool_cli_config_flags", "False"])
    parsed = flat_cls.create_from_cli_args().reconstruct_original_dataclass()
    assert parsed.inner.flags == [False]

    monkeypatch.setattr(
        sys, "argv", ["prog", "--bool_cli_config_flags", "false", "true", "0", "1"]
    )
    parsed_multi = flat_cls.create_from_cli_args().reconstruct_original_dataclass()
    assert parsed_multi.inner.flags == [False, True, False, True]

    monkeypatch.setattr(sys, "argv", ["prog", "--bool_cli_config_flags", "notabool"])
    with pytest.raises(SystemExit):
        flat_cls.create_from_cli_args()
