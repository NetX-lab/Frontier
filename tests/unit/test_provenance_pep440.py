"""Tests for pure-stdlib PEP-440 parser and comparator parity against packaging."""

from __future__ import annotations

import itertools

from packaging.version import InvalidVersion as OracleInvalidVersion
from packaging.version import Version as OracleVersion
import pytest

from frontier.provenance.pep440 import (
    InvalidVersion,
    Pep440Bound,
    Pep440Version,
    has_local_tag_prefix,
    parse_version,
    version_in_range,
    versions_equal,
)


VALID_PEP440_SAMPLES = (
    "0",
    "0.0.0",
    "1",
    "1.0",
    "1.0.0",
    "0.10.2",
    "0.28.0",
    "0.1.dev22912+g8224bb82f",
    "0.1.dev22912+G8224BB82F",
    "0.1.dev22912",
    "0.6.16.post3",
    "2.7.0",
    "2.7.0+cu128",
    "2.8.0+rocm6.3",
    "2.13.0+cu130",
    "v1.2.3",
    "  1.2.3  ",
    "0!1.0",
    "1!0.1",
    "2!0.0.1",
    "1.0.dev",
    "1.0.dev0",
    "1.0-dev3",
    "1.0a",
    "1.0a0",
    "1.0alpha1",
    "1.0.b-2",
    "1.0_c_3",
    "1.0pre1",
    "1.0preview4",
    "1.0rc0",
    "1.0-rc.2",
    "1.0a1.post2.dev3",
    "1.0-0",
    "1.0-1",
    "1.0.post",
    "1.0.post0",
    "1.0_r_2",
    "1.0-rev1",
    "1.0.post1+cu_12-8.a",
    "1.0+a",
    "1.0+b",
    "1.0+0",
    "1.0+01",
    "1.0+1.a",
    "1.0+1.0",
    "1!2.3.4a5.post6.dev7+cu130.01.a",
)


@pytest.mark.parametrize("raw", VALID_PEP440_SAMPLES)
def test_pep440_parsing_and_normalization_match_packaging_oracle(raw: str) -> None:
    ours = parse_version(raw)
    oracle = OracleVersion(raw)

    assert str(ours) == str(oracle)
    assert ours.epoch == oracle.epoch
    assert ours.release == oracle.release
    assert ours.pre == oracle.pre
    assert ours.post == oracle.post
    assert ours.dev == oracle.dev
    assert ours.local == oracle.local
    assert ours.public == oracle.public
    assert ours.base_version == oracle.base_version
    assert ours.major == oracle.major
    assert ours.minor == oracle.minor
    assert ours.micro == oracle.micro
    assert ours.is_prerelease == oracle.is_prerelease
    assert ours.is_postrelease == oracle.is_postrelease
    assert ours.is_devrelease == oracle.is_devrelease
    assert parse_version(ours) is ours


def test_pep440_pairwise_ordering_and_hashing_match_packaging_oracle() -> None:
    ordered_samples = (
        "0.0.0",
        "0.1.dev22912",
        "0.1.dev22912+g000000000",
        "0.1.dev22912+g8224bb82f",
        "0.1.dev22912+G8224BB82F",
        "0.10.2",
        "0.10.2.0",
        "0.10.2+cu128",
        "0.28.0",
        "1.0.dev0",
        "1.0.dev1",
        "1.0a0",
        "1.0alpha1",
        "1.0a2.dev1",
        "1.0a2",
        "1.0b1",
        "1.0c1",
        "1.0rc1",
        "1.0",
        "1.0.0",
        "1.0+a",
        "1.0+b",
        "1.0+cu128",
        "1.0+rocm6.3",
        "1.0+0",
        "1.0+01",
        "1.0+1.a",
        "1.0+1.0",
        "1.0-0",
        "1.0.post0",
        "1.0.post1.dev0",
        "1.0.post1",
        "1.0.post1+cu128",
        "2.7.0",
        "2.7.0+cu128",
        "2.9.0",
        "2.13.0+cu130",
        "1!0.1",
    )

    ours_list = [Pep440Version(s) for s in ordered_samples]
    oracle_list = [OracleVersion(s) for s in ordered_samples]

    assert [str(v) for v in sorted(ours_list)] == [str(v) for v in sorted(oracle_list)]

    for (our_a, ora_a), (our_b, ora_b) in itertools.product(
        zip(ours_list, oracle_list), repeat=2
    ):
        assert (our_a < our_b) is (ora_a < ora_b), (our_a, our_b)
        assert (our_a <= our_b) is (ora_a <= ora_b), (our_a, our_b)
        assert (our_a == our_b) is (ora_a == ora_b), (our_a, our_b)
        assert (our_a != our_b) is (ora_a != ora_b), (our_a, our_b)
        assert (our_a >= our_b) is (ora_a >= ora_b), (our_a, our_b)
        assert (our_a > our_b) is (ora_a > ora_b), (our_a, our_b)
        if our_a == our_b:
            assert hash(our_a) == hash(our_b)


@pytest.mark.parametrize(
    "invalid",
    (
        "",
        "   ",
        "1..2",
        ".1",
        "1.",
        "1.0+",
        "1.0+a..b",
        "1.0+!",
        "1.0+a_b.",
        "foo",
        "1.0.dev1.post1",
        "1.0a1b2",
        "-1",
        "1.0+²",
        "²",
        "1.0!2.0",
        None,
        123,
    ),
)
def test_invalid_versions_rejected_like_packaging(invalid: object) -> None:
    with pytest.raises(OracleInvalidVersion):
        OracleVersion(invalid)  # type: ignore[arg-type]
    with pytest.raises(InvalidVersion):
        Pep440Version(invalid)  # type: ignore[arg-type]


def test_local_segments_are_preserved_without_public_stripping() -> None:
    step5 = Pep440Version("0.1.dev22912+g8224bb82f")
    stripped = Pep440Version("0.1.dev22912")
    different_commit = Pep440Version("0.1.dev22912+gdeadbeef")

    assert step5.public == stripped.public == "0.1.dev22912"
    assert step5 != stripped
    assert step5 != different_commit
    assert not versions_equal("0.1.dev22912+g8224bb82f", "0.1.dev22912")
    assert not versions_equal("0.1.dev22912+g8224bb82f", "0.1.dev22912+gdeadbeef")
    assert versions_equal("0.1.dev22912+g8224bb82f", "0.1.dev22912+G8224BB82F")
    assert not versions_equal(
        "0.1.dev22912+g8224bb82f",
        "0.1.dev22912+G8224BB82F",
        require_verbatim=True,
    )

    assert not versions_equal("2.8.0+cu128", "2.8.0")
    assert not versions_equal("2.8.0+cu128", "2.8.0+rocm6.3")
    assert has_local_tag_prefix("2.8.0+cu128", "cu")
    assert has_local_tag_prefix("2.8.0+rocm6.3", "rocm")
    assert not has_local_tag_prefix("2.8.0", "cu")


def test_half_open_range_matching_and_local_prefix_filters() -> None:
    for version in ("2.7.0", "2.7.0+cu128", "2.8.5+cu128", "2.8.99"):
        assert version_in_range(version, min_version="2.7.0", max_exclusive="2.9.0")
        assert (
            OracleVersion("2.7.0") <= OracleVersion(version) < OracleVersion("2.9.0")
        )

    for version in ("2.6.9", "2.7.0rc1", "2.9.0", "2.9.0+cu130", "2.10.0"):
        assert not version_in_range(version, min_version="2.7.0", max_exclusive="2.9.0")
        assert not (
            OracleVersion("2.7.0") <= OracleVersion(version) < OracleVersion("2.9.0")
        )

    cuda_bound = Pep440Bound(
        min_version="2.9.0",
        max_exclusive="2.14.0",
        forbidden_local_prefixes=("rocm",),
    )
    assert cuda_bound.matches("2.13.0+cu130")
    assert cuda_bound.matches("2.9.0")
    assert not cuda_bound.matches("2.13.0+rocm6.3")
    assert not cuda_bound.matches("2.8.0+cu128")
    assert not cuda_bound.matches("2.14.0")

    rocm_bound = Pep440Bound(
        min_version="2.7.0",
        required_local_prefixes=("rocm",),
    )
    assert rocm_bound.matches("2.8.0+rocm6.3")
    assert not rocm_bound.matches("2.8.0+cu128")
    assert not rocm_bound.matches("2.8.0")

    with pytest.raises(ValueError, match="Empty PEP-440 bound"):
        Pep440Bound(min_version="2.9.0", max_exclusive="2.9.0")
    with pytest.raises(ValueError, match="Exact PEP-440 bound"):
        Pep440Bound(exact="2.9.0", min_version="2.7.0")
