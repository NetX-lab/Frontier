"""Pure-stdlib PEP-440 version parser, comparator, and bound matcher.

Preserves local version metadata (such as ``+cu130``, ``+rocm6.3``, or
``+g8224bb82f``) during parsing, formatting, equality, and ordering without
``.public`` stripping.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Tuple, Union


class InvalidVersion(ValueError):
    """Raised when a string does not conform to PEP 440."""


_LETTER_NORMALIZATION = {
    "alpha": "a",
    "beta": "b",
    "c": "rc",
    "pre": "rc",
    "preview": "rc",
    "rev": "post",
    "r": "post",
}

_VERSION_PATTERN = r"""
    v?
    (?a:
        (?:(?P<epoch>[0-9]+)!)?
        (?P<release>[0-9]+(?:\.[0-9]+)*)
        (?P<pre>
            [._-]?
            (?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)
            [._-]?
            (?P<pre_n>[0-9]+)?
        )?
        (?P<post>
            (?:-(?P<post_n1>[0-9]+))
            |
            (?:
                [._-]?
                (?P<post_l>post|rev|r)
                [._-]?
                (?P<post_n2>[0-9]+)?
            )
        )?
        (?P<dev>
            [._-]?
            (?P<dev_l>dev)
            [._-]?
            (?P<dev_n>[0-9]+)?
        )?
    )
    (?a:\+
        (?P<local>
            [a-z0-9]+
            (?:[._-][a-z0-9]+)*
        )
    )?
"""

_VERSION_RE = re.compile(r"\s*" + _VERSION_PATTERN + r"\s*", re.VERBOSE | re.IGNORECASE)
_LOCAL_SPLIT_RE = re.compile(r"[._-]")

_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_PRE_RANK_DEV_ONLY = -1
_PRE_RANK_STABLE = 3
_LOCAL_STR_RANK = -1

LocalSegment = Union[int, str]
LocalTuple = Tuple[LocalSegment, ...]
CmpKey = tuple


def _parse_letter_version(
    letter: str | None, number: str | None
) -> tuple[str, int] | None:
    if letter:
        normalized = _LETTER_NORMALIZATION.get(letter.lower(), letter.lower())
        return normalized, int(number or 0)
    if number:
        return "post", int(number)
    return None


def _parse_local_segments(local: str | None) -> LocalTuple | None:
    if local is None:
        return None
    return tuple(
        int(part) if part.isascii() and part.isdigit() else part.lower()
        for part in _LOCAL_SPLIT_RE.split(local)
    )


def _trim_trailing_zeros(release: tuple[int, ...]) -> tuple[int, ...]:
    end = len(release)
    while end and release[end - 1] == 0:
        end -= 1
    return release[:end]


def _build_cmp_key(
    epoch: int,
    release: tuple[int, ...],
    pre: tuple[str, int] | None,
    post: tuple[str, int] | None,
    dev: tuple[str, int] | None,
    local_segments: LocalTuple | None,
) -> CmpKey:
    trimmed = _trim_trailing_zeros(release)
    if pre is None and post is None and dev is not None:
        pre_rank, pre_n = _PRE_RANK_DEV_ONLY, 0
    elif pre is None:
        pre_rank, pre_n = _PRE_RANK_STABLE, 0
    else:
        pre_rank, pre_n = _PRE_RANK[pre[0]], pre[1]

    post_rank = 0 if post is None else 1
    post_n = 0 if post is None else post[1]
    dev_rank = 1 if dev is None else 0
    dev_n = 0 if dev is None else dev[1]
    suffix = (pre_rank, pre_n, post_rank, post_n, dev_rank, dev_n)

    if local_segments is None:
        return (epoch, trimmed, suffix)

    cmp_local = tuple(
        (seg, "") if isinstance(seg, int) else (_LOCAL_STR_RANK, seg)
        for seg in local_segments
    )
    return (epoch, trimmed, suffix, cmp_local)


class Pep440Version:
    """Pure-stdlib PEP-440 version object preserving full local segments."""

    __slots__ = (
        "_epoch",
        "_release",
        "_pre",
        "_post",
        "_dev",
        "_local_segments",
        "_cmp_key",
        "_raw",
    )

    def __init__(self, version: str) -> None:
        if not isinstance(version, str):
            raise InvalidVersion(f"Invalid version: {version!r}")
        match = _VERSION_RE.fullmatch(version)
        if match is None:
            raise InvalidVersion(f"Invalid version: {version!r}")

        self._raw = version
        self._epoch = int(match.group("epoch")) if match.group("epoch") else 0
        self._release = tuple(int(part) for part in match.group("release").split("."))
        self._pre = _parse_letter_version(match.group("pre_l"), match.group("pre_n"))
        self._post = _parse_letter_version(
            match.group("post_l"), match.group("post_n1") or match.group("post_n2")
        )
        self._dev = _parse_letter_version(match.group("dev_l"), match.group("dev_n"))
        self._local_segments = _parse_local_segments(match.group("local"))
        self._cmp_key = _build_cmp_key(
            self._epoch,
            self._release,
            self._pre,
            self._post,
            self._dev,
            self._local_segments,
        )

    @property
    def raw(self) -> str:
        return self._raw

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def release(self) -> tuple[int, ...]:
        return self._release

    @property
    def pre(self) -> tuple[str, int] | None:
        return self._pre

    @property
    def post(self) -> int | None:
        return self._post[1] if self._post is not None else None

    @property
    def dev(self) -> int | None:
        return self._dev[1] if self._dev is not None else None

    @property
    def local(self) -> str | None:
        if self._local_segments is None:
            return None
        return ".".join(str(seg) for seg in self._local_segments)

    @property
    def local_segments(self) -> LocalTuple:
        return self._local_segments or ()

    @property
    def public(self) -> str:
        text = self.base_version
        if self._pre is not None:
            text += f"{self._pre[0]}{self._pre[1]}"
        if self._post is not None:
            text += f".post{self._post[1]}"
        if self._dev is not None:
            text += f".dev{self._dev[1]}"
        return text

    @property
    def base_version(self) -> str:
        release = ".".join(str(part) for part in self._release)
        return f"{self._epoch}!{release}" if self._epoch else release

    @property
    def is_prerelease(self) -> bool:
        return self._dev is not None or self._pre is not None

    @property
    def is_postrelease(self) -> bool:
        return self._post is not None

    @property
    def is_devrelease(self) -> bool:
        return self._dev is not None

    @property
    def major(self) -> int:
        return self._release[0] if len(self._release) >= 1 else 0

    @property
    def minor(self) -> int:
        return self._release[1] if len(self._release) >= 2 else 0

    @property
    def micro(self) -> int:
        return self._release[2] if len(self._release) >= 3 else 0

    def __str__(self) -> str:
        public = self.public
        if self._local_segments is not None:
            return f"{public}+{self.local}"
        return public

    def __repr__(self) -> str:
        return f"Pep440Version({str(self)!r})"

    def __hash__(self) -> int:
        return hash(self._cmp_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Pep440Version):
            return NotImplemented
        return self._cmp_key == other._cmp_key

    def __ne__(self, other: object) -> bool:
        if not isinstance(other, Pep440Version):
            return NotImplemented
        return self._cmp_key != other._cmp_key

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Pep440Version):
            return NotImplemented
        return self._cmp_key < other._cmp_key

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Pep440Version):
            return NotImplemented
        return self._cmp_key <= other._cmp_key

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Pep440Version):
            return NotImplemented
        return self._cmp_key > other._cmp_key

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Pep440Version):
            return NotImplemented
        return self._cmp_key >= other._cmp_key


def parse_version(version: str | Pep440Version) -> Pep440Version:
    """Parse ``version`` into a ``Pep440Version`` preserving local segments."""
    if isinstance(version, Pep440Version):
        return version
    return Pep440Version(version)


def versions_equal(
    actual: str | Pep440Version,
    expected: str | Pep440Version,
    *,
    require_verbatim: bool = False,
) -> bool:
    """Compare two PEP-440 versions without stripping ``+local`` metadata."""
    actual_ver = parse_version(actual)
    expected_ver = parse_version(expected)
    if actual_ver != expected_ver:
        return False
    if require_verbatim:
        actual_raw = actual.raw if isinstance(actual, Pep440Version) else actual
        expected_raw = expected.raw if isinstance(expected, Pep440Version) else expected
        return actual_raw == expected_raw
    return True


def has_local_tag_prefix(version: str | Pep440Version, prefix: str) -> bool:
    """Return True when the normalized local segment starts with ``prefix``."""
    ver = parse_version(version)
    if ver.local is None:
        return False
    return ver.local.startswith(prefix.lower())


@dataclass(frozen=True)
class Pep440Bound:
    """Version constraint supporting exact equality and ``[min, max_excl)`` bounds."""

    exact: str | None = None
    min_version: str | None = None
    max_exclusive: str | None = None
    required_local_prefixes: tuple[str, ...] = ()
    forbidden_local_prefixes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.exact is not None:
            parse_version(self.exact)
            if self.min_version is not None or self.max_exclusive is not None:
                raise ValueError("Exact PEP-440 bound cannot also set min/max bounds")
        min_v = parse_version(self.min_version) if self.min_version is not None else None
        max_v = parse_version(self.max_exclusive) if self.max_exclusive is not None else None
        if min_v is not None and max_v is not None and min_v >= max_v:
            raise ValueError(
                f"Empty PEP-440 bound range: min={self.min_version!r} >= max_excl={self.max_exclusive!r}"
            )

    def matches(self, installed: str | Pep440Version, *, require_verbatim_exact: bool = False) -> bool:
        """Return True iff ``installed`` satisfies all exact, range, and local-tag checks."""
        ver = parse_version(installed)
        if self.exact is not None and not versions_equal(
            installed, self.exact, require_verbatim=require_verbatim_exact
        ):
            return False
        if self.min_version is not None and ver < parse_version(self.min_version):
            return False
        if self.max_exclusive is not None and ver >= parse_version(self.max_exclusive):
            return False
        if self.required_local_prefixes:
            if not any(has_local_tag_prefix(ver, p) for p in self.required_local_prefixes):
                return False
        if self.forbidden_local_prefixes:
            if any(has_local_tag_prefix(ver, p) for p in self.forbidden_local_prefixes):
                return False
        return True

    def describe(self) -> str:
        """Return a human-readable bound description."""
        if self.exact is not None:
            return f"=={self.exact}"
        parts: list[str] = []
        if self.min_version is not None:
            parts.append(f">={self.min_version}")
        if self.max_exclusive is not None:
            parts.append(f"<{self.max_exclusive}")
        if self.required_local_prefixes:
            parts.append(f"+prefix in {self.required_local_prefixes}")
        if self.forbidden_local_prefixes:
            parts.append(f"+prefix not in {self.forbidden_local_prefixes}")
        return ",".join(parts) if parts else "any-pep440"


def version_in_range(
    version: str | Pep440Version,
    *,
    min_version: str | None = None,
    max_exclusive: str | None = None,
    required_local_prefixes: Iterable[str] = (),
    forbidden_local_prefixes: Iterable[str] = (),
) -> bool:
    """Check whether ``version`` lies in ``[min_version, max_exclusive)``."""
    return Pep440Bound(
        min_version=min_version,
        max_exclusive=max_exclusive,
        required_local_prefixes=tuple(required_local_prefixes),
        forbidden_local_prefixes=tuple(forbidden_local_prefixes),
    ).matches(version)


__all__ = [
    "InvalidVersion",
    "Pep440Bound",
    "Pep440Version",
    "has_local_tag_prefix",
    "parse_version",
    "version_in_range",
    "versions_equal",
]
