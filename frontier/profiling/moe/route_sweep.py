"""Listed expert assignments and the ranks measured for each assignment."""

from dataclasses import dataclass
import json

import numpy as np


def route_identity(route_id, ep, num_tokens):
    return f"{route_id}:ep{ep}:n{num_tokens}"


def expert_ids(route, experts, top_k):
    """Expand the compact cyclic or fixed-prefix assignment written in the plan."""
    n = route["num_tokens"]
    t = np.arange(n)[:, None]
    width, r, boundary = (route[k] for k in ("active_experts", "local_choices", "remote_start"))
    if not (
        n > 0
        and 1 <= r <= min(width, top_k)
        and width <= boundary <= experts
        and top_k - r <= experts - boundary
    ):
        raise ValueError(f"Invalid expert geometry: {route}")
    j = np.arange(r)
    local = (route.get("stride", r) * t + j) % width
    for token, slot, dest in route.get("reassignments", ()):
        if not 0 <= dest < width or dest in local[token]:
            raise ValueError("Reassignment must select a different expert")
        local[token, slot] = dest
    hot = route["hot_tokens"]
    if not 0 <= hot <= n:
        raise ValueError(f"Invalid hot token count in {route}")
    if hot:
        local[:hot] = j
        local[:hot, -1:] += t[:hot] % (width - r + 1)
    remaining = top_k - r
    if not remaining:
        return local
    remote = boundary + (remaining * t + np.arange(remaining)) % (experts - boundary)
    return np.column_stack((local, remote))


def rank_extremes(ids, experts, ep):
    """First hottest and last coldest by local routed rows; distinct even on a tie."""
    counts = np.bincount(ids.ravel(), minlength=experts).reshape(ep, -1).sum(axis=1)
    if ep == 1:
        return {"only": 0}
    return {"hottest": int(counts.argmax()), "coldest": int(ep - 1 - counts[::-1].argmin())}


@dataclass
class RouteSweep:
    rows: list
    experts: int
    top_k: int

    @classmethod
    def read(cls, path, config):
        rows = json.loads(path.read_text())["routes"]
        if not rows or len({(r["route_id"], r["num_tokens"]) for r in rows}) != len(rows):
            raise ValueError("A route sweep requires unique route identities")
        return cls(rows, config.num_experts, config.num_experts_per_tok)

    def cases(self, ep):
        for route in self.rows:
            ids = expert_ids(route, self.experts, self.top_k)
            if route["ranks"] != rank_extremes(ids, self.experts, ep):
                raise ValueError(f"Listed ranks do not match route {route['route_id']} at EP{ep}")
            for role, rank in route["ranks"].items():
                yield dict(
                    num_tokens=route["num_tokens"],
                    ep_rank=rank,
                    route=route,
                    load_distribution=route["distribution"],
                    rank_role=role,
                )


def local_block_rows(expert_ids, num_tokens_post_padded, block_size_m):
    """The aligned block list has spare capacity after the last padded row."""
    blocks, remainder = divmod(num_tokens_post_padded, block_size_m)
    if remainder or blocks > len(expert_ids):
        raise ValueError("Invalid padded row count for the aligned block list")
    return int((expert_ids[:blocks] != -1).sum().item()) * block_size_m
