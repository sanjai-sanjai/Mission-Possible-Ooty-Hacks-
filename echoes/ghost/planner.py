"""Truth Budget: choose which BLIND sites to verify in the field, at most BUDGET units, at least 2 sites per region.

Value of checking a site = sum over its species of  conservation_weight x (min(p_loss, 1 - p_loss) + min(p_gain, 1 - p_gain))
i.e. the weighted chance that our loss / gain call at that site is wrong. A field check settles it, so the plan
removes the most expected error per unit of budget. Cost = the site's audit_cost.

The optimiser is exact: a knapsack dynamic programme per region (tracking the 2-per-region minimum) combined over the
three regions. It is compared with a greedy plan (best value per cost, 2 per region first).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import contracts as C

NEG = -1e18


def site_values(histories: pd.DataFrame, site_wave: pd.DataFrame, species: pd.DataFrame, split: str = "BLIND") -> pd.DataFrame:
    w = species.set_index("species_id")["conservation_weight"].astype(float)
    h = histories[histories["split"] == split].copy()
    h["w"] = h["species_id"].map(w)
    pl, pg = h["p_loss"].clip(0, 1), h["p_gain"].clip(0, 1)
    h["risk"] = h["w"] * (np.minimum(pl, 1 - pl) + np.minimum(pg, 1 - pg))
    top = h.sort_values("risk", ascending=False).groupby("site_id").head(3).groupby("site_id")["species_id"].apply(list)
    s = h.groupby("site_id").agg(value=("risk", "sum"), expected_losses=("p_loss", "sum")).reset_index()
    meta = site_wave[site_wave["wave"] == "W0"].set_index("site_id")
    s["region"] = s["site_id"].map(meta["region"])
    s["cost"] = s["site_id"].map(meta["audit_cost"]).astype(int)
    s["top_species"] = s["site_id"].map(top)
    return s.sort_values("site_id").reset_index(drop=True)


def _region_dp(costs: np.ndarray, values: np.ndarray, budget: int, k: int):
    """dp[n][b]: best value with exactly cost b and min(count, k) = n. Returns dp and parent table for backtracking."""
    dp = np.full((k + 1, budget + 1), NEG)
    dp[0, 0] = 0.0
    parents = []
    for c, v in zip(costs, values):
        new = dp.copy()
        par = np.full((k + 1, budget + 1), -1, dtype=int)
        for n in range(k + 1):
            n2 = min(n + 1, k)
            for b in range(budget - c + 1):
                if dp[n, b] > NEG / 2 and dp[n, b] + v > new[n2, b + c] + 1e-12:
                    new[n2, b + c] = dp[n, b] + v
                    par[n2, b + c] = n
        parents.append(par)
        dp = new
    return dp, parents


def _backtrack(parents, costs, n: int, b: int) -> list[int]:
    chosen = []
    for i in range(len(parents) - 1, -1, -1):
        p = parents[i][n, b]
        if p >= 0:
            chosen.append(i)
            b -= costs[i]
            n = p
    return chosen[::-1]


def _regions(sites: pd.DataFrame, regions=None) -> list[str]:
    """Regions that must each get min_per_region sites: the mission's three regions (even one with no candidates,
    which makes the plan infeasible instead of silently skipping it), or the given list."""
    if regions is not None:
        return sorted(regions)
    present = set(sites["region"])
    return sorted(set(C.REGIONS) | present) if present <= set(C.REGIONS) else sorted(present)


def optimal_plan(sites: pd.DataFrame, budget: int = C.BUDGET, min_per_region: int = C.MIN_SITES_PER_REGION,
                 regions=None) -> dict:
    regions = _regions(sites, regions)
    tables = {}
    for r in regions:
        g = sites[sites["region"] == r].reset_index(drop=True)
        costs, values = g["cost"].to_numpy(int), g["value"].to_numpy(float)
        dp, par = _region_dp(costs, values, budget, min_per_region)
        tables[r] = (g, costs, dp, par)
    # combine regions: best[b] over the regions processed so far, exact total cost b
    best = np.full(budget + 1, NEG)
    best[0] = 0.0
    split_by = [{}]
    for r in regions:
        dp_r = tables[r][2][min_per_region]
        new = np.full(budget + 1, NEG)
        choice = {}
        for b in range(budget + 1):
            if best[b] <= NEG / 2:
                continue
            for br in range(budget - b + 1):
                if dp_r[br] > NEG / 2 and best[b] + dp_r[br] > new[b + br] + 1e-12:
                    new[b + br] = best[b] + dp_r[br]
                    choice[b + br] = (b, br)
        best = new
        split_by.append(choice)
    if best.max() <= NEG / 2:
        return {"feasible": False, "value": 0.0, "spent": 0, "sites": []}
    total_b = int(np.argmax(best))
    alloc = {}
    b = total_b
    for i in range(len(regions), 0, -1):
        prev_b, br = split_by[i][b]
        alloc[regions[i - 1]] = br
        b = prev_b
    chosen = []
    for r in regions:
        g, costs, dp, par = tables[r]
        idx = _backtrack(par, costs, min_per_region, alloc[r])
        chosen += g.iloc[idx]["site_id"].tolist()
    return {"feasible": True, "value": float(best[total_b]), "spent": total_b, "sites": sorted(chosen)}


def greedy_plan(sites: pd.DataFrame, budget: int = C.BUDGET, min_per_region: int = C.MIN_SITES_PER_REGION,
                regions=None) -> dict:
    s = sites.assign(ratio=sites["value"] / sites["cost"]).sort_values(["ratio", "value"], ascending=False)
    chosen, spent = [], 0
    for r in _regions(sites, regions):
        g = s[s["region"] == r]
        if len(g) < min_per_region:
            return {"feasible": False, "value": 0.0, "spent": 0, "sites": []}
        for _, row in g.head(min_per_region).iterrows():
            chosen.append(row["site_id"])
            spent += int(row["cost"])
    if spent > budget:
        return {"feasible": False, "value": 0.0, "spent": spent, "sites": []}
    for _, row in s.iterrows():
        if row["site_id"] not in chosen and spent + row["cost"] <= budget:
            chosen.append(row["site_id"])
            spent += int(row["cost"])
    val = float(s.set_index("site_id").loc[chosen, "value"].sum())
    return {"feasible": True, "value": val, "spent": spent, "sites": sorted(chosen)}


def min_budget_needed(sites: pd.DataFrame, min_per_region: int = C.MIN_SITES_PER_REGION, regions=None) -> int | None:
    """Cheapest way to meet the region minimum; None when a region has too few candidate sites."""
    total = 0
    for r in _regions(sites, regions):
        g = sites[sites["region"] == r]
        if len(g) < min_per_region:
            return None
        total += int(g["cost"].nsmallest(min_per_region).sum())
    return total


def plan_audit(histories, site_wave, species, budget: int = C.BUDGET, min_per_region: int = C.MIN_SITES_PER_REGION,
               curve_max: int = 60) -> dict:
    sites = site_values(histories, site_wave, species)
    need = min_budget_needed(sites, min_per_region)
    none = {"feasible": False, "value": 0.0, "spent": 0, "sites": []}
    ok = need is not None and budget >= need
    opt = optimal_plan(sites, budget, min_per_region) if ok else none
    gr = greedy_plan(sites, budget, min_per_region) if ok else none
    chosen = sites[sites["site_id"].isin(opt["sites"])]
    per_region = {r: int((chosen["region"] == r).sum()) for r in C.REGIONS}
    curve = []
    for b in range(need or 0, (max(curve_max, budget) + 1) if need is not None else 0):
        o, g = optimal_plan(sites, b, min_per_region), greedy_plan(sites, b, min_per_region)
        curve.append({"budget": b, "optimal": o["value"], "greedy": g["value"]})
    detail = chosen.sort_values(["region", "value"], ascending=[True, False])
    return {
        "feasible": opt["feasible"], "budget": int(budget), "spent": int(opt["spent"]), "value": float(opt["value"]),
        "sites": [{"site_id": r.site_id, "region": r.region, "cost": int(r.cost), "value": float(r.value),
                   "expected_losses": float(r.expected_losses), "top_species": list(r.top_species)} for r in detail.itertuples()],
        "per_region": per_region,
        "constraint_ok": bool(opt["feasible"] and opt["spent"] <= budget and all(v >= min_per_region for v in per_region.values())),
        "greedy_value": float(gr["value"]), "greedy_sites": gr["sites"], "greedy_spent": int(gr["spent"]),
        "curve": curve, "min_budget_needed": need,
        "total_value_all_blind": float(sites["value"].sum()),
        "share_of_total_value": float(opt["value"] / sites["value"].sum()) if sites["value"].sum() else 0.0,
        "candidates": int(len(sites)), "min_per_region": int(min_per_region),
        "value_definition": "sum over species of conservation_weight x (min(p_loss,1-p_loss) + min(p_gain,1-p_gain))",
    }


def backtest(cv_hist: pd.DataFrame, calls_cv: pd.DataFrame, truth: pd.DataFrame, site_wave: pd.DataFrame,
             species: pd.DataFrame, budget: int = C.BUDGET, n_random: int = 500, seed: int = C.SEED) -> dict:
    """Plan on CAL sites from held-out predictions, then use the truth to count the wrong or uncertain calls each plan
    would have caught (weighted by conservation weight). Compares optimal, greedy and random feasible plans."""
    h = cv_hist.copy()
    h["split"] = "BLIND"  # treat the held-out CAL sites as if they were BLIND
    sites = site_values(h, site_wave, species, split="BLIND")
    tw = truth.pivot_table(index=["site_id", "species_id"], columns="wave", values="occupied")
    cc = calls_cv.set_index(["site_id", "species_id"])
    tw = tw.reindex(cc.index)
    early, late = tw[["W0", "W1"]].max(1), tw[["W2", "W3"]].max(1)
    t_loss, t_gain = (early == 1) & (late == 0), (early == 0) & (late == 1)
    call = cc["call"]
    right = ((call == "GENUINE_LOSS") & t_loss) | ((call == "GENUINE_GAIN") & t_gain) | \
            ((call == "GHOST_DECLINE") & ~t_loss) | ((call == "GHOST_INCREASE") & ~t_gain) | \
            ((call == "STABLE") & ~t_loss & ~t_gain)
    w = cc.index.get_level_values("species_id").map(species.set_index("species_id")["conservation_weight"].astype(float))
    fixable = pd.Series(np.where(~right, w, 0.0), index=cc.index).groupby(level="site_id").sum()
    total = float(fixable.sum())

    def caught(site_list):
        return float(fixable.reindex(site_list).fillna(0).sum())

    opt = optimal_plan(sites, budget)
    gr = greedy_plan(sites, budget)
    rng = np.random.default_rng(seed)
    rand = []
    for _ in range(n_random):
        order = sites.sample(frac=1, random_state=int(rng.integers(1 << 31)))
        chosen, spent = [], 0
        for r, g in order.groupby("region"):
            for _, row in g.head(C.MIN_SITES_PER_REGION).iterrows():
                chosen.append(row["site_id"]); spent += int(row["cost"])
        for _, row in order.iterrows():
            if row["site_id"] not in chosen and spent + row["cost"] <= budget:
                chosen.append(row["site_id"]); spent += int(row["cost"])
        rand.append(caught(chosen))
    return {
        "definition": "CAL sites planned from held-out predictions; 'caught' = conservation-weighted wrong or "
                      "uncertain calls at the chosen sites, which a field check would correct",
        "budget": budget, "total_fixable": total,
        "optimal": {"caught": caught(opt["sites"]), "share": caught(opt["sites"]) / total if total else 0, "sites": opt["sites"]},
        "greedy": {"caught": caught(gr["sites"]), "share": caught(gr["sites"]) / total if total else 0},
        "random_mean": {"caught": float(np.mean(rand)), "share": float(np.mean(rand)) / total if total else 0},
        "random_p95": float(np.quantile(rand, 0.95)),
    }
