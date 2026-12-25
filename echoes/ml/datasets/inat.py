"""iNaturalist acquisition: species selection, observations, same-event photo+sound pairs, taxa, media.

Uses the official public API (https://api.inaturalist.org/v1) at about one request per second, as the
API guidelines ask. Photos come from the iNaturalist Open Data bucket. Only media whose licence allows
non-commercial research use with credit are kept (no-derivatives licences are excluded, because crops,
augmentation and embeddings are derivatives).

Regional focus: photos come from the Western Ghats. Openly licensed sound recordings are too sparse there
(no species has 25 or more), so sounds come from all of India, restricted to species also recorded in the
Western Ghats. Both facts are measured by the species-count queries below and kept in selection.json.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ...config import INAT_PLACE_WESTERN_GHATS, RAW, Profile
from ...utils.http import RateLimiter, TooLarge, download, get_json
from ...utils.logs import log

API = "https://api.inaturalist.org/v1"
API2 = "https://api.inaturalist.org/v2"
# v2 field selection: about 1 KB per observation instead of about 140 KB for the full v1 record.
FIELDS = ("(id:!t,uuid:!t,location:!t,observed_on:!t,time_observed_at:!t,observed_time_zone:!t,positional_accuracy:!t,"
          "obscured:!t,geoprivacy:!t,taxon_geoprivacy:!t,place_guess:!t,place_ids:!t,quality_grade:!t,"
          "num_identification_agreements:!t,num_identification_disagreements:!t,license_code:!t,captive:!t,user:(id:!t),"
          "taxon:(id:!t,name:!t,rank:!t),photos:(id:!t,url:!t,license_code:!t,attribution:!t,"
          "original_dimensions:(width:!t,height:!t)),sounds:(id:!t,file_url:!t,license_code:!t,attribution:!t,"
          "file_content_type:!t),annotations:(controlled_attribute_id:!t,controlled_value_id:!t))")
LIMIT = RateLimiter(0.9)
MEDIA_LIMIT = RateLimiter(8.0)
ALLOWED = ("cc0", "cc-by", "cc-by-nc", "cc-by-sa", "cc-by-nc-sa")
LICENSES = ",".join(ALLOWED)
ICONIC = "Aves,Mammalia,Amphibia,Reptilia"
ROOT = RAW / "inat"
STREAMABLE = (".wav", ".mp3", ".flac", ".ogg", ".oga")
INDIA = 6681
WG = INAT_PLACE_WESTERN_GHATS


def _counts(mode: str, place_id: int) -> list[dict]:
    out = []
    for page in (1, 2, 3, 4):
        params = dict(place_id=place_id, quality_grade="research", iconic_taxa=ICONIC, per_page=500, page=page,
                      rank="species", captive="false")
        params[mode] = "true"
        params["photo_license" if mode == "photos" else "sound_license"] = LICENSES
        d = get_json(f"{API}/observations/species_counts", params, LIMIT,
                     cache=ROOT / "counts" / f"{mode}_{place_id}_p{page}.json")
        out += d["results"]
        if len(out) >= d["total_results"] or not d["results"]:
            break
    return [dict(taxon_id=r["taxon"]["id"], name=r["taxon"]["name"], common=r["taxon"].get("preferred_common_name"),
                 iconic=r["taxon"].get("iconic_taxon_name"), count=r["count"]) for r in out]


def select_species(profile: Profile) -> dict:
    """Pick known species and held-out unknown species. Unknown species are disjoint from every known species
    in every modality, and validation unknowns are disjoint from test unknowns."""
    wg_photos = _counts("photos", WG)
    wg_sounds = _counts("sounds", WG)
    in_sounds = _counts("sounds", INDIA)
    in_wg = {r["taxon_id"] for r in wg_photos} | {r["taxon_id"] for r in wg_sounds}
    pc = {r["taxon_id"]: r for r in wg_photos}
    sc = {r["taxon_id"]: r for r in in_sounds}
    names = {r["taxon_id"]: r["name"] for r in wg_photos + wg_sounds + in_sounds}
    commons = {r["taxon_id"]: r["common"] for r in wg_photos + wg_sounds + in_sounds}

    known_p = [r["taxon_id"] for r in wg_photos if r["count"] >= profile.min_photo_obs][: profile.known_photo_species]
    known_s = [r["taxon_id"] for r in in_sounds
               if r["count"] >= profile.min_sound_obs and r["taxon_id"] in in_wg][: profile.known_sound_species]
    known = list(dict.fromkeys(known_p + known_s))
    taken = set(known)

    def pick(rows, need, minimum, restrict=None):
        val, test = [], []
        for r in rows:
            t = r["taxon_id"]
            if t in taken or r["count"] < minimum or (restrict is not None and t not in restrict):
                continue
            (val if len(val) <= len(test) else test).append(t)
            taken.add(t)
            if len(val) >= need and len(test) >= need:
                break
        return val[:need], test[:need]

    up_val, up_test = pick(wg_photos, profile.unknown_photo_species_per_split, profile.min_unknown_photo_obs)
    us_val, us_test = pick(in_sounds, profile.unknown_sound_species_per_split, profile.min_unknown_sound_obs, in_wg)
    every = set(known + up_val + up_test + us_val + us_test)
    sel = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), profile=profile.name,
        places=dict(photos=WG, sounds=INDIA, sounds_restricted_to_species_recorded_in=WG),
        known=known, unknown_val=up_val + us_val, unknown_test=up_test + us_test,
        names={t: names.get(t) for t in every}, commons={t: commons.get(t) for t in every},
        photo_support_wg={t: pc.get(t, {}).get("count", 0) for t in every},
        sound_support_india={t: sc.get(t, {}).get("count", 0) for t in every},
        wg_species_with_25_plus_open_sounds=sum(1 for r in wg_sounds if r["count"] >= 25),
        plan=dict(photo_known=known_p, sound_known=known_s, photo_unknown_val=up_val, photo_unknown_test=up_test,
                  sound_unknown_val=us_val, sound_unknown_test=us_test))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf8")
    log(f"iNat selection: {len(known_p)} photo-known, {len(known_s)} sound-known ({len(known)} known in total); "
        f"unknown photo {len(up_val)}+{len(up_test)}, unknown sound {len(us_val)}+{len(us_test)} species")
    return sel


def _first_allowed(items: list, key: str = "license_code"):
    for it in items or []:
        if (it.get(key) or "").lower() in ALLOWED:
            return it
    return None


def _slim(o: dict, mode: str) -> dict:
    loc = o.get("location")
    lat, lon = (float(x) for x in loc.split(",")) if loc else (None, None)
    photo = _first_allowed(o.get("photos"))
    sound = _first_allowed(o.get("sounds"))
    t = o.get("taxon") or {}
    return dict(
        obs_id=o["id"], uuid=o.get("uuid"), taxon_id=t.get("id"), taxon_name=t.get("name"), taxon_rank=t.get("rank"),
        user_id=(o.get("user") or {}).get("id"), observed_on=o.get("observed_on"), time_observed_at=o.get("time_observed_at"),
        tz=o.get("observed_time_zone"), lat=lat, lon=lon, positional_accuracy=o.get("positional_accuracy"),
        obscured=bool(o.get("obscured")), geoprivacy=o.get("geoprivacy"), taxon_geoprivacy=o.get("taxon_geoprivacy"),
        place_guess=o.get("place_guess"), place_ids=o.get("place_ids") or [], quality_grade=o.get("quality_grade"),
        agreements=o.get("num_identification_agreements"), disagreements=o.get("num_identification_disagreements"),
        license=o.get("license_code"), fetched_for=mode, captive=o.get("captive"),
        annotations=[dict(attr=a.get("controlled_attribute_id"), value=a.get("controlled_value_id")) for a in o.get("annotations") or []],
        photo=None if not photo else dict(id=photo["id"], url=photo["url"].replace("square", "medium"), license=photo.get("license_code"),
                                          attribution=photo.get("attribution"), dims=photo.get("original_dimensions")),
        sound=None if not sound else dict(id=sound["id"], url=sound.get("file_url"), license=sound.get("license_code"),
                                          attribution=sound.get("attribution"), content_type=sound.get("file_content_type")),
        n_photos=len(o.get("photos") or []), n_sounds=len(o.get("sounds") or []),
    )


def _observations(taxon_id: int, mode: str, want: int, per_user: int, place_id: int,
                  not_in_place: int | None = None) -> list[dict]:
    """Up to `want` observations, at most `per_user` from one person, for diversity of people, devices and places."""
    got, users = [], {}
    tag = f"{taxon_id}_{mode}_{place_id}" + (f"_not{not_in_place}" if not_in_place else "")
    for page in (1, 2, 3):
        params = dict(taxon_id=taxon_id, place_id=place_id, not_in_place=not_in_place, quality_grade="research",
                      per_page=200, page=page, captive="false", order_by="created_at", order="desc", fields=FIELDS)
        if mode in ("photos", "paired", "xregion"):
            params["photos"] = "true"
            params["photo_license"] = LICENSES
        if mode in ("sounds", "paired"):
            params["sounds"] = "true"
            params["sound_license"] = LICENSES
        d = get_json(f"{API2}/observations", params, LIMIT, cache=ROOT / "obs" / f"{tag}_p{page}.json")
        for o in d["results"]:
            u = (o.get("user") or {}).get("id")
            if users.get(u, 0) >= per_user:
                continue
            s = _slim(o, mode)
            if s["taxon_id"] != taxon_id:  # an identification at a different rank or a child taxon
                continue
            if mode in ("photos", "paired", "xregion") and not s["photo"]:
                continue
            if mode in ("sounds", "paired") and not (s["sound"] and s["sound"]["url"]):
                continue
            users[u] = users.get(u, 0) + 1
            got.append(s)
            if len(got) >= want:
                return got
        if page * 200 >= d["total_results"]:
            break
    return got


def plan_jobs(profile: Profile, sel: dict) -> list[tuple]:
    plan = sel["plan"]
    photo_known = set(plan["photo_known"])
    sound_known = set(plan["sound_known"])
    jobs = []  # (taxon, mode, want, role, place, not_in_place)
    for t in sel["known"]:
        wg_photos = sel["photo_support_wg"].get(str(t), sel["photo_support_wg"].get(t, 0))
        if t in photo_known or wg_photos >= 40:
            jobs.append((t, "photos", profile.photo_obs_per_species, "known", WG, None))
        else:
            jobs.append((t, "photos", profile.photo_obs_per_species, "known", INDIA, None))
        if t in sound_known:
            jobs.append((t, "sounds", profile.sound_obs_per_species, "known", INDIA, None))
            jobs.append((t, "paired", profile.paired_obs_per_species, "known", INDIA, None))
        # Geographic generalisation: the same species photographed in India outside the Western Ghats.
        jobs.append((t, "xregion", max(4, profile.photo_obs_per_species // 7), "known_xregion", INDIA, WG))
    for role, key, mode, n, place in (
            ("unknown_val", "photo_unknown_val", "photos", profile.unknown_photo_obs, WG),
            ("unknown_test", "photo_unknown_test", "photos", profile.unknown_photo_obs, WG),
            ("unknown_val", "sound_unknown_val", "sounds", profile.unknown_sound_obs, INDIA),
            ("unknown_test", "sound_unknown_test", "sounds", profile.unknown_sound_obs, INDIA)):
        for t in plan[key]:
            jobs.append((t, mode, n, role, place, None))
            if mode == "sounds":  # recordings of unknown species that also carry a photo, for cross-modal discovery
                jobs.append((t, "paired", max(4, n // 3), role, INDIA, None))
    return jobs


def fetch_observations(profile: Profile, sel: dict) -> Path:
    jobs = plan_jobs(profile, sel)
    out = ROOT / "observations.jsonl"
    seen, rows, failures = set(), [], []
    for i, (t, mode, n, role, place, notin) in enumerate(jobs):
        try:
            obs = _observations(t, mode, n, profile.per_user_cap, place, notin)
        except Exception as e:  # recorded, not hidden
            failures.append(dict(taxon=t, mode=mode, error=repr(e)[:300]))
            log(f"iNat observations failed for taxon {t} {mode}: {e}")
            continue
        for o in obs:
            o["role"] = role
            o["query_place"] = place
            key = (o["obs_id"], mode)
            if key in seen:
                continue
            seen.add(key)
            rows.append(o)
        if i % 15 == 0:
            log(f"iNat observations: {i + 1}/{len(jobs)} queries, {len(rows)} records")
    with open(out, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (ROOT / "observation_failures.json").write_text(json.dumps(failures, indent=1), encoding="utf8")
    log(f"iNat observations written: {len(rows)} records to {out} ({len(failures)} failed queries)")
    return out


def fetch_taxa(ids: list[int]) -> Path:
    """Full taxon records with ancestors and conservation status, 30 per request."""
    out = ROOT / "taxa.json"
    have = json.loads(out.read_text(encoding="utf8")) if out.exists() else {}
    todo = [i for i in dict.fromkeys(ids) if str(i) not in have]
    for k in range(0, len(todo), 30):
        chunk = todo[k:k + 30]
        d = get_json(f"{API}/taxa/{','.join(map(str, chunk))}", None, LIMIT)
        for t in d["results"]:
            have[str(t["id"])] = dict(
                id=t["id"], name=t["name"], rank=t["rank"], common=t.get("preferred_common_name"),
                iconic=t.get("iconic_taxon_name"), ancestor_ids=t.get("ancestor_ids"),
                ancestors=[dict(id=a["id"], name=a["name"], rank=a["rank"], common=a.get("preferred_common_name"))
                           for a in t.get("ancestors") or []],
                conservation=(t.get("conservation_status") or {}).get("status"),
                conservation_authority=(t.get("conservation_status") or {}).get("authority"),
                statuses=[dict(status=c.get("status"), authority=c.get("authority"), place=(c.get("place") or {}).get("id"),
                               iucn=c.get("iucn"), geoprivacy=c.get("geoprivacy"))
                          for c in t.get("conservation_statuses") or []],
                threatened=bool(t.get("threatened")), endemic=bool(t.get("endemic")),
                observations_count=t.get("observations_count"), wikipedia_url=t.get("wikipedia_url"),
                default_photo=(t.get("default_photo") or {}).get("medium_url"))
    out.write_text(json.dumps(have, indent=1), encoding="utf8")
    from .taxonomy import save_copy

    save_copy(have)
    log(f"iNat taxa: {len(have)} records")
    return out


def media_path(kind: str, obs: dict) -> tuple[str, Path]:
    if kind == "photo":
        url = obs["photo"]["url"]
        ext = Path(url.split("?")[0]).suffix.lower() or ".jpg"
        return url, ROOT / "photos" / f"{obs['photo']['id']}{ext}"
    url = obs["sound"]["url"]
    ext = Path(url.split("?")[0]).suffix.lower() or ".bin"
    return url, ROOT / "sounds" / f"{obs['sound']['id']}{ext}"


def fetch_media(profile: Profile, kinds=("photo", "sound"), workers: int | None = None) -> dict:
    import os

    workers = workers or int(os.environ.get("ECHOES_MEDIA_WORKERS", "12"))  # requests stay capped by MEDIA_LIMIT
    rows = [json.loads(l) for l in open(ROOT / "observations.jsonl", encoding="utf8")]
    tasks = {}
    for o in rows:
        for kind in kinds:
            if o.get(kind) and o[kind].get("url"):
                url, path = media_path(kind, o)
                tasks[path] = (kind, url)
    status = {"ok": 0, "skipped_too_large": 0, "failed": 0, "truncated": 0}
    failures = []

    def run(path, kind, url):
        if path.with_suffix(path.suffix + ".skip").exists():
            raise TooLarge("previously skipped")
        if kind == "photo":
            return download(url, path, limiter=MEDIA_LIMIT)
        if path.suffix in STREAMABLE:
            return download(url, path, max_bytes=profile.sound_max_bytes, allow_partial=True, limiter=MEDIA_LIMIT)
        return download(url, path, max_bytes=profile.sound_container_max_bytes, allow_partial=False, limiter=MEDIA_LIMIT)

    order = sorted(tasks.items(), key=lambda kv: kv[1][0] != "photo")  # photos first
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run, p, k, u): p for p, (k, u) in order}
        for f in as_completed(futs):
            p = futs[f]
            done += 1
            try:
                m = f.result()
                status["ok"] += 1
                status["truncated"] += bool(m.get("truncated"))
            except TooLarge:
                status["skipped_too_large"] += 1
                p.with_suffix(p.suffix + ".skip").write_text("larger than the profile byte budget", encoding="utf8")
            except Exception as e:
                status["failed"] += 1
                failures.append(dict(path=str(p), error=str(e)[:200]))
            if done % 250 == 0:
                log(f"iNat media {done}/{len(tasks)} {status}")
    (ROOT / "media_status.json").write_text(json.dumps(dict(status=status, total=len(tasks), failures=failures[:500]),
                                                       indent=1), encoding="utf8")
    log(f"iNat media finished: {status}")
    return status
