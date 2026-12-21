"""The four scientific decision categories and the fitted policy that assigns them.

Order of reasoning (the brief's decision pipeline):
  1. Is there meaningful biological evidence?          no  -> ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION
  2. Is the observation good enough to judge?          no  -> AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE
  3. Does it lie far from every known species (novelty in learned embedding space, threshold fitted on separate
     unknown-validation species)?                       yes -> UNFAMILIAR_BIOLOGICAL_PATTERN
  4. Is the calibrated species confidence high enough (threshold fitted on validation so accepted names are
     usually right)?                                   yes -> KNOWN_SPECIES
  5. Otherwise                                             -> AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE

Every threshold comes from validation data (known validation observations, unknown-validation species, noise
validation clips); test species are never used. Novelty scores are distances, not probabilities of a new species.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

KNOWN = "KNOWN_SPECIES"
UNFAMILIAR = "UNFAMILIAR_BIOLOGICAL_PATTERN"
NOISE = "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION"
AMBIGUOUS = "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE"
CATEGORIES = [KNOWN, UNFAMILIAR, NOISE, AMBIGUOUS]


@dataclass
class ModalityPolicy:
    modality: str
    novelty_methods: list
    novelty_ref: dict            # method -> sorted validation-known scores (rank normalisation)
    t_unknown: float             # ensemble novelty above this -> unfamiliar
    c_known: float               # calibrated confidence at or above this (and not novel) -> known
    bio_threshold: float | None  # biological-activity probability below this -> noise / false detection
    p_correct_min: float | None  # quality-model probability of a correct answer below this -> insufficient
    fitted_on: dict = field(default_factory=dict)

    def novelty(self, scores: dict) -> np.ndarray:
        return np.mean([np.searchsorted(np.asarray(self.novelty_ref[m]), np.atleast_1d(scores[m])) /
                        len(self.novelty_ref[m]) for m in self.novelty_methods], 0)

    def decide(self, novelty: float, confidence: float, bio: float | None = None,
               p_correct: float | None = None) -> tuple[str, list[str]]:
        why = []
        if bio is not None and self.bio_threshold is not None and bio < self.bio_threshold:
            why.append(f"biological activity {bio:.2f} is below the fitted threshold {self.bio_threshold:.2f}")
            return NOISE, why
        if p_correct is not None and self.p_correct_min is not None and p_correct < self.p_correct_min:
            why.append(f"observation quality: estimated chance of a correct answer {p_correct:.2f} "
                       f"< {self.p_correct_min:.2f}")
            return AMBIGUOUS, why
        if novelty > self.t_unknown:
            why.append(f"novelty {novelty:.2f} exceeds the threshold {self.t_unknown:.2f} fitted on held-out "
                       f"unknown-validation species: unlike every known species")
            return UNFAMILIAR, why
        if confidence >= self.c_known:
            why.append(f"calibrated confidence {confidence:.2f} >= {self.c_known:.2f} and novelty {novelty:.2f} "
                       f"within the known range")
            return KNOWN, why
        why.append(f"not novel enough to be unfamiliar (novelty {novelty:.2f}) but calibrated confidence "
                   f"{confidence:.2f} < {self.c_known:.2f}")
        return AMBIGUOUS, why

    def to_dict(self) -> dict:
        d = asdict(self)
        d["novelty_ref"] = {k: [float(x) for x in v] for k, v in self.novelty_ref.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModalityPolicy":
        return cls(**d)


def fit_confidence_threshold(conf: np.ndarray, correct: np.ndarray, target_precision: float = 0.9,
                             min_coverage: float = 0.3) -> dict:
    """Lowest confidence whose accepted set reaches the target precision on validation (and keeps some coverage);
    otherwise the threshold maximising accuracy x coverage."""
    o = np.argsort(-conf)
    c = correct[o].astype(float)
    prec = np.cumsum(c) / np.arange(1, len(c) + 1)
    cov = np.arange(1, len(c) + 1) / len(c)
    ok = np.where((prec >= target_precision) & (cov >= min_coverage))[0]
    if len(ok):
        i = int(ok.max())
        rule = f"largest coverage with validation precision >= {target_precision}"
    else:
        i = int(np.argmax(prec * cov))
        rule = "max precision x coverage (target precision not reachable)"
    return dict(threshold=float(conf[o][i]), precision=float(prec[i]), coverage=float(cov[i]), rule=rule)


def fit_youden(neg: np.ndarray, pos: np.ndarray) -> float:
    """Threshold separating pos (higher) from neg by Youden's J."""
    cand = np.unique(np.r_[neg, pos])
    j = [np.mean(pos > c) + np.mean(neg <= c) - 1 for c in cand]
    return float(cand[int(np.argmax(j))])


def four_way_report(true: list[str], pred: list[str]) -> dict:
    """Confusion over the four categories (true labels never include AMBIGUOUS: abstention is reported as coverage)."""
    m = {t: {p: 0 for p in CATEGORIES} for t in (KNOWN, UNFAMILIAR, NOISE)}
    for t, p in zip(true, pred):
        m[t][p] += 1
    out = dict(confusion=m)
    for t in (KNOWN, UNFAMILIAR, NOISE):
        n = sum(m[t].values())
        decided = n - m[t][AMBIGUOUS]
        out[t] = dict(n=n, recall=m[t][t] / n if n else None, abstained=m[t][AMBIGUOUS] / n if n else None,
                      recall_when_decided=m[t][t] / decided if decided else None)
    for p in (KNOWN, UNFAMILIAR, NOISE):
        col = sum(m[t][p] for t in m)
        out[f"precision_{p}"] = m[p][p] / col if col else None
    n = len(true)
    out["coverage"] = 1 - sum(m[t][AMBIGUOUS] for t in m) / n if n else None
    out["accuracy_when_decided"] = (sum(m[t][t] for t in m) / max(1, n - sum(m[t][AMBIGUOUS] for t in m)))
    return out
