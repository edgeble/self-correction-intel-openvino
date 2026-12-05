"""The judge: a claim, witnesses, a verdict. Rules as in the Edgeble judge design (v1.2):

- a claim is checked with evidence the model never used;
- two independent witnesses are needed to correct (flip); one alone may only hold;
- a wrong claim is flipped to what the evidence says; nothing near the bank is novel;
- the judge never raises a claim of its own.

For the WHAT claim (Anomalib: good or defect) the witnesses are the bank (model layer, a different
computation) and, where it applies, the brightness of the picture (physical layer: too dark means
hold, cause: light). For WHERE and the arm's claims the gate in cell/gate.py supplies the witnesses
and calls Judge.verdict_for_witnesses().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from judge.bank import centre, load_bank, nearest_per_class
from judge.embed import Embedder

CONFIRMED, FLIP, HOLD, ABSTAIN, NOVEL = "CONFIRMED", "FLIP", "HOLD", "ABSTAIN", "NOVEL"


@dataclass
class Witness:
    name: str
    layer: str            # model | physical | compute
    vote: str             # for | against | unsure
    says: str = ""        # the class the witness names, if any
    value: float = 0.0
    note: str = ""


@dataclass
class Verdict:
    claim: str
    kind: str
    label: str            # the label to act on
    distance: float = -1.0
    margin: float = -1.0
    witnesses: list[Witness] = field(default_factory=list)
    reason: str = ""
    new_px: tuple | None = None


class Judge:
    def __init__(self, bank_path: str, device: str = "CPU", dark_floor: float = 40.0):
        self.bank = load_bank(bank_path)
        f = self.bank["floors"] or {"confirm_max_dist": 0.8, "flip_max_dist": 0.75, "novel_min_dist": 1.0, "ambiguous_margin": 0.1}
        self.confirm, self.flip, self.novel, self.margin = f["confirm_max_dist"], f["flip_max_dist"], f["novel_min_dist"], f["ambiguous_margin"]
        self.emb = Embedder(device=device)
        self.dark_floor = dark_floor

    def judge_what(self, claim: str, crop_bgr: np.ndarray, score: float | None = None) -> Verdict:
        """The WHAT claim on a crop: Anomalib said `claim`; the bank and the light answer."""
        w: list[Witness] = []
        bright = float(crop_bgr.mean())
        if bright < self.dark_floor:
            w.append(Witness("light", "physical", "unsure", value=bright, note="too dark"))
            return Verdict(claim, HOLD, claim, witnesses=w, reason="picture too dark; fix the light, look again")
        w.append(Witness("light", "physical", "for", value=bright))
        q = centre(self.emb(crop_bgr), self.bank["mean"])
        near = nearest_per_class(q, self.bank)
        if not near:
            return Verdict(claim, ABSTAIN, claim, witnesses=w, reason="empty bank")
        best = min(near, key=near.get)
        d_best = near[best]
        d_claim = near.get(claim, 9.0)
        others = sorted(v for k, v in near.items() if k != best)
        margin = (others[0] - d_best) if others else 9.0
        w.append(Witness("bank", "model", "for" if best == claim else "against", says=best, value=d_best,
                         note=f"nearest {best} {d_best:.3f}, claim {claim} {d_claim:.3f}, margin {margin:.3f}"))
        if d_best >= self.novel:
            return Verdict(claim, NOVEL, claim, d_best, margin, w, "nothing in the bank is near; ask a person")
        if best == claim and d_claim <= self.confirm:
            return Verdict(claim, CONFIRMED, claim, d_claim, margin, w, "claim and bank agree")
        if best != claim and d_best <= self.flip and margin > self.margin:
            # two witnesses against the claim: the bank's nearest class and the gap to the claim's own class
            w.append(Witness("gap", "compute", "against", says=best, value=d_claim - d_best,
                             note="claim's class is farther than the bank's nearest by more than the margin"))
            return Verdict(claim, FLIP, best, d_best, margin, w, f"the bank says {best}; flipped")
        if margin <= self.margin:
            return Verdict(claim, ABSTAIN, claim, d_best, margin, w, "two classes equally near; a person decides")
        return Verdict(claim, HOLD, claim, d_best, margin, w, "one witness against; hold, look again")

    @staticmethod
    def verdict_for_witnesses(claim: str, witnesses: list[Witness]) -> Verdict:
        """The gate rule for WHERE and the arm's claims: two independent 'against' naming the same
        other answer flip; one against holds; nothing raised refuses (NOVEL used as 'refuse')."""
        against = [x for x in witnesses if x.vote == "against"]
        unsure = [x for x in witnesses if x.vote == "unsure"]
        named = {}
        for x in against:
            if x.says:
                named.setdefault(x.says, set()).add(x.layer)
        for says, layers in named.items():
            if len(layers) >= 2 or len([x for x in against if x.says == says]) >= 2:
                return Verdict(claim, FLIP, says, witnesses=witnesses, reason=f"two witnesses name {says}")
        if any(x.says == "nothing" for x in against):
            return Verdict(claim, NOVEL, claim, witnesses=witnesses, reason="nothing is there; refuse")
        if against or unsure:
            return Verdict(claim, HOLD, claim, witnesses=witnesses, reason="witnesses disagree; hold")
        return Verdict(claim, CONFIRMED, claim, witnesses=witnesses, reason="witnesses agree")
