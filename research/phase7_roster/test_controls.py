"""Fabricated controls. No recordings, inferred labels or model scores."""
from copy import deepcopy
import json
import unittest

from .continuity import expected, paired, schedule, score, validate


def dyads(n):
    return [dict(family=f"block{i}", people=[f"p{i}A", f"p{i}B"], source="fabricated",
                 cleared=True, fresh=True, device="camera", exposure="fixed", motion="walk",
                 population="ordinary" if i % 2 else "challenge", level=2 if i % 2 else 3)
            for i in range(n)]


def fixture(plan=None):
    if plan is None:
        plan = schedule(dyads(3), {"control": 3})["control"]
    ledger = dict(references={i: dict(visit=1, capture=i) for i in plan["people"]}, probes={})
    decisions = dict(enrollment={i: "ok" for i in plan["people"]}, probes={})
    for key, spec in plan["probes"].items():
        frames, outputs = [], []
        for t, person in enumerate(expected(spec)):
            visibility = "visible" if person else ("occluded" if t < 11 else "absent")
            frames.append(dict(ms=t*200, visibility=[visibility]*2, witness=person))
            outputs.append(dict(status="ok" if person else "absent", hits=[person] if person else [],
                                abstain=person is None, reset=t == 11 and spec["event"] == "change"))
        ledger["probes"][key] = dict(capture=key, visit=2, gap_days=14, raters=["a", "b"], slots=frames,
                                     device="camera", exposure="fixed", motion="walk")
        decisions["probes"][key] = outputs
    return plan, ledger, decisions


def probe(plan, event):
    return next(k for k, row in plan["probes"].items() if row["event"] == event)


def demo():
    full = schedule(dyads(500))
    plan, labels, predictions = fixture()
    perfect = score(plan, labels, predictions)["event"]
    impaired = deepcopy(predictions)
    key = probe(plan, "change")
    old = plan["probes"][key]["first"]
    unrelated = next(p for p in plan["people"] if p not in (old, plan["probes"][key]["other"]))
    rows = impaired["probes"][key]
    rows[11]["hits"] = [old]
    rows[-1]["hits"] = [old, unrelated]
    impaired["probes"][probe(plan, "absence")][-1].update(hits=[old], abstain=False)
    impaired["probes"][probe(plan, "return")][-1] = dict(status="alignment", hits=[], reset=True, abstain=True)
    return dict(scope="fabricated controls only, no real people or measurements",
                dry_run={k: dict(people=len(v["people"]), clips=len(v["probes"])) for k, v in full.items()},
                six_placeholders=dict(perfect=perfect, injected_errors=score(plan, labels, impaired)["event"],
                                      impaired_to_perfect=paired(plan, labels, impaired, predictions)))


class Controls(unittest.TestCase):
    def test_counts(self):
        data = demo()
        self.assertEqual([r["people"] for r in data["dry_run"].values()], [400,100,200,300])
        self.assertEqual(data["six_placeholders"]["perfect"]["change"]["ever_hits"], 12)
        contrast = data["six_placeholders"]["impaired_to_perfect"]
        self.assertEqual(contrast["change"]["repairs"], 1)
        self.assertEqual(contrast["return"]["newly_scorable"], 1)
        self.assertAlmostEqual(contrast["return"]["benefit"], 1/6)
        e = data["six_placeholders"]["injected_errors"]
        for key in ["verified_stale", "unrelated_claims", "first_exclusive_at_200ms"]:
            self.assertEqual(e["change"][key], 1)
        self.assertEqual(e["return"]["owner_hits"], 5)
        self.assertEqual(e["return"]["slot_alignment"], 1)
        self.assertEqual(e["absence"]["unsupported_claims"], 1)
        self.assertEqual(e["absence"]["verified_absence_withholds"], 5)

    def test_isolation(self):
        roster = dyads(500)
        self.assertEqual(schedule(roster), schedule(roster[::-1]))
        for k, value in (("family", "block1"), ("fresh", False), ("cleared", False),
                         ("people", ["p1A", "p0B"])):
            altered = deepcopy(roster)
            altered[0][k] = value
            with self.assertRaises(ValueError):
                schedule(altered)

    def test_intake(self):
        p, labels, decisions = fixture()
        key = probe(p, "change")
        for k, value in [("capture", p["people"][0]), ("gap_days", 0), ("raters", ["a","a"]),
                         ("motion", "run"), ("slots", []), ("visit", 1)]:
            bad = deepcopy(labels)
            bad["probes"][key][k] = value
            with self.assertRaises(ValueError):
                validate(p, bad)
        labels["probes"][key]["slots"][-1]["visibility"] = ["visible", "uncertain"]
        e = score(p, labels, decisions)["event"]["change"]
        self.assertEqual((e["attempts"], e["fully_verified"], e["owner_hits"]), (6, 5, 5))
        decisions["probes"][key].pop()
        with self.assertRaises(ValueError):
            score(p, labels, decisions)

    def test_files(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .continuity import main, PRIVATE
        PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)

        def run(*args):
            out = StringIO()
            with redirect_stdout(out):
                main(*args)
            return out.getvalue().strip()

        with TemporaryDirectory(dir=PRIVATE) as tmp:
            d = Path(tmp)
            (d/"dyads.json").write_text(json.dumps(dyads(500)))
            run(tmp, "plan")
            plan = json.loads((d/"schedule.json").read_text())["validation"]
            _, labels, decisions = fixture(plan)
            path = d/"validation.labels.json"
            path.write_text(json.dumps(labels))
            pin = run(tmp, "lock-validation")
            (d/"validation.predictions.json").write_text(json.dumps(decisions))
            counts = json.loads(run(tmp, "score-validation", pin))
            self.assertEqual(counts["event"]["return"]["owner_hits"], 100)
            (d/"validation.baseline.json").write_text(json.dumps(decisions))
            agreement = json.loads(run(tmp, "paired-validation", pin))
            self.assertEqual(agreement["change"]["conditional_97_5"], [0, 0])
            labels["probes"][probe(plan, "return")]["gap_days"] += 1
            path.write_text(json.dumps(labels))
            with self.assertRaises(ValueError):
                run(tmp, "score-validation", pin)

    def test_enrollment(self):
        p, labels, decisions = fixture()
        who = p["people"][0]
        decisions["enrollment"][who] = "decode"
        with self.assertRaises(ValueError):
            score(p, labels, decisions)
        for sequence in decisions["probes"].values():
            for row in sequence:
                row["hits"] = [x for x in row["hits"] if x != who]
        ret = score(p, labels, decisions)["event"]["return"]
        self.assertEqual((ret["current_scheduled"], ret["owner_scorable"], ret["owner_hits"]), (6, 5, 5))


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
