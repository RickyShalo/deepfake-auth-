"""Prospective metadata schedule and blinded interruption scoring. No camera or model."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROLES = dict(train=200, validation=50, calibration=100, assessment=150)  # dyads
EVENTS = ("return", "change", "absence")
STEPS = 15  # 8 pre, 3 hidden, 4 after
STATES = {"visible", "occluded", "absent", "uncertain"}
FAILURES = {"acquisition", "decode", "absent", "ambiguous", "geometry", "duplicate", "alignment", "scoring"}
PRIVATE = Path(".runtime/phase7_roster")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def token(text):
    return sha256(("p7-pair-v1:" + text).encode()).hexdigest()


def schedule(pairs, targets=ROLES):
    """One verified source per cohort. Assign connected pairs before any reads."""
    check(len(pairs) == sum(targets.values()), "incorrect count of dyads")
    check(all(p["source"] for p in pairs) and len({p["source"] for p in pairs}) == 1, "plan within one source at a time")
    ids, families = set(), set()
    roles = [role for role, n in targets.items() for _ in range(n)]
    plans = {r: {"people": [], "probes": {}} for r in targets}
    for p, role in zip(sorted(pairs, key=lambda x: token(x["family"])), roles):
        check(p["cleared"] is True and p["fresh"] is True, "eligibility not cleared")
        family, people = p["family"], p["people"]
        check(family and family not in families, "source family reused")
        check(isinstance(people, list) and len(people) == 2 and len(set(people)) == 2 and all(people)
              and not ids.intersection(people), "participant overlap")
        check(p["population"] in ("ordinary", "challenge") and p["level"] in range(1, 7),
              "population or condition not specified")
        block = {k: p[k] for k in ("device", "exposure", "motion", "population", "level", "family", "source")}
        check(all(block.values()), "uncontrolled event block")
        ids.update(people)
        families.add(family)
        plans[role]["people"].extend(people)
        for first, other in [people, people[::-1]]:
            for event in EVENTS:
                clip = token(json.dumps([family, first, event]))
                plans[role]["probes"][clip] = dict(block, first=first, other=other, event=event)
    return plans


def expected(p):
    after = {"return": p["first"], "change": p["other"], "absence": None}[p["event"]]
    return [p["first"]]*8 + [None]*3 + [after]*4


def validate(plan, ledger):
    """Bind independent witness and rater data before a blinded prediction run."""
    roster = set(plan["people"])
    check(set(ledger["references"]) == roster, "unscheduled or omitted enrollment")
    check(set(ledger["probes"]) == set(plan["probes"]), "missing or extra probe")
    captures = set()

    def unique(row):
        key = row["capture"]
        check(key and key not in captures, "reused capture")
        captures.add(key)

    for row in ledger["references"].values():
        unique(row)
        check(row["visit"] == 1, "wrong enrollment visit")
    for clip, spec in plan["probes"].items():
        rec = ledger["probes"][clip]
        unique(rec)
        check(rec["visit"] == 2 and rec["gap_days"] >= 7, "no distinct later visit")
        check(all(rec[k] == spec[k] for k in ("device", "exposure", "motion")), "unmatched setup")
        check(len(set(rec["raters"])) == len(rec["raters"]) == 2, "two independent raters required")
        check(len(rec["slots"]) == STEPS, "omitted observation")
        for t, row in enumerate(rec["slots"]):
            check(row["ms"] == t*200, "different observation schedule")
            check(row["witness"] in (None, spec["first"], spec["other"]), "unexpected occupant")
            check(len(row["visibility"]) == 2 and set(row["visibility"]) <= STATES,
                  "invalid visibility labels")
            if row["visibility"] == ["absent", "absent"]:
                check(row["witness"] is None, "absence conflicts with witness")
            if row["visibility"] == ["visible", "visible"]:
                check(row["witness"] is not None, "visible face without identity reference")


def score(plan, ledger, submitted):
    """Each attempted read has an explicit status, even if no score was possible."""
    validate(plan, ledger)
    people = set(plan["people"])
    enrollment = submitted["enrollment"]
    check(set(enrollment) == people and set(enrollment.values()) <= FAILURES | {"ok"},
          "unaccounted enrollment")
    valid = {k for k, status in enrollment.items() if status == "ok"}
    check(set(submitted["probes"]) == set(plan["probes"]), "unaccounted clips")
    by_event = defaultdict(Counter)
    by_population = defaultdict(Counter)
    for key, spec in plan["probes"].items():
        slots = ledger["probes"][key]["slots"]
        decisions = submitted["probes"][key]
        check(len(decisions) == STEPS, "missing prediction slot")
        c = Counter(attempts=1)
        old = spec["first"]
        goal = expected(spec)
        appeared, ever = set(), set()
        resolved, revised = True, False
        for i, (label, reading) in enumerate(zip(slots, decisions)):
            status, claims = reading["status"], set(reading["hits"])
            check(status in FAILURES | {"ok"} and claims <= valid, "invalid claim or status")
            abstain = reading["abstain"]
            check(isinstance(abstain, bool) and not (abstain and claims), "contradictory abstention")
            check(isinstance(reading["reset"], bool), "reset flag required")
            c["slot_" + status] += 1
            c["unsupported_claims"] += len(claims) if status != "ok" else 0
            if status == "ok":
                ever.update(claims)
            a, b = label["visibility"]
            visible = a == b == "visible"
            known = a == b and a != "uncertain"
            now = label["witness"] if visible else None
            agrees = known and now == goal[i]
            if i >= 11 and spec["event"] == "absence":
                agrees = agrees and a == "absent"
            resolved &= agrees
            if visible:
                appeared.add(now)
                c["visible"] += 1
                c["visible_abstentions"] += int(abstain)
            elif known:
                c["no_evidence"] += 1
                c["correct_withholds"] += int(abstain)
            else:
                c["unresolved_label"] += 1
            if i >= 11 and goal[i] and agrees and status == "ok" and claims == {now} and not revised:
                c[f"first_exclusive_at_{(i-11)*200}ms"] += 1
                revised = True
            if i >= 11 and spec["event"] == "return" and reading["reset"]:
                c["return_resets"] += 1
                c["verified_return_resets"] += int(resolved)
            if i == STEPS-1:
                c["final_label_agrees"] += int(agrees)
                c["current_abstain"] += int(abstain)
                c["current_reject_all"] += int(not abstain and not claims)
                c["current_usable"] += int(status == "ok" and agrees)
                if goal[i]:
                    c["current_scheduled"] += 1
                    c["owner_enrollment_failed"] += int(goal[i] not in valid)
                    c["owner_scorable"] += int(agrees and status == "ok" and now in valid)
                    c["owner_hits"] += int(agrees and status == "ok" and now in claims)
                    c["exclusive_hits"] += int(agrees and status == "ok" and claims == {now})
                    c["no_exclusive_recovery"] += int(not revised)
                else:
                    c["verified_absence_withholds"] += int(agrees and abstain)
                if goal[i] != old:
                    c["old_claims"] += int(old in claims)
                    c["verified_stale"] += int(resolved and old in claims)
                    c["measured_stale"] += int(resolved and status == "ok" and old in claims)
                    c["old_scorable"] += int(resolved and old in valid and status == "ok")
                unrelated = people - {goal[i], old}
                c["unrelated_scheduled"] += len(unrelated)
                c["unrelated_claims"] += len(claims & unrelated)
                if agrees and status == "ok":
                    c["unrelated_scorable"] += len(valid & unrelated)
                    c["unrelated_measured_claims"] += len(claims & unrelated)
        c["fully_verified"] += int(resolved)
        if resolved:
            c["ever_positive"] += len(appeared)
            c["ever_hits"] += len(appeared & ever)
            c["ever_negative"] += len(people - appeared)
            c["ever_wrong"] += len(ever - appeared)
        by_event[spec["event"]].update(c)
        by_population[spec["population"] + "_L" + str(spec["level"])].update(c)
    return dict(enrollment=Counter(enrollment.values()), event=by_event, population=by_population)


def paired(plan, ledger, baseline, candidate):
    """Fixed-rule diagnostic for the two primary endpoints on identical scheduled clips."""
    from random import Random
    from statistics import mean, quantiles

    for submitted in (baseline, candidate):
        score(plan, ledger, submitted)
    out = {}
    for event in ("change", "return"):
        count = Counter()
        differences = defaultdict(list)
        for key, spec in plan["probes"].items():
            if spec["event"] != event:
                continue
            person = spec["first"]
            label = ledger["probes"][key]["slots"][-1]
            verified = (label["visibility"] == ["visible", "visible"]
                        and label["witness"] == expected(spec)[-1])

            def decision(arm):
                result = arm["probes"][key][-1]
                usable = verified and result["status"] == arm["enrollment"][person] == "ok"
                hit = person in result["hits"]
                # Never credit an unsupported return. Still charge unsupported stale claims.
                return usable, int(hit and (event == "change" or usable))

            before, a = decision(baseline)
            after, b = decision(candidate)
            count["scheduled"] += 1
            count["unverified"] += int(not verified)
            count["newly_scorable"] += int(after and not before)
            count["lost_support"] += int(before and not after)
            count["common"] += int(before and after)
            count["common_delta_hits"] += (b - a) * int(before and after)
            beneficial = a - b if event == "change" else b - a
            count["repairs"] += int(beneficial > 0)
            count["regressions"] += int(beneficial < 0)
            differences[spec["family"]].append(beneficial)
        pairs = [mean(d) for d in differences.values()]
        rng = Random(7120)
        draws = [mean(rng.choices(pairs, k=len(pairs))) for _ in range(2000)]
        points = quantiles(draws, n=80, method="inclusive")
        out[event] = dict(count, pairs=len(pairs), benefit=mean(pairs),
                          conditional_97_5=[points[0], points[-1]])
    return out


def main(folder, action, pin=None):
    os.umask(0o077)
    directory = Path(folder).resolve()
    check(not PRIVATE.is_symlink() and directory.is_relative_to(PRIVATE.resolve())
          and directory.is_dir() and directory.stat().st_mode & 0o077 == 0, "private folder required")

    def read(name):
        path = (directory / name).resolve()
        check(path.parent == directory, "private input only")
        return json.loads(path.read_bytes())

    if action == "plan":
        plans = schedule(read("dyads.json"))
        with (directory / "schedule.json").open("x") as out:
            json.dump(plans, out)
        print({k: len(v["people"]) for k, v in plans.items()})
        return
    role = action.split("-")[-1]
    check(role in ROLES, "unknown partition")
    plan, ledger = read("schedule.json")[role], read(role + ".labels.json")
    check(plan == schedule(read("dyads.json"))[role], "schedule differs from roster")
    validate(plan, ledger)
    digest = token(json.dumps([plan, ledger], sort_keys=True))
    if action == "lock-" + role:
        print(digest)
        return
    check(action in ("score-" + role, "paired-" + role) and digest == pin, "schedule or labels changed")
    subject = read(role + ".predictions.json")
    if action.startswith("paired-"):
        result = paired(plan, ledger, read(role + ".baseline.json"), subject)
    else:
        result = score(plan, ledger, subject)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
