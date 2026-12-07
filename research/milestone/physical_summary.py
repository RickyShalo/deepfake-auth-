"""Summarize privately recorded trials and group repeat measurements by source and condition."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from trial_log import STEPS, completed_attempt, load_trials, matches_condition, read_notes, trial_log_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=trial_log_path())
    args = parser.parse_args()
    rows = load_trials(args.log)
    folder = args.log.parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    unavailable = read_notes(folder/"availability.json")
    checklist_ids = set()
    source_conditions = {}
    summaries = []
    lines = ["# Private trial record", "",
             "Each row below concerns one condition. A fresh acquisition can establish a first measurement for that source. Reuse of a source or live setup gives repeated measurements. Source numbers are operator-assigned. The same participant, camera and source can contribute to multiple conditions. Population-level independence is unestablished.", "",
             "| Condition | Completed | Accepted | Distinct source units | Within-condition repeats | Incomplete | Status |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for kind, route, acquisition, _, target, title in STEPS:
        matching = [r for r in rows if matches_condition(r, kind, route, acquisition)]
        completed = [r for r in matching if completed_attempt(r)]
        labeled = [r for r in completed if r.get("source_unit") is not None]
        counts = Counter(r["source_unit"] for r in labeled)
        checklist_ids.update(r["id"] for r in matching)
        family = "clip" if kind == "video_replay" else "live session" if kind == "genuine" and acquisition == "camera" else "still photograph"
        for unit, n in counts.items():
            source_conditions.setdefault(f"{family} {unit}", {})[title] = n
        status = "Recorded" if len(completed)>=target else unavailable.get(kind, "Pending")
        summary = dict(condition=title, status=status, requested=target, completed=len(completed), accepted=sum(r["passed"] for r in completed),
                       distinct_source_units=len(counts), within_condition_repeats=len(labeled)-len(counts),
                       unclassified=len(completed)-len(labeled), incomplete=len(matching)-len(completed),
                       reasons=dict(Counter(r["reason"] for r in matching)),
                       liveness=dict(Counter(r.get("liveness","unclassified") for r in matching)))
        summaries.append(summary)
        lines.append("| {condition} | {completed} | {accepted} | {distinct_source_units} | {within_condition_repeats} | {incomplete} | {status} |".format(**summary))
    lines += ["", "## Shared sources", "",
              "A live session and a photograph can have the same entered number. Source type and number are reported together. Groups can share a participant and setup.", "",
              "| Source type and number | Condition and completed measurements |", "|---|---|"]
    for unit, members in sorted(source_conditions.items()):
        descriptions = ", ".join(f"{name} ({n})" for name, n in members.items())
        lines.append(f"| {unit} | {descriptions} |")
    lines += ["", "## Attempt ledger", "",
              "The selected label is retained alongside the operator’s confirmed medium when available. Supplemental observations with a corrected label retain the measured outcome and have no assigned source for their actual medium. Each challenge has one authentication outcome. A dash indicates an unavailable value.", "",
              "| Local ID | Selected label / route / acquisition | Confirmed medium | Entered unit | Observation | Detector scores | Cosines | Roll angles (°) | Gesture | Yaw | Pair cosine | Prompt | Motion gate | Outcome | Reason |",
              "|---|---|---|---:|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    notes = []
    for r in rows:
        key = (r.get("detector"),r["kind"],r["route"],r.get("acquisition"),r.get("source_unit"))
        group = "unclassified" if key[-1] is None else "repeat" if key in seen else "first for condition"
        if r["observed_kind"] != r["kind"]:
            group = "supplemental · corrected medium"
        elif r["id"] not in checklist_ids:
            group = "outside checklist"
        elif completed_attempt(r):
            seen.add(key)
        else:
            group = "incomplete"
        if r["medium_note"]:
            notes.append(f"- {r['id']} — {r['medium_note']}")
        def numbers(key, digits):
            return " / ".join(f"{f[key]:.{digits}f}" if key in f else "—" for f in r["frames"]) or "—"
        confirmed = r["observed_kind"] if r["medium_note"] else "as labeled"
        gesture = r.get("challenge_mode", "roll") if r["route"] == "challenge" else "—"
        pair = f"{r['pair_cosine']:.4f}" if r.get("pair_cosine") is not None else "—"
        if r.get("cross_frame_required"):
            gesture += " + pair"
        lines.append(f"| {r['id']} | {r['kind']} / {r['route']} / {r.get('acquisition') or '—'} | {confirmed} | {key[-1] or '—'} | {group} | {numbers('score',6)} | {numbers('cosine',4)} | {numbers('tilt_degrees',1)} | {gesture} | {numbers('yaw',3)} | {pair} | {r.get('direction') or '—'} | {r.get('liveness','unclassified')} | {'accepted' if r['passed'] else 'rejected'} | {r['reason']} |")
    if notes:
        lines += ["", "## Operator confirmations and corrections", ""] + notes
    report = dict(conditions=summaries, distinct_source_units=len(source_conditions), source_conditions=source_conditions,
                  additional_records=sum(r["id"] not in checklist_ids for r in rows),
                  corrected_records=sum(r["observed_kind"] != r["kind"] for r in rows))
    for filename, content in (("summary.json", json.dumps(report, indent=2)), ("summary.md", "\n".join(lines))):
        with (folder/filename).open("w") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(content+"\n")
    for summary in summaries:
        print(summary["condition"], summary["completed"], "/", summary["requested"])


if __name__=="__main__":
    main()
