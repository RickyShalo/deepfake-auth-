"""Build the local decision table from stored validation evidence and the external lock."""
import csv
import json
from pathlib import Path

from inventory import RESULT, ROOT

def pct(x): return f'{100*x:.2f}%'

def interpretation(lock, external):
    name = lock['candidate']
    result = lock['comparison']
    cpu = lock['profile_cpu']
    gate = json.loads((RESULT/'mandatory-face-gate.json').read_text())
    checks = json.loads((RESULT/'processing-stress.json').read_text())
    parity = json.loads((RESULT/'baseline-parity.json').read_text())
    lines = ['', '## Locked operating point', '',
             f"The decision threshold is a fake-positive raw logit of {lock['calibration']['threshold_01']:.8f}. The table uses this threshold for every decision and gives 95% Wilson intervals for the real false-positive rate.",
             '', '| Dataset | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | FPR (95% interval) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    with (RESULT/'operating-points.csv').open() as f:
        for r in csv.DictReader(f):
            if r['candidate'] == name and r['operating_point'] == 'fpr_01':
                lines.append(f"| {r['dataset']} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {pct(float(r['accuracy']))} | {pct(float(r['precision']))} | {pct(float(r['recall']))} | {float(r['f1']):.4f} | {pct(float(r['fpr']))} ({pct(float(r['fpr_low95']))}–{pct(float(r['fpr_high95']))}) |")
    lines += ['', '## Interpretation', '',
             f"The selected detector reached {pct(1-result['operational_fnr_01'])} synthetic recall at the primary development operating point and met the latency target. The development protocol therefore stopped before fine-tuning. CPU batch-one median / p95 was {cpu['median_ms']:.2f} / {cpu['p95_ms']:.2f} ms, with {cpu['process_peak_rss_mib']:.0f} MiB peak process RSS. Memory is a process high-water measurement within a backbone profile, shared across its view and head runs.",
             '', '### Face localization and authentication', '']
    if name in gate:
        g = gate[name]
        (_, fp), (fn, _) = g['matrix']
        lines.append(f"On 4,969 real and 4,482 synthetic comparison images, requiring exactly one confident face before the winning whole-image detector raised real rejections to {fp:,} ({pct(g['real_rejection_rate'])}). The two stages passed {fn:,} synthetic images ({pct(g['synthetic_pass_rate'])}). Identity matching, challenge completion and live camera capture are outside this measurement. [Gate counts](../results/development/mandatory-face-gate.json)")
    lines += ['', 'Tight crops covered a median of 39–41% of the frame in the comparison set. Padded crops covered 57–58%. The locator failed on 94 real and eight synthetic images. Those 94 rejections alone exceed the 1.5% real-image budget for any candidate requiring a qualifying crop. [Crop audit](../results/development/crop-audit.json)',
              '', '| Community Forensics view | Paired images | Whole-image AUC | Crop AUC |',
              '|---|---:|---:|---:|']
    with (RESULT/'matched-views.csv').open() as f:
        for row in csv.DictReader(f):
            if row['whole']=='community-whole-pretrained':
                lines.append(f"| {row['alternative']} | {int(row['shared']):,} | {float(row['whole_auc']):.5f} | {float(row['cropped_auc']):.5f} |")
    lines += ['', f"The saved baseline reproduced the app’s 0.50 decision on {sum(v['scores']-v['threshold_changes'] for v in parity.values())} of {sum(v['scores'] for v in parity.values())} jointly scored whole and tight inputs in the parity check. [App parity](../results/development/baseline-parity.json) · [All paired views](../results/development/matched-views.csv)",
              '', '### Image processing sensitivity', '',
              'The following post-lock check uses the same 500 real and 500 synthetic comparison images in every condition. FPR and FNR use the frozen 1% calibration threshold.',
              '', '| Input | Scored | ROC-AUC | FPR | FNR |', '|---|---:|---:|---:|---:|']
    for condition, metrics in checks.items():
        lines.append(f"| {condition} | {metrics['n']:,} | {metrics['auc']:.4f} | {pct(metrics['fpr_01'])} | {pct(metrics['fnr_01'])} |")
    lines.append('')
    lines.append(f"At JPEG quality 80, the locked threshold missed {checks['jpeg80']['matrix_01'][1][0]} of 500 synthetic faces, compared with {checks['original']['matrix_01'][1][0]} on the original bytes. The high ROC-AUC under recompression coexists with a large loss in detection at the fixed operating point.")
    ext = external[name]
    lines += ['', '### Deployment decision', '',
              f"On the retained DiffusionFace images, the development threshold produced {pct(ext['fpr_01'])} real false positives and missed {pct(ext['fnr_01'])} synthetic faces. Calibration on Kaggle yielded a Brier score of {result['brier']:.4f} on its comparison half and {ext['brier']:.4f} on these external images. The two generators and the real-image source constrain how far these numbers transfer. The study used the external set once and made no model or threshold adjustments from its scores.",
              '', f"The observed external real-image FPR {'exceeded' if ext['fpr_01']>.015 else 'met'} the 1.5% development acceptance ceiling. DiffusionFace ADM and SD 2.1 are individually reported because combining them obscures their different detection rates.",
              '', 'The application continues to use the incumbent. A deployment decision requires a representative genuine-camera false-rejection measurement and independent evidence on the intended attack types. This experiment contains no face-swap, physical presentation or live authentication trials. [Processing predictions](../results/development/processing-stress.csv)']
    return lines

def main():
    files=sorted((RESULT/'candidates').glob('*.json'))
    records=[json.loads(p.read_text()) for p in files]
    compiled=[]
    for r in records:
        m=r['comparison']; t=r['profile_mps']
        row=dict(candidate=r['candidate'],n=m['n'],auc=m['auc'],f1=m['f1'],raw_f1=m['raw_f1'],fpr01=m['fpr_01'],fnr01=m['fnr_01'],
                 all_fpr01=m['operational_fpr_01'],all_fnr01=m['operational_fnr_01'],fpr05=m['fpr_05'],fnr05=m['fnr_05'],
                 brier=m['brier'],ece=m['ece'],raw_brier=m['raw_brier'],raw_ece=m['raw_ece'],median_ms=t['median_ms'],p95_ms=t['p95_ms'],
                 process_peak_rss_mib=t['process_peak_rss_mib'],mps_driver_mib=t['mps_driver_mib'],
                 cpu_median_ms=r['profile_cpu']['median_ms'],cpu_p95_ms=r['profile_cpu']['p95_ms'],cpu_rss_mib=r['profile_cpu']['process_peak_rss_mib'])
        compiled.append(row)
    compiled.sort(key=lambda r:(r['all_fpr01']>.015 or r['median_ms']>100,r['all_fnr01'],-r['auc']))
    with (RESULT/'leaderboard.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(compiled[0]))
        w.writeheader();w.writerows(compiled)
    lock=json.loads((RESULT/'locked.json').read_text())['config']
    winner=lock['candidate']
    m=lock['comparison']; t=lock['profile_mps']
    lines=['# Detector comparison','',
           f'**{winner}** won the prespecified comparison. At the threshold fixed on calibration for 1% real-image false positives, its observed all-attempt FPR was {pct(m["operational_fpr_01"])} and its FNR was {pct(m["operational_fnr_01"])}. Its conditional ROC-AUC was {m["auc"]:.4f}. Median single-image inference was {t["median_ms"]:.2f} ms on this host.',
           '', '![Low false-positive region on validation and source-specific rejection at the frozen threshold](../results/development/detector-comparison.png)',
           '', 'Dots mark each model’s threshold selected on the calibration half. Flagging a real image is an error. Flagging a synthetic image is a detection.',
           '', '## Kaggle development results','',
           'F1 uses the calibrated 0.50 boundary. FPR and FNR below use the locked 1% calibration operating point and count an unscored crop as a rejection. The machine-readable table also reports conditional error rates at both operating points, calibration before and after Platt scaling, and memory. [Leaderboard](../results/development/leaderboard.csv)',
           '', '| Candidate | Scored | ROC-AUC | F1 | FPR | FNR | Brier | ECE | Median / p95 ms |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in compiled:
        lines.append(f"| {r['candidate']} | {r['n']:,} | {r['auc']:.4f} | {r['f1']:.4f} | {pct(r['all_fpr01'])} | {pct(r['all_fnr01'])} | {r['brier']:.4f} | {r['ece']:.4f} | {r['median_ms']:.2f} / {r['p95_ms']:.2f} |")
    lines += ['',f"Winner profiling recorded a process high-water RSS of {t['process_peak_rss_mib']:.0f} MiB and {t['mps_driver_mib']:.0f} MiB allocated by the Metal driver. These unified-memory counters can overlap. Timings cover in-memory encoded image through local decision, including localization for crop variants. The host has an Apple M5 Pro and 48 GiB of unified memory. Each profile uses eight warmups and 64 measured inputs. The latency suite ran separately from batched inference and training. Other host workloads were uncontrolled.",
              '', '## Locked DiffusionFace check','']
    ext=json.loads((RESULT/'external-metrics.json').read_text())
    by_source=ext[winner]['by_source']
    lines+=[f"The fixed sample contained 2,000 images. The similarity filter retained {ext[winner]['attempts']:,}, including {by_source['real']['n']:,} real, {by_source['adm']['n']:,} ADM and {by_source['sd21']['n']:,} SD 2.1 images. The one-time evaluation used thresholds, classifier parameters and calibration from Kaggle development. [External sample and exclusions](../results/development/external-inventory.csv)",
            '', '| Candidate | Scored / attempted | ROC-AUC | F1 | Brier | ECE | Real rejected | ADM rejected | SD 2.1 rejected |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for candidate,r in ext.items():
        counts=[f"{r['by_source'][k]['rejected']}/{r['by_source'][k]['n']}" for k in ('real','adm','sd21')]
        lines.append(f"| {candidate} | {r['n']}/{r['attempts']} | {r['auc']:.4f} | {r['f1']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} | "+' | '.join(counts)+' |')
    lines += ['', 'Real rejections are false positives. Rejections for the two synthetic sources show detection coverage at the same operating point. The external result has no role in choosing a replacement from the validation table. Source-specific effects, capture conditions and pretraining overlap constrain interpretation.',
              '', '[Frozen decision](../results/development/locked.json) · [External metrics and confusion matrices](../results/development/external-metrics.json) · [Protocol and research notes](DETECTOR_DEVELOPMENT.md)']
    lines += interpretation(lock, ext)
    parity_changes = []
    for record in records:
        for device in ('mps','cpu'):
            profile = record['profile_'+device]
            if profile['coverage_changes'] or profile['decision_changes']:
                parity_changes.append(f"{record['candidate']} on {device.upper()} had {profile['coverage_changes']} coverage differences. Operating-point decisions differed on {profile['decision_changes']} of {profile['parity_n']} checks")
    lines += ['', '### Batch and single-image parity', '',
              'The batch-one profile repeated 72 calibration images per candidate and device. Small numerical differences and changes in localized crop coordinates can change a score. ' + ('. '.join(parity_changes)+'.' if parity_changes else 'All operating-point decisions and coverage matched the batch run.'),
              '', '[Operating points and Wilson intervals](../results/development/operating-points.csv) · [Independent verification](../results/development/verification.txt)']
    (ROOT/'docs/DETECTOR_RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
