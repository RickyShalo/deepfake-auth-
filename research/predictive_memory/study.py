"""Sealed, development-only Phase 1D experiment. Run as a module from the repo root."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import model

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / '.runtime/view_memory/development/observations.npz'
ORIGINAL_LOCK = ROOT / 'results/view-memory/development-lock.json'
PRIVATE_ROOT = ROOT / '.runtime/predictive_memory'
RATIOS = np.array([-.75, -.25, .25, .75])
SLOTS = [1, 3, 5, 7]
FILES = ('docs/PREDICTIVE_MEMORY_PROTOCOL.md', 'research/predictive_memory/model.py',
         'research/predictive_memory/study.py', 'research/predictive_memory/metrics.py')
ARMS = (*model.METHODS, 'slerp')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    # A receipt is visible only after complete serialization.
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def check_files(directory, hashes):
    for name, expected in hashes.items():
        if digest(directory / name) != expected:
            raise ValueError(f'changed input or prediction: {name}')


def roles(people):
    names = [str(person) for person in people]
    if len(set(names)) != len(names) or len(names) < 6:
        raise ValueError('duplicate identity or insufficient role support')
    order = sorted(range(len(names)), key=lambda i: hashlib.sha256(
        ('phase1d-v1:' + names[i]).encode()).digest())
    return [order[i::3] for i in range(3)]


def prepare(work):
    original = read_json(ORIGINAL_LOCK)
    checksum = digest(SOURCE)
    if original['stage'] != 'development' or checksum != original['observations_sha256']:
        raise ValueError('development source differs from the original lock')
    # The importer is the only step permitted to open the combined legacy archive.
    with np.load(SOURCE, allow_pickle=False) as data:
        np.testing.assert_allclose(data['gallery_targets'][[0, 2, 4]], [-.3, 0, .3])
        np.testing.assert_allclose(data['targets'][SLOTS], .3 * RATIOS)
        for i, rows in enumerate(roles(data['people'])):
            np.savez(work / f'inputs{i}.npz', enroll=data['gallery'][rows][:, [0, 2, 4]],
                     reference_pose=data['gallery_yaw'][rows][:, [0, 2, 4]],
                     query_pose=data['probe_yaw'][rows][:, :, SLOTS])
            np.savez(work / f'observed{i}.npz', target=data['probe'][rows][:, :, SLOTS])
    assets = {p.name: digest(p) for p in sorted(work.glob('*.npz'))}
    write_json(work / 'source.json', dict(development_source_sha256=checksum, files=assets))


def fractions(reference, query):
    # gallery, probe, visit, target. Each claim uses its own measured bracket.
    side = (RATIOS > 0).astype(int) * 2
    delta = reference[:, side] - reference[:, 1, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        result = (query[None] - reference[:, None, None, 1, None]) / delta[:, None, None]
    return np.where((delta * RATIOS > 0)[:, None, None], result, np.nan)


def own(matrix):
    i = np.arange(len(matrix))
    return matrix[i, i]


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.full_like(x, np.nan), where=np.isfinite(norm) & (norm > 1e-12))


def spherical(enroll, t):
    views = normalize(enroll)
    front = views[:, 1, None]
    endpoint = views[:, np.where(RATIOS < 0, 0, 2)]
    angle = np.arccos(np.clip((front * endpoint).sum(axis=-1), -1, 1))[:, None, None]
    t = np.where((t > 0) & (t < 1), t, np.nan)
    # sinc stabilizes coincident references. Antipodes have no unique short arc.
    a = (1 - t) * np.sinc((1 - t) * angle / np.pi)
    b = t * np.sinc(t * angle / np.pi)
    value = normalize(a[..., None] * front[:, None, None] + b[..., None] * endpoint[:, None, None])
    return np.where((np.pi - angle > 1e-8)[..., None], value, np.nan)


def forecasts(fitted, inputs):
    enroll = inputs['enroll']
    f = fractions(inputs['reference_pose'], inputs['query_pose'])
    good = np.flatnonzero(np.isfinite(normalize(enroll)).all(axis=(1, 2)))
    donors = np.full(len(enroll), -1, dtype=int)
    if len(good) > 1:
        donors[good] = np.roll(good, -1)
    means = model.predict(fitted, enroll, f, RATIOS, donors)
    means['slerp'] = spherical(enroll, f)
    return means, donors


def load_asset(work, manifest, name):
    check_files(work, {name: manifest[name]})
    with np.load(work / name, allow_pickle=False) as z:
        return dict(z)


def seal(work):
    source = read_json(work / 'source.json')
    if source['development_source_sha256'] != read_json(ORIGINAL_LOCK)['observations_sha256']:
        raise ValueError('wrong development source')
    files = source['files']
    info = []
    saved = {}
    for i in range(3):
        training = (i + 1) % 3
        inputs = load_asset(work, files, f'inputs{training}.npz')
        observed = load_asset(work, files, f'observed{training}.npz')['target']
        f = fractions(inputs['reference_pose'], inputs['query_pose'])
        fitted = model.fit(inputs['enroll'], observed, own(f), RATIOS)
        info.append(dict(fit_group=training, reliability=fitted.reliability,
                         support=fitted.fit_counts, parameter_bytes=fitted.parameter_bytes))
        for role, group in [('cal', (i + 2) % 3), ('held', i)]:
            inputs = load_asset(work, files, f'inputs{group}.npz')
            pred, donor = forecasts(fitted, inputs)
            name = f'{role}{i}.npz'
            np.savez_compressed(work / name, donor=donor, **pred)
            saved[name] = digest(work / name)
    write_json(work / 'predictions.json', dict(source_receipt_sha256=digest(work / 'source.json'),
               code={name: digest(ROOT / name) for name in FILES}, files=saved, folds=info))


def score(work):
    from .metrics import summarize
    lock = read_json(work / 'predictions.json')
    check_files(ROOT, lock['code'])
    check_files(work, {'source.json': lock['source_receipt_sha256'], **lock['files']})
    source = read_json(work / 'source.json')
    panels = []
    for i in range(3):
        panel = {}
        for role, group in [('cal', (i + 2) % 3), ('held', i)]:
            y = normalize(load_asset(work, source['files'], f'observed{group}.npz')['target'])
            inputs = load_asset(work, source['files'], f'inputs{group}.npz')
            with np.load(work / f'{role}{i}.npz', allow_pickle=False) as pred:
                scores = {m: np.einsum('gpvkd,pvkd->gpvk', pred[m], y) for m in ARMS}
                panel[role] = (scores, y, inputs, pred['donor'])
        panels.append(panel)
    return dict(source_sha256=source['development_source_sha256'],
                prediction_lock=lock, statistics=summarize(panels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'predict', 'score'])
    parser.add_argument('--run', default='development-v1', help='fresh private run directory name')
    args = parser.parse_args()
    if not args.run or not all(c.isalnum() or c in '-_' for c in args.run):
        parser.error('use a simple run name')
    os.umask(0o077)
    work = PRIVATE_ROOT / args.run
    if args.stage == 'prepare':
        work.mkdir(parents=True, exist_ok=False, mode=0o700)
        prepare(work)
    elif args.stage == 'predict':
        if (work / 'predictions.json').exists():
            parser.error('predictions already sealed; use a new run for a replay')
        seal(work)
    else:
        if (work / 'aggregate.json').exists():
            parser.error('score already recorded; use a new run for a replay')
        write_json(work / 'aggregate.json', score(work))
    print(f'{args.stage} completed in {work}')


if __name__ == '__main__':
    main()
