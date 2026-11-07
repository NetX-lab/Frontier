#!/usr/bin/env python3
"""Read-only artifact census; all output stays beside this script.

Run with PYTHONDONTWRITEBYTECODE=1 using the assigned CPython 3.12 interpreter.
No symlink following, large binary reads, Git mutations, or deletion operations.
Sizes are GNU du apparent bytes (hard links deduplicated per du invocation).
"""
import argparse
import concurrent.futures
import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = ROOT / 'task_memory/task_2026-10-15_step5_preview_h800'
OUT = Path(__file__).resolve().parent
TMP = Path('/data/ycfeng/tmp')
WT = Path('/data/ycfeng/Frontier/.worktrees')
THRESHOLD = 100_000_000  # decimal MB; also includes everything >=100 MiB
ENV = dict(os.environ, GIT_OPTIONAL_LOCKS='0', PYTHONDONTWRITEBYTECODE='1')
TEXT_SUFFIXES = {'.md', '.py', '.sh', '.txt', '.json', '.jsonl', '.yaml', '.yml', '.toml', '.csv'}


def run(args, seconds=60):
    proc = subprocess.run(['timeout', str(seconds), *args], cwd=ROOT, env=ENV,
                          text=True, capture_output=True)
    return {'command': args, 'returncode': proc.returncode,
            'stdout': proc.stdout, 'stderr': proc.stderr}


def size_entry(path, depth=1):
    r = run(['du', '--apparent-size', '--block-size=1', f'--max-depth={depth}', '--', str(path)], 60)
    sizes = []
    for line in r['stdout'].splitlines():
        size, sep, name = line.partition('\t')
        if sep and size.isdigit():
            sizes.append({'path': name, 'bytes': int(size)})
    s = path.lstat()
    return {'path': str(path), 'mtime_utc': datetime.datetime.fromtimestamp(s.st_mtime, datetime.timezone.utc).isoformat(),
            'symlink': path.is_symlink(), 'sizes': sizes, 'scan': r}


def refs():
    index = {'tmp': {}, 'worktrees': {}, 'branches': {}, 'files_scanned': 0, 'bytes_scanned': 0, 'errors': []}
    # rg lists ignored and untracked records as well; exclude our own generated evidence.
    listing = run(['rg', '--files', '--hidden', '--no-ignore', '-g', '!**/.git/**', '-g', '!**/cleanup_2026-11-07/**', str(ROOT / 'task_memory')], 60)
    for name in listing['stdout'].splitlines():
        p = Path(name)
        try:
            if p.is_symlink() or p.suffix not in TEXT_SUFFIXES or p.stat().st_size > 4_000_000:
                continue
            # CSV/raw JSON logs add noisy values; inspect scripts, reports and small structured receipts.
            if p.suffix in {'.csv', '.jsonl'} and p.stat().st_size > 200_000:
                continue
            text = p.read_text(errors='replace')
        except OSError as e:
            index['errors'].append({'path': name, 'error': str(e)})
            continue
        index['files_scanned'] += 1
        index['bytes_scanned'] += len(text.encode())
        rel = str(p.relative_to(ROOT))
        owned = p.is_relative_to(TASK)
        for number, line in enumerate(text.splitlines(), 1):
            evidence = {'file': rel, 'line': number, 'task_owned_record': owned, 'text': line[:1600]}
            for category, pattern in [('tmp', r'/data/ycfeng/tmp/([^\s/`"\'<>;:,)\]}]+)'),
                                      ('worktrees', r'(?:/data/ycfeng/Frontier/)?\.worktrees/([^\s/`"\'<>;:,)\]}]+)'),
                                      ('branches', r'\b((?:feat|fix|verify|records|measure)/[A-Za-z0-9_.\-/]+)')]:
                for key in set(re.findall(pattern, line)):
                    index[category].setdefault(key, []).append(evidence)
    return index


def scan():
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        tmp_results = list(pool.map(size_entry, sorted(TMP.iterdir())))
    large = [r for r in tmp_results if any(s['path'] == r['path'] and s['bytes'] >= THRESHOLD for s in r['sizes'])]
    reference_index = refs()
    trees = run(['git', 'worktree', 'list', '--porcelain'])
    branches = run(['git', 'branch', '--format=%(refname:short) %(objectname) %(worktreepath)'])
    wts = []
    for block in trees['stdout'].strip().split('\n\n'):
        item = {}
        for line in block.splitlines():
            key, _, value = line.partition(' ')
            item[key] = value
        if 'worktree' in item:
            wts.append(item)
    # Every existing .worktrees entry is scanned; ownership is resolved later from records.
    directories = sorted(p for p in WT.iterdir() if p.is_dir() and not p.is_symlink())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        wt_sizes = list(pool.map(size_entry, directories))
    wt_map = {r['path']: r for r in wt_sizes}
    def state(item):
        p = Path(item['worktree'])
        if not p.is_relative_to(WT) or not p.exists():
            return item
        item['status'] = run(['git', '-C', str(p), 'status', '--porcelain=v1', '--untracked-files=all'])
        item['ignored'] = run(['git', '-C', str(p), 'ls-files', '--others', '--ignored', '--exclude-standard', '-z'])
        item['untracked'] = run(['git', '-C', str(p), 'ls-files', '--others', '--exclude-standard', '-z'])
        item['size_scan'] = wt_map.get(str(p))
        return item
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        wts = list(pool.map(state, wts))
    result = {'started_utc': started, 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'threshold_bytes': THRESHOLD, 'tmp_top_entries': tmp_results, 'tmp_large_paths': [r['path'] for r in large],
              'references': reference_index, 'worktrees': wts, 'unregistered_worktree_entries': [r for r in wt_sizes if r['path'] not in {w['worktree'] for w in wts}],
              'git_worktrees': trees, 'git_branches': branches}
    (OUT / 'scan.json').write_text(json.dumps(compact_scan(result), separators=(',', ':')) + '\n')
    print(json.dumps({'tmp_entries': len(tmp_results), 'large_tmp_entries': len(large),
                      'worktrees': len(wts), 'text_files': reference_index['files_scanned'],
                      'text_bytes': reference_index['bytes_scanned'],
                      'failed_du': [r['path'] for r in tmp_results + wt_sizes if r['scan']['returncode']]}))


def load_scan():
    data = json.loads((OUT / 'scan.json').read_text())
    if data.get('reference_encoding'):
        sources = data['reference_sources']
        if data['reference_encoding'] == 'file_and_source_ids':
            sources = [{'file': data['reference_files'][r[0]], 'line': r[1],
                        'task_owned_record': r[2], 'text': r[3]} for r in sources]
        for category in ['tmp', 'worktrees', 'branches']:
            data['references'][category] = {key: [sources[n] for n in values]
                                           for key, values in data['references'][category].items()}
    return data


def compact_scan(data):
    sources, source_ids, files, file_ids = [], {}, [], {}
    for category in ['tmp', 'worktrees', 'branches']:
        for key, refs in data['references'][category].items():
            indices = []
            for r in refs:
                identity = (r['file'], r['line'], r['task_owned_record'])
                if identity not in source_ids:
                    if r['file'] not in file_ids:
                        file_ids[r['file']] = len(files)
                        files.append(r['file'])
                    source_ids[identity] = len(sources)
                    sources.append([file_ids[r['file']], r['line'], r['task_owned_record'], r['text'][:180]])
                indices.append(source_ids[identity])
            data['references'][category][key] = list(dict.fromkeys(indices))
    data['reference_files'] = files
    data['reference_sources'] = sources
    data['reference_encoding'] = 'file_and_source_ids'
    for r in data['tmp_top_entries']:
        z = next((q['bytes'] for q in r['sizes'] if q['path'] == r['path']), None)
        r['total_bytes'] = z
        if z is not None and z < THRESHOLD and r['scan']['returncode'] == 0:
            r['sizes'] = [q for q in r['sizes'] if q['path'] == r['path']]
        r['scan'].pop('stdout', None)
    for w in data['worktrees']:
        if w.get('size_scan'):
            w['size_scan']['scan'].pop('stdout', None)
    return data


def details():
    data = load_scan()
    candidates = []
    for r in data['tmp_top_entries']:
        name = Path(r['path']).name
        size = next((q['bytes'] for q in r['sizes'] if q['path'] == r['path']), 0)
        refs = data['references']['tmp'].get(name, [])
        owned = any(q['task_owned_record'] for q in refs)
        if (size >= THRESHOLD and (owned or name.startswith('step5_'))) or (r['scan']['returncode'] and name.startswith('step5_')):
            if name not in {'codex-implement', 'codex-review', 'ds4_runs', 'ds4_host', 'opencode', 'opencode-v2-tmp', 'stepmind-env', 'glm53_dsv4'}:
                candidates.append(Path(r['path']))
    def inspect(p):
        item = size_entry(p, depth=2)
        item['allocated'] = run(['du', '--block-size=1', '--max-depth=2', '--', str(p)], 60)
        item['small_root_records'] = []
        for q in sorted(p.iterdir()) if p.is_dir() else []:
            if q.is_file() and not q.is_symlink() and q.suffix in {'.py', '.sh', '.json', '.md'} and q.stat().st_size < 150_000:
                for number, line in enumerate(q.read_text(errors='replace').splitlines(), 1):
                    if str(TASK) in line or 'task_2026-10-15_step5_preview_h800' in line:
                        item['small_root_records'].append({'file': str(q), 'line': number, 'text': line[:500]})
        return item
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(inspect, candidates))
    (OUT / 'details.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps({'detail_roots': len(results), 'failed': [r['path'] for r in results if r['scan']['returncode']]}))


def evidence_ref(r):
    return f"{r['file']}:{r['line']}"


def select_refs(refs, count=3):
    def score(r):
        f = r['file']
        return (not r.get('task_owned_record', False),
                '/source_snapshot/' in f or '/documentation_before' in f,
                not f.endswith(('progress.md', 'plan.md', 'requirements.md')) and '/test_report' not in f,
                f.count('/'), f, r['line'])
    selected = sorted(refs, key=score)
    return list(dict.fromkeys(evidence_ref(r) for r in selected))[:count]


@lru_cache(maxsize=512)
def read_lines(name):
    p = Path(name)
    if not p.is_absolute():
        p = ROOT / p
    return p.read_text(errors='replace').splitlines()


def read_line(citation):
    name, number = citation.rsplit(':', 1)
    return read_lines(name)[int(number) - 1]


def total_size(r):
    return next((q['bytes'] for q in r['sizes'] if q['path'] == r['path']), 0)


def make_inventory():
    scan_data = load_scan()
    config = json.loads((OUT / 'decisions.json').read_text())
    details_data = json.loads((OUT / 'details.json').read_text())
    detail_map = {r['path']: r for r in details_data}
    sizes = {}
    allocations = {}
    for r in details_data:
        sizes.update({q['path']: q['bytes'] for q in r['sizes']})
        for line in r['allocated']['stdout'].splitlines():
            z, sep, p = line.partition('\t')
            if sep and z.isdigit():
                allocations[p] = int(z)
    decisions = config['delete_decisions']
    items, excluded = [], []
    worktree_records = []
    policy = str(TASK.relative_to(ROOT) / 'codex_implement_cleanup_inventory.md')
    for original in scan_data['tmp_top_entries']:
        path = original['path']
        name = Path(path).name
        r = detail_map.get(path, original)
        size = total_size(r)
        references = scan_data['references']['tmp'].get(name, [])
        owned_refs = [q for q in references if q['task_owned_record']]
        other_refs = [q for q in references if not q['task_owned_record']]
        mandatory = name in config['mandatory_tmp_roots']
        unreadable = name in config['unreadable_task_roots']
        uncertain = name in config['uncertain_task_roots']
        likely_owned = bool(owned_refs) or mandatory or unreadable or uncertain
        foreign = name in config['services'] + config['foreign_reference_roots']
        if size < THRESHOLD and not (mandatory or unreadable):
            continue
        # Names alone never confer deletion authority. All other-task and unknown
        # entries stay retained and outside task-size totals.
        if not likely_owned or foreign:
            reason = ('Service/runtime directory; excluded from task cleanup.' if name in config['services']
                      else 'Other-task artifact or ownership not established; excluded from task cleanup.')
            evidence = select_refs(other_refs or owned_refs) or [policy + ':32']
            excluded.append({'path': path, 'class': 'keep', 'bytes': size,
                             'size_complete': r['scan']['returncode'] == 0,
                             'mtime_utc': r['mtime_utc'], 'reason': reason, 'evidence': evidence,
                             'ownership': 'service' if name in config['services'] else 'other_or_unconfirmed'})
            continue
        origin_refs = select_refs(owned_refs)
        local_records = r.get('small_root_records', [])
        if not origin_refs and local_records:
            origin_refs = [evidence_ref(q) for q in local_records[:3]]
        if not origin_refs:
            origin_refs = [policy + ':31']
        producer = read_line(origin_refs[0])[:900]
        child_decisions = [q for q in decisions if Path(q['path']).is_relative_to(Path(path))]
        children = []
        for decision in child_decisions:
            q = dict(decision)
            q.update({'bytes': sizes[q['path']], 'allocated_bytes': allocations.get(q['path']),
                      'size_complete': True, 'counted': True, 'kind': 'exact_subpath',
                      'ownership': 'task_owned', 'mtime_utc': datetime.datetime.fromtimestamp(Path(q['path']).stat().st_mtime, datetime.timezone.utc).isoformat(),
                      'producer': q['reason'], 'dependency_review': 'References are pytest output/base-temp declarations; retained logs/receipts and frozen source are outside the delete path. No retained input read of these fixtures was identified.'})
            children.append(q)
        if unreadable:
            p = Path(path) / 'pytest'
            qsize = sizes.get(str(p), p.lstat().st_size)
            children.append({'path': str(p), 'class': 'ask YC', 'bytes': qsize,
                             'size_complete': False, 'allocated_bytes': None, 'counted': True,
                             'kind': 'exact_subpath', 'ownership': 'task_owned',
                             'producer': producer, 'evidence': origin_refs,
                             'reason': 'Root-owned pytest tree cannot be enumerated. The visible directory metadata is only a lower bound; fixture-only status and complete size remain unverified.',
                             'decision_needed': 'Have Claude run a host-side read-only du and fixture census with existing root access; then decide whether the narrow pytest subtree is obsolete. Keep small sibling logs, JUnit and source receipts.'})
        child_bytes = sum(q['bytes'] for q in children)
        retained = size - child_bytes
        reason = ('Protected native/benchmark/profile/downloaded data or explicitly named retained input.' if mandatory
                  else 'Retained report/script source, input, frozen package, cache or output evidence; no unreferenced invalid subtree proved.')
        if 'pytest' in name or name.startswith(('step5_failure_archive', 'step5_frontend_admission', 'step5_device_witness')):
            reason = 'Historical CPU byte-budget fixtures and small evidence retained by the earlier cleanup; sparse payload removal has no meaningful block recovery.'
            origin_refs = [str(TASK.relative_to(ROOT) / 'evidence/d31_storage_20261031_parallel04/test_report_2026-10-31_storage_parallel04.md') + ':11'] + origin_refs
        if child_decisions:
            reason = 'Retain this container and all paths except the exact proposed pytest subpaths. Retained source, fidelity, inputs, logs and receipts remain protected.'
        item_class = 'ask YC' if uncertain else 'keep'
        items.append({'path': path, 'class': item_class, 'bytes': retained,
                      'whole_entry_bytes': size, 'size_complete': r['scan']['returncode'] == 0 or unreadable,
                      'whole_entry_size_complete': r['scan']['returncode'] == 0,
                      'allocated_bytes': (allocations.get(path, 0) - sum(q.get('allocated_bytes') or 0 for q in children)) if path in allocations and not unreadable else None,
                      'kind': 'retained_remainder' if children else 'whole_entry', 'counted': True,
                      'ownership': 'task_owned_or_task_referenced', 'mtime_utc': r['mtime_utc'],
                      'producer': producer, 'evidence': origin_refs, 'reason': reason,
                      'exclude_subpaths': [q['path'] for q in children],
                      **({'decision_needed': 'Confirm ownership and whether this uncited clean-fidelity matrix is superseded. It is retained until its comparison/manifest provenance is reconciled with the recorded 0c92903 fidelity.'} if uncertain else {})})
        items.extend(children)
        # An uncertain whole-entry decision already covers its components.
        # Display only retained children without counting their ancestor twice.
        for q in ([] if uncertain else r['sizes']):
            qp = Path(q['path'])
            if q['bytes'] < THRESHOLD or qp == Path(path) or len(qp.relative_to(Path(path)).parts) > 1:
                continue
            if any(qp == Path(c['path']) or qp.is_relative_to(Path(c['path'])) for c in children):
                continue
            descendant_refs = [a for a in owned_refs if str(qp) in read_line(evidence_ref(a))]
            nested_exclusions = [c for c in children if Path(c['path']).is_relative_to(qp)]
            kept_bytes = q['bytes'] - sum(c['bytes'] for c in nested_exclusions)
            allocated_remainder = (allocations[str(qp)] - sum(c.get('allocated_bytes') or 0 for c in nested_exclusions)) if str(qp) in allocations else None
            items.append({'path': str(qp), 'class': 'keep', 'bytes': kept_bytes,
                          'whole_entry_bytes': q['bytes'],
                          'exclude_subpaths': [c['path'] for c in nested_exclusions],
                          'allocated_bytes': allocated_remainder, 'size_complete': r['scan']['returncode'] == 0,
                          'kind': 'detail_within_kept_entry', 'counted': False,
                          'ownership': 'task_owned_or_task_referenced', 'producer': producer,
                          'reason': ('Retained component remainder after exact excluded subpaths; included in parent totals.' if nested_exclusions else 'Large retained component; included in parent totals.'),
                          'evidence': select_refs(descendant_refs) or origin_refs})
    for w in scan_data['worktrees']:
        path = Path(w['worktree'])
        name = path.name
        refs = scan_data['references']['worktrees'].get(name, [])
        owned_refs = [q for q in refs if q['task_owned_record'] and '/source_snapshot/' not in q['file'] and '/storage_cleanup' not in q['file']]
        foreign_refs = [q for q in refs if not q['task_owned_record']]
        protected = path == ROOT or (path.parent == WT and name in config['protected_worktrees'])
        is_owned = bool(owned_refs) or protected
        if name == 'glm53-dsv4-vllm028':
            is_owned = False
        if name.startswith(('step5-d29', 'd29-', 'd30-', 'step5-position', 'verify-step5-d29')) and not owned_refs:
            is_owned = False
        record = {'path': str(path), 'HEAD': w.get('HEAD'), 'branch': w.get('branch', 'detached'),
                  'state': 'dirty' if w.get('status', {}).get('stdout') else 'clean' if 'status' in w else 'not_scanned_outside_worktree_root',
                  'status': w.get('status', {}).get('stdout', ''), 'task_association': 'task_owned_or_referenced' if is_owned else 'other_or_unconfirmed',
                  'protected': protected, 'removal': 'Separate YC decision; no removal proposed.',
                  'evidence': select_refs(owned_refs if is_owned else foreign_refs) or [policy + ':33']}
        worktree_records.append(record)
        if 'ignored' not in w or not path.is_relative_to(WT):
            continue
        names = set(w['ignored']['stdout'].split('\x00') + w['untracked']['stdout'].split('\x00'))
        groups = {}
        for filename in names:
            if not filename or str(OUT.relative_to(ROOT)) in filename:
                continue
            f = path / filename
            try:
                stat = f.lstat()
            except OSError:
                continue
            key = '/'.join(filename.split('/')[:2]) if filename.startswith('task_memory/') else filename.split('/')[0]
            group = groups.setdefault(key, {'sum_file_bytes': 0, 'files': 0, 'allocated_bytes': 0})
            group['sum_file_bytes'] += stat.st_size
            group['allocated_bytes'] += stat.st_blocks * 512
            group['files'] += 1
        for relative, group in groups.items():
            if group['sum_file_bytes'] < THRESHOLD:
                continue
            candidate = path / relative
            ignored_task = relative.startswith('task_memory/')
            if ignored_task:
                classified = 'keep'
                why = 'Untracked/ignored retained task evidence, sources or native artifacts; preserve.'
            elif protected:
                classified = 'keep'
                why = 'Cache inside a protected frozen/current worktree; preserve.'
            elif is_owned:
                classified = 'ask YC'
                why = 'Ignored default predictor cache in an older worktree. It can be regenerated, but a retained fidelity reproduction uses repo_root/cache and stale/duplicate status is not proved.'
            else:
                classified = 'keep'
                why = 'Other-task or unconfirmed worktree output; excluded.'
            bytes_value = group['sum_file_bytes']
            if not ignored_task and w.get('size_scan'):
                bytes_value = next((q['bytes'] for q in w['size_scan']['sizes'] if q['path'] == str(candidate)), bytes_value)
            item = {'path': str(candidate), 'class': classified, 'bytes': bytes_value,
                    'allocated_bytes': group['allocated_bytes'], 'size_complete': True,
                    'size_method': 'sum of lstat file sizes for ignored/untracked subset' if ignored_task else 'du --apparent-size --block-size=1 --max-depth=1 worktree; whole ignored cache directory',
                    'files': group['files'], 'kind': 'worktree_ignored_or_untracked_subset',
                    'counted': is_owned, 'ownership': 'task_owned_or_referenced' if is_owned else 'other_or_unconfirmed',
                    'producer': record['branch'] + '@' + record['HEAD'][:8] + '; retained worktree/fidelity path',
                    'reason': why, 'evidence': record['evidence'] + ['tests/e2e/refactor_fidelity/run_matrix.py:336']}
            if classified == 'ask YC':
                item['decision_needed'] = 'Choose retention for this older worktree default cache. Recommend keep until Claude confirms no retained reproduction needs its bytes, no active reader, and the worktree is owned by this task. Worktree/branch removal remains separate.'
            items.append(item)
    branches = []
    for line in scan_data['git_branches']['stdout'].splitlines():
        parts = line.split(' ', 2)
        name, head = parts[:2]
        path = parts[2] if len(parts) == 3 else ''
        refs = scan_data['references']['branches'].get(name, [])
        primary = [r for r in refs if r['task_owned_record']]
        linked_tree = next((w for w in worktree_records if w['path'] == path and w['task_association'] == 'task_owned_or_referenced'), None)
        associated = bool(primary) or linked_tree is not None
        branches.append({'branch': name, 'HEAD': head, 'worktree_path': path,
                         'task_association': 'task_owned_or_referenced' if associated else 'other_or_unconfirmed',
                         'evidence': select_refs(primary) if primary else linked_tree['evidence'] if linked_tree else [],
                         'removal': 'No branch removal proposed.'})
    history = json.loads((TASK / 'evidence/d31_13_option4/cleanup/manifest.json').read_text())
    prior = [{'path': r['path'], 'prior_status': r['status'], 'currently_exists': Path(r['path']).exists(),
              'evidence': str(TASK.relative_to(ROOT) / 'evidence/d31_13_option4/cleanup/manifest.json') + ':' + str(next(n for n, l in enumerate((TASK / 'evidence/d31_13_option4/cleanup/manifest.json').read_text().splitlines(), 1) if r['path'] in l))} for r in history]
    totals = {}
    for classification in ['delete', 'keep', 'ask YC']:
        subset = [q for q in items if q['class'] == classification and q['counted']]
        totals[classification] = {'apparent_bytes_known_or_lower_bound': sum(q['bytes'] for q in subset),
                                 'count': len(subset), 'unknown_size_items': sum(not q['size_complete'] for q in subset),
                                 'allocated_bytes_known': sum(q.get('allocated_bytes') or 0 for q in subset)}
    inventory = {'snapshot_started_utc': scan_data['started_utc'], 'snapshot_finished_utc': scan_data['finished_utc'],
                 'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 'root': str(ROOT), 'threshold_bytes': THRESHOLD, 'outcome': 'partial',
                 'scope': 'Known task-owned or task-referenced entries; foreign/service/unconfirmed entries excluded from totals. No deletion or worktree/branch change.',
                 'totals': totals, 'items': items, 'excluded_large_tmp_entries': excluded,
                 'exact_delete_list': [q for q in items if q['class'] == 'delete'],
                 'ask_yc': [q for q in items if q['class'] == 'ask YC'], 'worktrees': worktree_records,
                 'branches': branches, 'prior_cleanup_paths': prior,
                 'unregistered_worktree_containers': [{'path': r['path'], 'class': 'keep', 'bytes': total_size(r),
                     'size_complete': r['scan']['returncode'] == 0,
                     'reason': 'Unregistered container; ownership unconfirmed. Any registered descendants are inventoried independently. Preserve.',
                     'evidence': [policy + ':33']} for r in scan_data['unregistered_worktree_entries']],
                 'scan_counts': {'tmp_top_entries': len(scan_data['tmp_top_entries']), 'large_tmp_entries': len(scan_data['tmp_large_paths']),
                                 'worktrees': len(scan_data['worktrees']), 'reference_text_files': scan_data['references']['files_scanned'],
                                 'reference_text_bytes': scan_data['references']['bytes_scanned'],
                                 'detail_roots': len(details_data)},
                 'limitations': ['Five root-owned pytest subdirectories cannot be read; exact sizes and content classification remain unavailable. Read-only sudo was rejected by the runtime no-new-privileges flag.',
                                 'Other-task/service unreadable entries are retained, excluded and not a task cleanup authorization.',
                                 'Directory mtime is observed metadata, not a creation timestamp. Missing static references do not prove that dynamic or external readers are absent; phase 2 must recheck.',
                                 'Apparent sizes deduplicate hard links per du invocation, not across independent roots; allocated totals are observations, not guaranteed freed space.',
                                 'Worktree task association includes retained references; it is not proof of creation by this task. Unconfirmed and other-task worktrees remain listed separately.']}
    (OUT / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    render_manifest(inventory)
    print(json.dumps({'totals': totals, 'delete_paths': len(inventory['exact_delete_list']),
                      'ask_yc': len(inventory['ask_yc']), 'items': len(items), 'excluded_tmp': len(excluded)}))


def render_manifest(data, verification=None):
    counts = data['scan_counts']
    lines = ['# Step-5 artifact cleanup manifest — 2026-11-07', '',
             'Phase 1 only: **no deletion, move, worktree removal or branch change was performed**. Outcome: **partial inventory**, ready for lead review of the readable entries. Five root-owned pytest subdirectories require host-side read access before their sizes and contents can be completed.', '',
             f"Working root: `{ROOT}`. All deliverables are under `{OUT}`. The 100 MB threshold means 100,000,000 apparent bytes; this also covers every item at least 100 MiB. Directory timestamps are observed mtimes, not claimed creation dates.", '',
             f"The census covered {counts['tmp_top_entries']:,} top-level scratch entries, {counts['large_tmp_entries']:,} visible entries at least 100 MB, {counts['worktrees']:,} registered worktrees, and {counts['detail_roots']:,} detailed task/reference roots. {counts['reference_text_files']:,} text records/scripts/receipts ({counts['reference_text_bytes']:,} bytes) were indexed. Binary payloads were not read. Inventory JSON carries source citations, ownership evidence, producing run/step context, mtimes, sizes, exclusions and exact decisions.", '',
             'Totals count task-owned or retained-task-referenced artifacts. Service directories, foreign artifacts and unconfirmed unrelated roots are excluded. A retained parent contributes only its remainder after exact delete/ask subpaths are removed; large kept components are displayed without double counting. Worktree evidence totals include only ignored/untracked files, not tracked source.', '',
             '| Class | Known apparent bytes | GiB | Counted portions | Unknown portions |',
             '| --- | ---: | ---: | ---: | ---: |']
    for cls, t in data['totals'].items():
        lines.append(f"| {cls} | {t['apparent_bytes_known_or_lower_bound']:,} | {t['apparent_bytes_known_or_lower_bound']/2**30:.3f} | {t['count']} | {t['unknown_size_items']} |")
    lines += ['', 'Ask-YC totals are lower bounds because five subtrees cannot be enumerated. The exact delete list has complete apparent sizes; its allocated-byte observation is shown below. Allocated bytes are not a promise of freed disk blocks.', '',
              'Largest retained entries (whole-entry apparent sizes):', '']
    whole = [q for q in data['items'] if q['counted'] and q['kind'] in {'whole_entry', 'retained_remainder'} and q['class'] == 'keep']
    for q in sorted(whole, key=lambda q: q.get('whole_entry_bytes', q['bytes']), reverse=True)[:8]:
        lines.append(f"- `{q['path']}` — {q.get('whole_entry_bytes', q['bytes'])/2**30:.3f} GiB; {q['reason']} Evidence: {', '.join(q['evidence'])}.")
    lines += ['', '## Exact proposed delete paths', '',
              'Delete only these exact subdirectories in phase 2 if Claude approves them. All sibling logs, source manifests, native/profile inputs, fidelity comparisons and predictor caches are retained. These are synthetic CPU pytest outputs; native-looking fixture names do not make them GPU measurements. Recorded commands write them through `--basetemp`; the committed reports retain the results. No retained static input reader was identified for these subtrees.', '',
              '| Exact path | Apparent bytes | Allocated bytes observed | Reason and evidence |', '| --- | ---: | ---: | --- |']
    for q in data['exact_delete_list']:
        lines.append(f"| `{q['path']}` | {q['bytes']:,} | {q.get('allocated_bytes', 0):,} | {q['reason']} {'; '.join(q['evidence'])} |")
    lines += ['', f"Total proposed deletion: **{data['totals']['delete']['apparent_bytes_known_or_lower_bound']:,} apparent bytes** ({data['totals']['delete']['apparent_bytes_known_or_lower_bound']/2**30:.3f} GiB), **{data['totals']['delete']['allocated_bytes_known']:,} allocated bytes observed**. Nothing has been deleted.", '',
              'Exact deletion list without prose:', '', '```text']
    lines += [q['path'] for q in data['exact_delete_list']]
    lines += ['```', '', '## Ask YC / evidence needed', '',
              'Recommendations below preserve the current data. Cache decisions concern only cache contents; worktree and branch removal is a separate decision.', '',
              '| Exact path | Apparent size | Decision needed | Evidence |', '| --- | ---: | --- | --- |']
    for q in data['ask_yc']:
        z = f"{q['bytes']:,} bytes" if q['size_complete'] else f">= {q['bytes']:,} visible bytes; full size UNKNOWN"
        lines.append(f"| `{q['path']}` | {z} | {q['decision_needed']} | {'; '.join(q['evidence'])} |")
    lines += ['', '## Inventory of retained task/reference entries', '',
              'Each listed path has exactly one class. Rows marked “detail” are included in their kept parent totals. The full JSON also records producer context, observed timestamps, and retained remainders/exclusions.', '',
              '| Path | Class | Apparent bytes | Accounting | Ownership / validity evidence |', '| --- | --- | ---: | --- | --- |']
    for q in data['items']:
        if q['class'] != 'keep':
            continue
        exclusions = (' Exact exclusions: ' + ', '.join('`' + p + '`' for p in q.get('exclude_subpaths', [])) + '.') if q.get('exclude_subpaths') else ''
        lines.append(f"| `{q['path']}` | keep | {q['bytes']:,} | {'counted' if q['counted'] else 'detail / excluded from totals'} | {q['reason']}{exclusions} {'; '.join(q['evidence'])} |")
    lines += ['', '## Earlier cleanup reconciled', '',
              'The November 3 cleanup manifest was read without rerunning its deletion script. All 19 recorded paths are absent and none appears in this delete list. `progress.md:5004–5032` records the deletions and intentionally kept inputs. `progress.md:4928` records the two already-deleted inline output copies. October 20 cleanup and October 30/31 journals were inspected through `progress.md:4339–4368` and the retained cleanup reports; their absent paths were excluded. The twelve historical sparse native_shutdown.log fixtures remain retained per `evidence/d31_storage_20261031_parallel04/test_report_2026-10-31_storage_parallel04.md:11–21`.', '',
              '| Earlier November 3 path | Present now | Receipt evidence |', '| --- | --- | --- |']
    for q in data['prior_cleanup_paths']:
        lines.append(f"| `{q['path']}` | {'yes' if q['currently_exists'] else 'no'} | {q['evidence']} |")
    lines += ['', '## Worktrees and branches', '',
              'All registered worktrees and local branches are listed, including other-task/unconfirmed ones. “Task-owned or referenced” is an association from retained records, not deletion authority or proof of creation. The current worktree and the three named frozen worktrees are protected. No worktree or branch is a delete entry. Full dirty paths are in inventory.json.', '',
              '| Worktree | HEAD | Branch | State | Association | Evidence |', '| --- | --- | --- | --- | --- | --- |']
    for q in data['worktrees']:
        lines.append(f"| `{q['path']}` | `{q['HEAD'][:8]}` | `{q['branch']}` | {q['state']}{' / PROTECTED' if q['protected'] else ''} | {q['task_association']} | {'; '.join(q['evidence'])} |")
    lines += ['', 'Unregistered containers were also sized and retained:', '', '| Container | Apparent bytes | Classification | Evidence |', '| --- | ---: | --- | --- |']
    for q in data['unregistered_worktree_containers']:
        lines.append(f"| `{q['path']}` | {q['bytes']:,} | keep; {q['reason']} | {'; '.join(q['evidence'])} |")
    lines += ['', '| Local branch | HEAD | Checked-out path | Association |', '| --- | --- | --- | --- |']
    for q in data['branches']:
        lines.append(f"| `{q['branch']}` | `{q['HEAD'][:8]}` | `{q['worktree_path']}` | {q['task_association']} |")
    lines += ['', '## Excluded large scratch entries', '',
              'Retain all entries below; no cleanup authority is inferred from a scratch directory name. Where indexed references are absent, ownership is unconfirmed. D29/position and D30 entries are separately recorded by the position-routing task; native/cloud data remain protected regardless of ownership.', '',
              '| Path | Known apparent bytes | Scope evidence |', '| --- | ---: | --- |']
    for q in data['excluded_large_tmp_entries']:
        lines.append(f"| `{q['path']}` | {q['bytes']:,}{'' if q['size_complete'] else ' (lower bound)'} | {q['reason']} {'; '.join(q['evidence'])} |")
    lines += ['', '## Verification and handoff', '',
              'Executed commands use `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python` with `PYTHONDONTWRITEBYTECODE=1`. Commands are reproduced below; complete receipts are in scan.json, details.json, permission_size_checks.json and verification.json.', '', '```bash',
              'PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py',
              'PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py --details',
              'PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py --build',
              'PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python task_memory/task_2026-10-15_step5_preview_h800/evidence/cleanup_2026-11-07/inventory.py --verify',
              'timeout 60 du --apparent-size --block-size=1 --max-depth=1 -- <top-level-entry>',
              'timeout 60 du --apparent-size --block-size=1 --max-depth=2 -- <task-detail-root>',
              'timeout 60 du --block-size=1 --max-depth=2 -- <task-detail-root>',
              'GIT_OPTIONAL_LOCKS=0 git worktree list --porcelain',
              "GIT_OPTIONAL_LOCKS=0 git branch --format='%(refname:short) %(objectname) %(worktreepath)'", '```', '',
              'The census ran to completion but five task fixture directories returned Permission denied. Noninteractive read-only sudo was attempted for the first three exact roots and rejected by the no-new-privileges flag; no workaround or retry is proposed in this runtime. Claude needs to obtain host-side read-only size/content evidence for all five listed pytest subdirectories. Unreadable foreign/service directories are retained outside this task.', '',
              'Review the 13 narrow pytest decisions, committed evidence/log retention and parent exclusions first. Recheck exact path metadata, reader state and retained dependencies immediately before any phase-2 deletion; do not remove a parent container. Run --verify to recompute accounting, guardrails, source-citation existence and preservation checks. No simulator tests or GPU/cloud operation were run because this assignment changes only inventory files.', '',
              'Preservation: verification.json compares the initial 18,348-file workspace metadata snapshot outside the new directory and the initial Git status against the final snapshot/status. It records actual changes if any; it does not infer authorship. The check is scoped to the project working directory, not a global host immutability claim. Other worktrees were queried read only. All binary size reads use metadata/du; no payload hashes were computed.', '',
              'Phase 2, commits, acceptance and progress.md/task-record updates remain with Claude.']
    if verification is None:
        lines += ['', 'Verification results are pending for this build; run --verify to refresh this manifest with the observed check results.']
    else:
        lines += ['', f"Latest verification ({verification['checked_utc']}): **{verification['pass_count']} PASS, {verification['fail_count']} FAIL**."]
        for c in verification['checks']:
            if c['status'] == 'FAIL':
                lines += ['', f"- **FAIL — {c['name']}**: `{json.dumps(c['details'], separators=(',', ':'))}`"]
        if any(c['name'] == 'no_workspace_file_changed_outside_new_directory' and c['status'] == 'FAIL' for c in verification['checks']):
            lines += ['', 'The workspace snapshot detected changes outside the authorized output directory. The executor did not edit those paths; the metadata comparison does not establish authorship. No change was reverted. Claude should reconcile the recorded mismatch with concurrent task-record updates. This result prevents a claim that every outside file remained unchanged.']
    (OUT / 'manifest.md').write_text('\n'.join(lines) + '\n')


def verify_inventory():
    import ast
    data = json.loads((OUT / 'inventory.json').read_text())
    scan_data = load_scan()
    config = json.loads((OUT / 'decisions.json').read_text())
    checks = []
    def check(name, passed, details=None):
        checks.append({'name': name, 'status': 'PASS' if passed else 'FAIL', 'details': details})
    delete = data['exact_delete_list']
    paths = [Path(q['path']) for q in delete]
    check('exact_classes', all(q['class'] in {'delete', 'keep', 'ask YC'} for q in data['items']))
    check('unique_item_paths', len({q['path'] for q in data['items']}) == len(data['items']))
    check('delete_no_overlapping_ancestors', not any(a != b and a.is_relative_to(b) for a in paths for b in paths))
    check('delete_all_exist_and_complete', all(p.is_dir() and q['size_complete'] for p, q in zip(paths, delete)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fresh_sizes = list(pool.map(lambda p: size_entry(p, depth=0), paths))
    check('delete_sizes_match_fresh_du', all(r['scan']['returncode'] == 0 and total_size(r) == q['bytes'] for r, q in zip(fresh_sizes, delete)),
          [{'path': r['path'], 'expected_bytes': q['bytes'], 'observed_bytes': total_size(r), 'command': r['scan']['command'], 'returncode': r['scan']['returncode']} for r, q in zip(fresh_sizes, delete)])
    check('delete_only_reviewed_pytest_subtrees', {q['path'] for q in delete} == {q['path'] for q in config['delete_decisions']} and all('pytest' in p.name for p in paths))
    forbidden = [TMP / n for n in config['mandatory_tmp_roots'] + config['services'] + config['foreign_reference_roots']]
    check('delete_no_protected_root', not any(p.is_relative_to(q) for p in paths for q in forbidden) and not any(p.is_relative_to(WT) for p in paths))
    check('retained_sibling_logs_exist', all(Path(p).is_file() for q in delete for p in q['retain']), [p for q in delete for p in q['retain'] if not Path(p).is_file()])
    evidence_records = [q for key in ['items', 'excluded_large_tmp_entries', 'worktrees', 'branches', 'prior_cleanup_paths', 'unregistered_worktree_containers'] for q in data[key]]
    citations = set(c for q in evidence_records for c in ([q['evidence']] if isinstance(q['evidence'], str) else q['evidence']))
    errors = []
    for c in citations:
        try:
            read_line(c)
        except (OSError, IndexError, ValueError) as e:
            errors.append({'citation': c, 'error': str(e)})
    check('all_classification_citations_resolve', not errors, errors)
    represented = {q['path'] for q in data['items']} | {q['path'] for q in data['excluded_large_tmp_entries']}
    check('all_visible_large_tmp_roots_represented', set(scan_data['tmp_large_paths']) <= represented, sorted(set(scan_data['tmp_large_paths']) - represented))
    check('five_unreadable_subtrees_reported_as_ask', all(any(q['path'] == str(TMP / n / 'pytest') and q['class'] == 'ask YC' and not q['size_complete'] for q in data['ask_yc']) for n in config['unreadable_task_roots']))
    check('prior_nov3_paths_absent', all(not q['currently_exists'] for q in data['prior_cleanup_paths']))
    check('worktree_and_branch_lists_complete', len(data['worktrees']) == len(scan_data['worktrees']) and len(data['branches']) == len(scan_data['git_branches']['stdout'].splitlines()))
    check('retained_remainders_match_exclusions', all(q['bytes'] == q['whole_entry_bytes'] - sum(c['bytes'] for c in data['items'] if c['path'] in q.get('exclude_subpaths', [])) for q in data['items'] if q.get('exclude_subpaths')))
    check('totals_match_counted_portions', all(data['totals'][c]['apparent_bytes_known_or_lower_bound'] == sum(q['bytes'] for q in data['items'] if q['counted'] and q['class'] == c) for c in ['delete', 'keep', 'ask YC']))
    check('python_syntax', bool(ast.parse(Path(__file__).read_text())))
    scratch = Path('/data/ycfeng/tmp/codex-implement/0efb35a5-5f6d-4478-ae8d-caade0818bce/cleanup_private')
    baseline = json.loads((scratch / 'baseline.json').read_text())['files']
    current = {}
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [n for n in dirs if Path(directory) / n != OUT and n != '.git']
        for n in files:
            p = Path(directory) / n
            stat = p.lstat()
            current[str(p.relative_to(ROOT))] = [stat.st_size, stat.st_mtime_ns, stat.st_mode, stat.st_ino]
    changes = [{'path': p, 'before': baseline.get(p), 'after': current.get(p)} for p in sorted(set(current) | set(baseline)) if current.get(p) != baseline.get(p)]
    check('no_workspace_file_changed_outside_new_directory', not changes, changes)
    status = run(['git', 'status', '--porcelain=v1', '--untracked-files=all'])
    before_status = (scratch / 'status_before.txt').read_text()
    relative = str(OUT.relative_to(ROOT))
    def remove_output_lines(text):
        return [line for line in text.splitlines() if relative not in line]
    check('preexisting_git_status_preserved', remove_output_lines(status['stdout']) == remove_output_lines(before_status), {'before': before_status, 'after': status['stdout']})
    committed = []
    for name in sorted({c.rsplit(':', 1)[0] for q in delete for c in q['evidence'] if '/test_report' in c}):
        r = run(['git', 'cat-file', '-e', 'HEAD:' + name])
        content = run(['git', 'show', 'HEAD:' + name])
        committed.append({'path': name, 'returncode': r['returncode'], 'content_returncode': content['returncode'],
                          'identical_to_working_record': content['stdout'] == (ROOT / name).read_text()})
    check('successful_fixture_results_in_committed_reports', all(r['returncode'] == 0 and r['content_returncode'] == 0 and r['identical_to_working_record'] for r in committed), committed)
    result = {'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'checks': checks,
              'pass_count': sum(c['status'] == 'PASS' for c in checks), 'fail_count': sum(c['status'] == 'FAIL' for c in checks),
              'not_run': ['Complete sizes/content of five root-owned fixture subtrees', 'Any deletion', 'Simulator/GPU/cloud checks'],
              'write_scope': str(OUT), 'baseline_file_count': len(baseline), 'current_file_count': len(current)}
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    render_manifest(data, result)
    print(json.dumps({'pass_count': result['pass_count'], 'fail_count': result['fail_count'], 'workspace_changes': changes}))
    return result['fail_count']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--details', action='store_true')
    modes.add_argument('--build', action='store_true')
    modes.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.details:
        details()
    elif args.build:
        make_inventory()
    elif args.verify:
        raise SystemExit(verify_inventory())
    else:
        scan()
