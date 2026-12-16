"""Tests for check_archived's tree comparison, against a fake TransferClient.

Skipped when the pipeline extra isn't installed, since it imports globus_sdk.
"""
import json
from pathlib import PurePosixPath as P

import pytest

pytestmark = pytest.mark.pipeline

try:
    import globus_sdk
    import requests
    import check_archived as ca
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

OLD = '2026-01-01 00:00:00+00:00'


def api_error(status, code):
    r = requests.Response()
    r.status_code = status
    r.headers['Content-Type'] = 'application/json'
    r._content = json.dumps({'code': code, 'message': code}).encode()
    r.request = requests.Request('GET', 'https://example.invalid/ls').prepare()
    return globus_sdk.TransferAPIError(r)


class FakeTC:
    """`operation_ls` over `{endpoint: {path: size or None for a dir}}`."""

    def __init__(self, trees, fail=(), page=1000):
        self.trees, self.fail, self.page = trees, set(fail), page
        self.listed = []

    def operation_ls(self, endpoint, path, show_hidden, offset=0, filter=None):
        self.listed.append((endpoint, path))
        if (endpoint, path) in self.fail:
            raise api_error(403, 'PermissionDenied')
        tree = self.trees[endpoint]
        if tree.get(path, 0) is not None:
            raise api_error(404, 'ClientError.NotFound')
        children = sorted(p for p in tree if str(P(p).parent) == path
                          and (filter != 'type:dir' or tree[p] is None))
        data = [{'name': P(c).name,
                 'type': 'dir' if tree[c] is None else 'file',
                 'size': tree[c] or 0, 'last_modified': OLD}
                for c in children][offset:offset + self.page]
        return {'DATA': data,
                'has_next_page': offset + len(data) < len(children)}


def tree(*files, dirs=()):
    """A tree under /r holding `files` (path -> size) and every ancestor dir."""
    t = {'/r': None}
    for path, size in files:
        for parent in list(P('/r', path).parents)[:-2]:
            t[str(parent)] = None
        t[f'/r/{path}'] = size
    for d in dirs:
        for parent in [P('/r', d)] + list(P('/r', d).parents)[:-2]:
            t[str(parent)] = None
    return t


def check(src, dst, max_depth=None, root='Processed', **kw):
    tc = FakeTC({'src': src, 'dst': dst}, **kw)
    checker = ca.Checker(tc, 'src', 'dst', P('/r'), P('/r'), max_depth)
    report = ca.run(checker, P(root), workers=2)
    report.tc = tc
    return report


def by_path(report):
    return {str(m.path): m for m in report.missing}


def test_a_complete_copy_reports_nothing():
    t = tree(('Processed/A/PGS/d1/x.tif', 5), ('Processed/A/PGS/d1/y.tif', 6))
    report = check(t, t)
    assert report.missing == [] and report.unchecked == {}
    assert report.files_checked == 2


def test_archive_only_files_are_not_reported():
    src = tree(('Processed/A/PGS/d1/x.tif', 5))
    dst = tree(('Processed/A/PGS/d1/x.tif', 5), ('Processed/B/PGS/d2/z', 1))
    assert check(src, dst).missing == []


def test_a_missing_dataset_is_reported_once_with_its_totals():
    src = tree(('Processed/A/PGS/d1/x.tif', 5), ('Processed/A/PGS/d2/a', 3),
               ('Processed/A/PGS/d2/sub/b', 4))
    dst = tree(('Processed/A/PGS/d1/x.tif', 5))
    missing = by_path(check(src, dst))
    assert list(missing) == ['Processed/A/PGS/d2']
    m = missing['Processed/A/PGS/d2']
    assert (m.kind, m.files, m.bytes) == ('dir', 2, 7)


def test_missing_and_short_files_inside_a_present_dataset():
    src = tree(('Processed/A/PGS/d1/x.tif', 5), ('Processed/A/PGS/d1/y.tif', 6))
    dst = tree(('Processed/A/PGS/d1/x.tif', 2))
    missing = by_path(check(src, dst))
    assert missing['Processed/A/PGS/d1/x.tif'].kind == 'size'
    assert missing['Processed/A/PGS/d1/y.tif'].kind == 'file'


def test_a_missing_archive_root_is_one_missing_dir():
    src = tree(('Processed/A/PGS/d1/x.tif', 5))
    missing = by_path(check(src, {'/r': None}))
    assert list(missing) == ['Processed']


def test_listings_are_paged():
    files = [(f'Processed/A/PGS/d1/{i:03}', 1) for i in range(7)]
    src = tree(*files)
    dst = tree(*files[:5])
    missing = by_path(check(src, dst, page=2))
    assert sorted(missing) == ['Processed/A/PGS/d1/005',
                               'Processed/A/PGS/d1/006']


def test_an_unlistable_directory_is_unchecked_not_missing():
    t = tree(('Processed/A/PGS/d1/x', 1), ('Processed/B/PGS/d2/y', 1))
    report = check(t, t, fail={('dst', '/r/Processed/B')})
    assert report.missing == []
    assert list(report.unchecked) == [P('Processed/B')]


def test_repair_paths_collapse_to_the_shallowest_directory():
    missing = [ca.Missing(P('Processed/A/PGS/d2'), 'dir'),
               ca.Missing(P('Processed/A/PGS/d2/sub/f'), 'file'),
               ca.Missing(P('Processed/A/Web/d3/f1'), 'file'),
               ca.Missing(P('Processed/A/Web/d3/f2'), 'size')]
    assert ca.repair_paths(missing) == [P('Processed/A/PGS/d2'),
                                        P('Processed/A/Web/d3')]


# --dirs-only at the default depth: Processed/<OBJECT>/<TYPE>/<dataset>.
DATASET_DEPTH = 4


def test_dirs_only_finds_a_missing_dataset_without_counting_it():
    src = tree(('Processed/A/Registration/d1/a', 1),
               ('Processed/A/Registration/d2/sub/b', 1))
    dst = tree(('Processed/A/Registration/d1/a', 1))
    report = check(src, dst, max_depth=DATASET_DEPTH)
    missing = by_path(report)
    assert list(missing) == ['Processed/A/Registration/d2']
    assert missing['Processed/A/Registration/d2'].files is None
    # Nothing at or below the dataset level was listed.
    assert all(len(P(p).parts) < 1 + DATASET_DEPTH + 1
               for _, p in report.tc.listed)


def test_dirs_only_ignores_files():
    src = tree(('Processed/A/PGS/d1/x', 5), ('Processed/stray.txt', 1))
    dst = tree(dirs=['Processed/A/PGS/d1'])
    report = check(src, dst, max_depth=DATASET_DEPTH)
    assert report.missing == [] and report.files_checked == 0


def test_dirs_only_depth_counts_from_the_data_root():
    # Narrowing to one object doesn't push the depth into the datasets.
    src = tree(('Processed/A/PGS/d1/sub/x', 1))
    dst = tree(dirs=['Processed/A/PGS/d1'])
    report = check(src, dst, max_depth=DATASET_DEPTH, root='Processed/A')
    assert report.missing == []
    assert ('src', '/r/Processed/A/PGS/d1') not in report.tc.listed
