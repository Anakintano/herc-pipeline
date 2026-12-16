"""Tests for the work-list methods on both hercdb backends.

The backend is a delegation layer, so there is one thing worth pinning: which
underlying call each method makes. The `*_spectral_datasets` pair must keep
using hercdb's 0.3.2 methods and routes rather than the parameterized ones, so
`spectral_autoqueue.py` keeps working against a server or package that has not
been upgraded. Both backends were briefly routed the wrong way while writing
this, which is why it is a test rather than a comment.

Skipped when the pipeline extra isn't installed.
"""
import pytest

pytestmark = pytest.mark.pipeline

try:
    import hercdb_backend
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


class Recorder:
    """Stands in for a GraphDBConnection or HercClient, recording calls."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args))
            return []
        return record


class FakeDirect(hercdb_backend.DirectBackend):
    def __init__(self):
        self._db = Recorder()


class FakeClient(hercdb_backend.ClientBackend):
    def __init__(self):
        self._client = Recorder()


# DirectBackend calls hercdb's `find_*`; ClientBackend calls the client's `get_*`.
@pytest.fixture(params=[(FakeDirect, '_db', 'find'),
                        (FakeClient, '_client', 'get')],
                ids=['direct', 'client'])
def case(request):
    cls, attr, prefix = request.param
    backend = cls()
    return backend, getattr(backend, attr), prefix


def test_the_generic_methods_pass_the_proc_type_through(case):
    backend, recorder, prefix = case
    backend.get_unprocessed_datasets('PGS')
    backend.get_ambiguous_datasets('PGS')
    assert recorder.calls == [
        (f'{prefix}_unprocessed_datasets', ('PGS',)),
        (f'{prefix}_ambiguous_datasets', ('PGS',)),
    ]


def test_the_spectral_pair_does_not_go_through_the_generic_methods(case):
    """The backward-compatibility property, pinned.

    Routing these through `get_unprocessed_datasets('SPEC')` would reach a
    0.3.3-only method or route, breaking against a server or package still on
    0.3.2 -- exactly the window a staged upgrade has to cross.
    """
    backend, recorder, prefix = case
    backend.get_unprocessed_spectral_datasets()
    backend.get_ambiguous_spectral_datasets()
    assert recorder.calls == [
        (f'{prefix}_unprocessed_spectral_datasets', ()),
        (f'{prefix}_ambiguous_spectral_datasets', ()),
    ]
