"""Tests for walking back through a sequence of object-data prompts.

`submit_uber_pipeline.prompt_fields()` is what asks for the pipeline name and
the two titles, in all three submitters. The question it answers is what
happens when an operator notices, while typing the item title, that the
pipeline name above it is wrong: before, the only way back was Ctrl-C and a
re-run of the whole tray selection, so the cases here are all about what
survives the trip back -- the answers already accepted, and the text still
being typed.

Driven through prompt_toolkit's pipe input rather than by faking `prompt()`,
because the behaviour under test *is* the key binding: a test that stubbed the
prompt would pass with Up bound to nothing.

Skipped when the pipeline extra isn't installed (CI installs only the copytool
and test extras), the same as the submitter suites.
"""
import pytest

pytestmark = pytest.mark.pipeline

try:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    import submit_uber_pipeline as uber
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

# The keystrokes each test types. UP and CTRL_P are the two spellings of
# "back"; CR accepts the field as it stands, defaults included.
UP = '\x1b[A'
CTRL_P = '\x10'
CR = '\r'

FIELDS = [('One', 'a'), ('Two', 'b'), ('Three', 'c')]

# A tray as select_samples() records one, which is all default_names() reads.
TRAY = {'pherc': '37', 'type': 'Cornice', 'cornice': '2', 'pezzo': None,
        'uuid': 'abcd'}


def ask(keys, fields=None):
    """Run `prompt_fields` against a scripted keyboard and no real terminal."""
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text(keys)
            return uber.prompt_fields(FIELDS if fields is None else fields)


def test_accepting_every_default_returns_the_defaults():
    assert ask(CR * 3) == ['a', 'b', 'c']


def test_back_re_asks_the_previous_field_with_its_answer_kept():
    # Answer the first two, walk back to the second, append to what it
    # already holds, then accept it and the third.
    assert ask('1' + CR + '2' + CR + UP + '!' + CR + CR) == ['a1', 'b2!', 'c']


def test_back_can_walk_up_more_than_one_field():
    assert ask(CR + CR + UP + UP + '!' + CR + CR + CR) == ['a!', 'b', 'c']


def test_ctrl_p_goes_back_like_up():
    assert ask(CR + CR + CTRL_P + '!' + CR + CR) == ['a', 'b!', 'c']


def test_text_typed_into_the_field_being_left_is_not_lost():
    # The half-typed second field comes back when the first is accepted
    # again -- going back to fix a typo above must not cost the answer below.
    assert ask(CR + 'Z' + UP + CR + CR + CR) == ['a', 'bZ', 'c']


def test_back_at_the_first_field_re_asks_it_rather_than_escaping():
    # Nothing above the first question, so Up re-asks it (text kept) rather
    # than unwinding out of the sequence, where a caller would have no
    # answers to use.
    assert ask('Y' + UP + CR + CR + CR) == ['aY', 'b', 'c']


def test_a_single_field_is_asked_the_same_way():
    # The hint line is suppressed for one field (nowhere to go back to),
    # which must not stop the field itself being asked.
    assert ask('x' + CR, fields=[('Only', '')]) == ['x']


def test_prompt_names_offers_the_defaults_and_walks_back_over_them():
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text(CR + CR + UP + UP + 'X' + CR + CR + CR)
            names = uber.prompt_names(TRAY)
    pname, group_title, item_title = uber.default_names(TRAY)
    assert names == (pname + 'X', group_title, item_title)
