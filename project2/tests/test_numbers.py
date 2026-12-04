import pytest

from fallagent.voice.numbers import DemoNumberError, check_demo_number, normalise


@pytest.mark.parametrize("bad", ["112", "911", "15", "17", "18", "114", "115", "116117", "999", "000"])
def test_real_emergency_numbers_are_refused(bad):
    with pytest.raises(DemoNumberError):
        check_demo_number([bad])


@pytest.mark.parametrize("bad", ["+112", "+911", "911 ", "(911)", "112-"])
def test_emergency_numbers_refused_with_formatting(bad):
    with pytest.raises(DemoNumberError):
        check_demo_number([bad])


@pytest.mark.parametrize("bad", ["123456", "+12345", "9"])
def test_short_numbers_are_refused(bad):
    with pytest.raises(DemoNumberError):
        check_demo_number([bad])


def test_empty_list_is_refused():
    with pytest.raises(DemoNumberError):
        check_demo_number([])


def test_no_digits_is_refused():
    with pytest.raises(DemoNumberError):
        check_demo_number(["call me"])


def test_only_the_first_number_is_used():
    # Second entry is allowed in .env but must never be called.
    assert check_demo_number(["+10000000001", "+10000000002"]) == "+10000000001"


def test_first_entry_on_deny_list_is_refused_even_if_second_is_fine():
    with pytest.raises(DemoNumberError):
        check_demo_number(["911", "+10000000002"])


def test_normalise_strips_separators_and_keeps_plus():
    assert normalise(" +33 (0)1-23 45 ") == "+33012345"
