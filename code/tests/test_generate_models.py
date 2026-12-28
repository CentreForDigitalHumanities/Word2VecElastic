import pytest

from generate_models import model_intervals


def test_last_interval_includes_remaining_years():
    assert list(model_intervals(1999, 2026, 10, 5)) == [
        (1999, 2009),
        (2004, 2014),
        (2009, 2019),
        (2014, 2026),
    ]


@pytest.mark.parametrize('end_year, expected', [
    (2000, []),
    (2006, [(2000, 2006)]),
    (2010, [(2000, 2010)]),
    (2015, [(2000, 2010), (2005, 2015)]),
])
def test_short_and_aligned_ranges(end_year, expected):
    assert list(model_intervals(2000, end_year, 10, 5)) == expected
