import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import panchang as P  # noqa: E402


def test_reads_nse_circular_dates_without_a_space_before_the_year():
    text = """Sr. no. Date  Day Holiday Description
 1 January 26,2027 Tuesday Republic Day
 9 June 16,2027 Wednesday Muharram
10 October 29,2027 Friday Diwali Laxmi Pujan*
 3 August 15, 2027 Sunday Independence Day"""
    d = [x.strftime("%Y-%m-%d") for x in P.parse_dates(text)]
    assert d == ["2027-01-26", "2027-06-16", "2027-08-15", "2027-10-29"]
