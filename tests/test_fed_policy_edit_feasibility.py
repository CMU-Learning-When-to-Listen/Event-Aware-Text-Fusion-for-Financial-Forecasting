import importlib.util
from fractions import Fraction
from pathlib import Path

p=Path(__file__).resolve().parents[1]/'results/fed-policy-edit-feasibility-v1/analyze.py'
s=importlib.util.spec_from_file_location('policy_edit_feasibility',p);mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod)

def test_fraction_shift_and_direction_consistency():
    assert mod.bump('2-1/4')=='2-1/2'
    assert mod.bump('1/2')=='3/4'
    assert mod.bump('3/4') is None
    assert mod.direction(Fraction(5,2),Fraction(5,2),Fraction(3),Fraction(3))=='lower'
    assert mod.direction(Fraction(1,2),Fraction(1,2),Fraction(1,2),Fraction(1,2))=='maintain'
    assert mod.direction(Fraction(3,4),Fraction(3,4),Fraction(1,2),Fraction(1,2))=='raise'

def test_explicit_change_amount_even_without_by():
    for text in ('lower the rate 75 basis points to 2-1/4 percent','lower by 25 basis points','lower from 3 percent'):
        assert mod.AMOUNT.search(text)
