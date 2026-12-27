import pytest

from report_metrics import report


def test_same_report_for_native_and_cyclic_formats():
    native = {"UA_faithun": .2, "UA_plus_faithun": .4, "TA_faithun": .9,
              "SA_faithun": .5, "Score_faithun": .1, "WikiText2_ppl": 10}
    cyclic = {"summary": {name: {"accuracy": value} for name, value in
                          zip(("UA", "UA+", "TA", "SA"), (.2, .4, .9, .5))},
              "extra_metrics": {"WikiText2_ppl": 10}}
    baseline = {"metrics": {"TA": .8, "SA": 1.}}
    result = report(cyclic, baseline)
    assert result == report(native, baseline)
    assert result["Score"] == pytest.approx(.7)
    assert result["MU_prime"] == pytest.approx(.5 ** .5)
    assert report(native, {"TA": .8, "SA": 0})["MU_prime"] is None
    cyclic["metadata"] = {"formal_score_available": False}
    with pytest.raises(ValueError):
        report(cyclic, baseline)
