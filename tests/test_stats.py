from thesis_scorer.stats import clopper_pearson


def test_known_values_and_large_n():
    assert clopper_pearson(0, 100) == [0.0, 0.0362]
    assert clopper_pearson(1, 400) == [0.0001, 0.0138]
    assert clopper_pearson(5, 5)[1] == 1.0 and clopper_pearson(0, 0) is None
    lo, hi = clopper_pearson(2900, 3000)             # plain float terms overflowed above n ~ 1000
    assert 0.957 < lo < 0.967 < hi < 0.973
