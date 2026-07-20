from aeic.failure import failure_closure


def test_failure_algebra_core_compositions():
    assert "FM-5" in failure_closure({"FM-1", "FM-2"})
    assert "FM-9" in failure_closure({"FM-3", "FM-4"})
    assert "LegacyInstitutionBypass" in failure_closure({"FM-7", "FM-10"})


def test_failure_algebra_closure_is_idempotent():
    initial = {"FM-1", "FM-2", "FM-7", "FM-10"}
    once = failure_closure(initial)
    twice = failure_closure(once)

    assert twice == once
