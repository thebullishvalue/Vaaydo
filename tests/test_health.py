from vaaydo import health as HM


def test_status_needs_five_sessions_to_change():
    assert HM.held(["amber", "green", "amber", "green", "amber"]) == "amber"          # flicker: no change
    assert HM.held(["amber"] + ["green"] * 4) == "amber"
    assert HM.held(["amber"] + ["green"] * 5) == "green"
    assert HM.held(["green"] * 6 + ["red"] * 2) == "green"
