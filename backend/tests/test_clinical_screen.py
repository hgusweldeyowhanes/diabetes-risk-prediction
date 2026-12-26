from ml.clinical_screen import findrisc_screen, ogtt_lab_flags


def test_findrisc_young_active_low():
    out = findrisc_screen(age=32, bmi=22.0, sex="F", physically_active=True, family_history=False)
    assert out["score"] == 0
    assert out["tier"] == "low"


def test_findrisc_older_obese_family_high():
    out = findrisc_screen(
        age=66,
        bmi=32.0,
        sex="M",
        waist_cm=110,
        physically_active=False,
        family_history=True,
    )
    assert out["score"] == 18
    assert out["tier"] == "high"


def test_ogtt_flags_use_two_hour_cut_points():
    normal = ogtt_lab_flags(glucose=130, blood_pressure=72, bmi=24)
    assert any("<140" in flag for flag in normal)
    prediabetes = ogtt_lab_flags(glucose=148, blood_pressure=72, bmi=24)
    assert any("140–199" in flag for flag in prediabetes)
    diabetes = ogtt_lab_flags(glucose=210, blood_pressure=96, bmi=33)
    assert any("≥200" in flag for flag in diabetes)
    assert any("≥90" in flag for flag in diabetes)
