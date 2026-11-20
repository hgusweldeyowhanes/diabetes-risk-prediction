"""
Automated Clinical Decision Support Summaries.

Generates structured Clinician SOAP Consultations and Plain-Language Patient
Education Memos from model predictions, conformal uncertainty, and biomarker drivers.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def generate_soap_note(
    inputs: Dict[str, Any],
    proba: float,
    risk_tier: str,
    conformal: Dict[str, Any],
    top_drivers: List[Dict[str, Any]],
    counterfactuals: List[Dict[str, Any]],
    rules_fired: List[str],
) -> str:
    """Generate structured SOAP clinical consultation note."""
    age = inputs.get("Age", "N/A")
    preg = inputs.get("Pregnancies", 0)
    dpf = inputs.get("DiabetesPedigreeFunction", 0)
    g = inputs.get("Glucose", 0)
    bp = inputs.get("BloodPressure", 0)
    bmi = inputs.get("BMI", 0)
    insulin = inputs.get("Insulin", 0)

    # Subjective
    subjective = (
        f"Patient is a {age}-year-old presenting for non-diagnostic type 2 diabetes risk screening. "
        f"Obstetric history: {preg} past pregnancy/pregnancies. "
        f"Family history risk index (DPF): {dpf:.3f}."
    )

    # Objective
    flags = []
    if g >= 126:
        flags.append("Elevated fasting/challenge glucose in diagnostic range (≥126 mg/dL)")
    elif g >= 100:
        flags.append("Impaired fasting/challenge glucose in prediabetes range (100–125 mg/dL)")

    if bmi >= 30:
        flags.append(f"Class I+ Obesity (BMI {bmi:.1f} kg/m²)")
    elif bmi >= 25:
        flags.append(f"Overweight (BMI {bmi:.1f} kg/m²)")

    if bp >= 90:
        flags.append(f"Elevated diastolic pressure ({bp} mmHg)")

    obj_flags_str = "; ".join(flags) if flags else "All recorded primary vitals within standard screening bands"
    objective = (
        f"Recorded Labs & Vitals: Glucose {g} mg/dL, DBP {bp} mmHg, BMI {bmi:.1f} kg/m², "
        f"Serum Insulin {insulin} µU/mL. Clinical flags identified: {obj_flags_str}."
    )

    # Assessment
    cov = int(conformal.get("coverage_guarantee", 0.9) * 100)
    conf_status = conformal.get("status", "N/A")
    conf_interval = conformal.get("calibrated_interval", [proba, proba])

    driver_str = ", ".join([f"{d.get('feature')} ({d.get('direction', 'raises risk')})" for d in top_drivers[:3]])
    if not driver_str:
        driver_str = "Glucose and BMI predominate"

    assessment = (
        f"Multimodal Risk Tier: {risk_tier} (Calibrated Ensemble Probability: {proba:.1%}, "
        f"{cov}% Conformal Range: [{conf_interval[0]:.0%}–{conf_interval[1]:.0%}]). "
        f"Uncertainty status: {conf_status}. "
        f"Primary risk drivers: {driver_str}."
    )

    # Plan
    plan_steps = []
    if g >= 126:
        plan_steps.append("1. Order formal laboratory venous fasting plasma glucose (FPG) and HbA1c to confirm ADA diagnostic status.")
    elif g >= 100:
        plan_steps.append("1. Schedule annual HbA1c surveillance; initiate lifestyle intervention (Diabetes Prevention Program guidelines).")
    else:
        plan_steps.append("1. Routine preventative metabolic screening per age and BMI risk schedule.")

    if bmi >= 25:
        plan_steps.append("2. Nutritional consult targeting 5–7% sustained body weight reduction.")

    if bp >= 90:
        plan_steps.append("3. Out-of-office blood pressure monitoring to rule out sustained hypertension.")

    if counterfactuals:
        best_cf = counterfactuals[0]
        plan_steps.append(
            f"4. Model projected impact: {best_cf.get('scenario')} would reduce estimated risk by {abs(best_cf.get('delta', 0))}%."
        )

    plan = "\n".join(plan_steps)

    return (
        f"--- CLINICIAN CONSULTATION NOTE (SOAP FORMAT) ---\n"
        f"S (SUBJECTIVE):\n  {subjective}\n\n"
        f"O (OBJECTIVE):\n  {objective}\n\n"
        f"A (ASSESSMENT):\n  {assessment}\n\n"
        f"P (PLAN):\n{plan}\n"
        f"--------------------------------------------------"
    )


def generate_patient_summary(
    inputs: Dict[str, Any],
    proba: float,
    risk_tier: str,
    top_drivers: List[Dict[str, Any]],
    counterfactuals: List[Dict[str, Any]],
) -> str:
    """Generate patient-friendly, empowering plain language guidance."""
    pct = round(proba * 100)
    g = inputs.get("Glucose", 0)
    bmi = inputs.get("BMI", 0)

    summary = (
        f"Your estimated diabetes risk score is {pct}%, placing you in the '{risk_tier}' category.\n\n"
        f"What this means:\n"
        f"This is a screening tool based on population patterns, not an official medical diagnosis. "
        f"A high score does not mean you have diabetes, and a low score is not a guarantee. "
        f"It simply shows where your current measurements stand.\n\n"
        f"Key Areas That Influence Your Score:\n"
    )

    for d in top_drivers[:3]:
        feat = d.get("feature", "")
        summary += f" • {feat}: Influences your risk rating based on your current lab/vital numbers.\n"

    if counterfactuals:
        summary += "\nSmall changes that can make a big difference:\n"
        for cf in counterfactuals[:2]:
            summary += f" • {cf.get('scenario')}: Could lower your estimated risk by {abs(cf.get('delta', 0))}%, moving you toward a lower risk tier.\n"

    summary += (
        "\nNext Steps:\n"
        "Share these results with your healthcare provider. They can perform an accurate venous HbA1c "
        "or fasting glucose test and discuss a personalized prevention plan with you."
    )
    return summary

