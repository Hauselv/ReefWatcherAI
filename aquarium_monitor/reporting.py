from __future__ import annotations

import json
import os

from .config import ReportingConfig
from .models import Observation, ReportInput, ReportOutput, Summary


FLAG_LABELS = {
    "water_level_unknown": "Wasserstand konnte nicht erkannt werden.",
    "water_level_low": "Wasserstand liegt unter der konfigurierten Mindestgrenze.",
    "water_level_high": "Wasserstand liegt ueber der konfigurierten Maximalgrenze.",
    "fish_count_unknown": "Fischanzahl konnte nicht bestimmt werden.",
    "fish_count_low": "Fischanzahl liegt unter der erwarteten Mindestzahl.",
    "activity_high": "Aktivitaet ist auffaellig hoch.",
    "activity_low": "Aktivitaet ist auffaellig niedrig.",
}


def build_report_input(summary: Summary, observations: list[Observation], period_hours: int) -> ReportInput:
    notable = [item for item in observations if item.flags]
    if not notable:
        notable = sorted(observations, key=lambda item: item.activity_index, reverse=True)[:3]
    return ReportInput(
        period_hours=period_hours,
        summary=summary,
        notable_observations=notable[:8],
    )


def render_rule_based_report(report_input: ReportInput) -> ReportOutput:
    summary = report_input.summary
    warnings = [FLAG_LABELS.get(flag, flag) for flag in summary.flags]
    uncertainties: list[str] = []
    if summary.count == 0:
        uncertainties.append("Noch keine Beobachtungen im ausgewaehlten Zeitraum.")
    if summary.latest and summary.latest.water_level_confidence < 0.2:
        uncertainties.append("Die letzte Wasserstandserkennung hatte niedrige Confidence.")
    if summary.latest and summary.latest.model_confidence < 0.35:
        uncertainties.append("Die Fischzaehlung basiert auf Heuristik oder niedriger Modell-Confidence.")

    status = "ok" if not warnings and summary.count > 0 else "attention"
    headline = "Alles ok" if status == "ok" else "Bitte pruefen"
    water = "unbekannt" if summary.water_avg_cm is None else f"{summary.water_avg_cm:.1f} cm im Schnitt"
    fish = "unbekannt" if summary.fish_avg is None else f"{summary.fish_avg:.1f} Fische im Schnitt"
    activity = "unbekannt" if summary.activity_avg is None else f"{summary.activity_avg:.3f} Aktivitaetsindex"

    body = (
        f"Im Zeitraum von {report_input.period_hours} Stunden wurden {summary.count} Beobachtungen ausgewertet. "
        f"Wasserstand: {water}. Fischzaehlung: {fish}. Aktivitaet: {activity}."
    )
    if warnings:
        body += " Es gibt regelbasierte Hinweise, die geprueft werden sollten."
    return ReportOutput(
        status=status,
        headline=headline,
        body=body,
        warnings=warnings,
        uncertainties=uncertainties,
        input=report_input,
    )


def render_llm_report(report_input: ReportInput, config: ReportingConfig) -> ReportOutput:
    fallback = render_rule_based_report(report_input)
    if not config.use_llm or not os.getenv("OPENAI_API_KEY"):
        return fallback

    try:
        from openai import OpenAI

        client = OpenAI()
        payload = report_input.model_dump(mode="json")
        prompt = (
            "Schreibe einen kurzen deutschen Aquarium-Monitoring-Report. "
            "Bewerte keine neuen Alarmzustaende selbst; uebernimm Warnungen nur aus summary.flags. "
            "Antworte als JSON mit keys headline, body, uncertainties."
        )
        response = client.responses.create(
            model=config.model,
            input=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        text = response.output_text
        parsed = json.loads(text)
        fallback.headline = str(parsed.get("headline", fallback.headline))
        fallback.body = str(parsed.get("body", fallback.body))
        fallback.uncertainties = list(parsed.get("uncertainties", fallback.uncertainties))
        fallback.llm_used = True
        fallback.raw_llm_response = text
        return fallback
    except Exception as exc:
        fallback.uncertainties.append(f"LLM-Report nicht verfuegbar: {exc}")
        return fallback

