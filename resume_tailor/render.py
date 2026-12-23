"""Render an approved resume draft as Markdown without internal metadata."""

from __future__ import annotations

from resume_tailor.models import ResumeDraft


def render_markdown(draft: ResumeDraft) -> str:
    lines: list[str] = []
    if draft.summary and draft.summary.text.strip():
        lines.extend(["# Summary", "", draft.summary.text.strip(), ""])

    for section in draft.sections:
        has_content = bool(section.entries) or any(
            line.text.strip() for line in section.skill_lines
        )
        if not has_content:
            continue
        lines.extend([f"# {section.name.title()}", ""])
        for entry in section.entries:
            dates = _format_dates(entry.start, entry.end)
            heading = f"**{entry.title}**, {entry.organization}"
            if dates:
                heading = f"{heading} ({dates})"
            lines.append(heading)
            if entry.location:
                lines.append(entry.location)
            for bullet in entry.bullets:
                if bullet.text.strip():
                    lines.append(f"- {bullet.text.strip()}")
            lines.append("")
        for line in section.skill_lines:
            if line.text.strip():
                lines.append(line.text.strip())
        if section.skill_lines:
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def _format_dates(start: str | None, end: str | None) -> str:
    if not start and not end:
        return ""
    return f"{start or ''} – {end or 'Present'}".strip(" –")
