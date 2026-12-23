from resume_tailor.models import Experience, ExperienceRepository, ResumeDraft


def entry_from_experience(experience: Experience, bullet_ids: list[str] | None = None) -> dict:
    bullets = experience.bullets
    if bullet_ids is not None:
        wanted = set(bullet_ids)
        bullets = [bullet for bullet in experience.bullets if bullet.id in wanted]
    return {
        "experience_id": experience.id,
        "title": experience.title,
        "organization": experience.organization,
        "location": experience.location,
        "start": experience.start,
        "end": experience.end,
        "bullets": [
            {"text": bullet.text, "source_bullet_ids": [bullet.id]} for bullet in bullets
        ],
    }


def valid_sample_draft(repository: ExperienceRepository) -> ResumeDraft:
    experiences = repository.by_id()
    northstar = experiences["exp_work_northstar"]
    education = experiences["exp_edu_state"]
    skills = experiences["exp_skill_core"]
    return ResumeDraft.model_validate(
        {
            "summary": {
                "text": "Backend engineer with Python API experience.",
                "source_experience_ids": [northstar.id],
                "source_bullet_ids": ["bul_ns_apis"],
            },
            "sections": [
                {
                    "name": "experience",
                    "entries": [entry_from_experience(northstar, ["bul_ns_apis", "bul_ns_lead"])],
                },
                {
                    "name": "skills",
                    "skill_lines": [
                        {
                            "text": "Python, SQL, API design",
                            "source_experience_ids": [skills.id],
                            "source_bullet_ids": [
                                "bul_skill_python",
                                "bul_skill_sql",
                                "bul_skill_apis",
                            ],
                        }
                    ],
                },
                {
                    "name": "education",
                    "entries": [entry_from_experience(education)],
                },
            ],
        }
    )
