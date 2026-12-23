# Repository contents

This is a local constraint-aware resume-tailoring prototype. Experiences and constraints are stored as JSON, a draft is generated in mock or live mode, code validates the draft, and a human reviews, approves, and exports Markdown.

The design rule is: the model proposes, code validates, and a human approves. Structural validation does not prove that rewritten text is factually faithful to the source.

## Top-level files

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `README.md` | Setup, modes, and review workflow |
| `CONTENTS.md` | This inventory |
| `requirements.txt` | `pydantic`, `pytest`, `streamlit`, `python-dotenv` |
| `pytest.ini` | Test path and Python path |
| `.env.example` | Template for mock/live settings and API credentials |
| `.gitignore` | Ignores credentials, runtime data, virtualenv, and caches |

## Application package: `resume_tailor/`

Package version: `0.1.0`.

| File | Role |
| --- | --- |
| `__init__.py` | Package marker |
| `models.py` | Pydantic schemas for repository records, constraints, drafts, LLM output, validation, and sessions |
| `storage.py` | JSON load/save for experiences, constraints, preferences, and sessions |
| `config.py` | Environment settings for mock and live generation |
| `validate.py` | Constraint preflight, draft validation, and approval |
| `llm.py` | Mock and live clients with a shared `complete()` interface |
| `generate.py` | Prompting, parse, identity-field normalization, and generation pipeline |
| `review.py` | Source comparison, bullet edits, restore, and approval invalidation |
| `render.py` | Markdown export without internal IDs or validation metadata |

### Models

- **Experience repository:** `Experience`, `Bullet`, `ExperienceRepository`. Experience types: `work`, `project`, `education`, `certification`, `skill`.
- **Rules:** `Constraints` are mandatory. `Preferences` are presentation guidance and produce warnings, not approval blockers.
- **Generation input:** `JobDescription`.
- **LLM payload:** `LlmOutput` does not accept identity fields such as title or organization.
- **Draft:** `ResumeDraft` with traced summary, sections, entries, and bullets. Each generated bullet cites source bullet IDs.
- **Checks:** `ConstraintPreflightResult`, `ValidationResult`. Validation always records `semantic_faithfulness="not_assessed"`.
- **Session:** `TailoringSession` with status `draft`, `needs_revision`, or `approved`. An approved session must have passing validation and `approved_at`.

### Generation pipeline

1. Preflight constraints. If they fail, generation does not run.
2. Call the mock or live client once.
3. Parse JSON into `LlmOutput`.
4. Normalize identity fields from the repository. Invalid generated content is not silently repaired.
5. Validate the draft.

Mock mode is labeled `SIMULATED GENERATION` and needs no API key. Live mode uses OpenAI-compatible chat completions and requires `OPENAI_API_KEY`.

Mock scenarios:

- `success`
- `missing_required_experience`

### Validation

Preflight rejects contradictory or impossible constraints, including an experience that is both required and forbidden.

Draft validation checks:

- required and forbidden experiences from resume entries, not selected IDs
- required skills in generated content
- required sections
- source IDs and that cited bullets belong to the corresponding experience
- identity-field lock against repository records
- length limits
- duplicate entries
- potentially unsupported numbers in generated bullets, compared only with cited source bullets

The number check is a non-blocking warning. It cannot establish semantic faithfulness and may flag equivalent numerical representations.

`approve_session()` revalidates and blocks approval when errors remain. Editing a draft through `apply_draft_update()` revalidates and clears any previous approval.

### Review and export

Review helpers can:

- describe source references as ok, missing, invalid, or belonging to the wrong experience
- list missing required experiences
- restore an omitted repository experience with original bullets and source IDs
- update bullet text while keeping source IDs

`render_markdown()` writes a resume only. It omits experience IDs, bullet IDs, session IDs, and validation metadata.

## Streamlit app

`streamlit run app.py` opens four sections:

1. **Experience Repository** — list, add, or edit experiences; load synthetic sample data.
2. **Constraints and Preferences** — mandatory rules and presentation preferences.
3. **Generate Resume** — mock or live mode, mock scenario, job title/company/description.
4. **Review and Export** — restore missing required experiences, compare generated bullets with source text, save corrections, confirm factual review, approve, and download Markdown.

Approval stays disabled until structural validation passes and the factual-review checkbox is confirmed. Markdown download is available only after approval.

## Data

### Committed samples: `data/samples/`

| File | Contents |
| --- | --- |
| `experiences.json` | Five synthetic records: Northstar Payments, Harbor Analytics, a resume-constraint CLI project, Lakeside State University, and a core skills inventory |
| `constraints.json` | Requires `exp_edu_state`, skill `Python`, and sections `experience` and `education`. Limits: 8 bullets, 180 characters per bullet, 400 summary characters |
| `preferences.json` | Concise tone, summary included, one-page target |
| `constraints_impossible.json` | Same education experience listed as both required and forbidden, for preflight tests |

### Runtime data (gitignored)

On first run, `ensure_runtime_data()` copies samples into:

- `data/experiences.json`
- `data/constraints.json`
- `data/preferences.json`

Sessions are written under `data/sessions/`. These files stay local and are not committed.

## Tests: `tests/`

Run with `pytest`. Current suite: 53 tests.

| File | Coverage |
| --- | --- |
| `test_models.py` | Sample schemas, unique IDs, LLM output without identity fields, approval invariants |
| `test_storage.py` | Sample seeding, round-trips, session listing, storage errors |
| `test_validate.py` | Preflight, structural validation, blocked and successful approval |
| `test_generate.py` | Prompt untrusted-data handling, parse, normalize, mock success/failure, live client errors |
| `test_config.py` | Default mock settings |
| `test_review.py` | Source comparison, restore, approval invalidation, Markdown export |
| `helpers.py` | Shared sample loaders and a valid sample draft |

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_MODE` | `mock` | `mock` or `live` |
| `MOCK_SCENARIO` | `success` | `success` or `missing_required_experience` |
| `OPENAI_API_KEY` | unset | Required for live mode |
| `OPENAI_MODEL` | `gpt-4o-mini` | Live model name |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint |
| `OPENAI_TIMEOUT_SECONDS` | `60` | Live request timeout |
| `OPENAI_JSON_MODE` | `true` | Ask the provider for JSON output |

Copy `.env.example` to `.env` for live mode. Do not commit `.env`.

## What this repository does not include

- PDF export
- Automatic semantic-faithfulness scoring
- Silent repair of invalid generated content
- A committed live API key
