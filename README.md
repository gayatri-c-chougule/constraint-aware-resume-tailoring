# Constraint-aware resume tailoring

## Problem statement

Tailoring a resume to a job description with a language model is useful only if mandatory facts and constraints stay intact. A model can omit a required role, invent a metric, or rewrite an employer name. This prototype keeps a local experience repository, applies mandatory constraints in code, and requires a human to review and approve the draft before export.

## Prototype overview

This is a local Python application with a Streamlit interface and JSON storage. A user maintains experiences and constraints, generates a draft in mock or live mode, reviews source citations, corrects bullets, approves the draft, and downloads Markdown.

The operating rule is: the model proposes, code validates, and a human approves. Structural validation checks IDs, constraints, identity fields, and length limits. It does not prove that rewritten text is factually faithful to the source.

## Architecture and key design decisions

| Layer | Location | Role |
| --- | --- | --- |
| UI | `app.py` | Repository, constraints, generation, review, approval, Markdown download |
| Schemas | `resume_tailor/models.py` | Pydantic models for experiences, constraints, drafts, sessions, and validation |
| Storage | `resume_tailor/storage.py` | JSON load/save for runtime data and sessions |
| Config | `resume_tailor/config.py` | Environment settings for mock and live mode |
| Generation | `resume_tailor/generate.py`, `resume_tailor/llm.py` | Prompting, mock/live clients, parse, identity-field copy |
| Validation | `resume_tailor/validate.py` | Preflight, draft checks, approval |
| Review | `resume_tailor/review.py` | Source comparison, restore, bullet edits, inclusion report |
| Export | `resume_tailor/render.py` | Markdown without internal IDs or validation metadata |

Key decisions:

- Repository records and the job description are treated as untrusted prompt data.
- The LLM output schema does not accept identity fields. Known experience IDs receive title, organization, location, and dates from the repository.
- Invalid generated content is not silently repaired. Validation reports the problem and a human corrects it.
- Required experiences are judged from resume entries, not from a model-selected ID list.
- Required skills must appear in generated resume text, not only in source labels.
- Citations record provenance. They do not establish semantic faithfulness.
- Mock mode is labeled `SIMULATED GENERATION` and needs no API key.
- Approval is blocked while structural validation errors remain. Warnings do not block approval. Human factual review is still required in the UI.
- Runtime user data and credentials stay local and are gitignored.

## Setup

Dependencies are listed in `requirements.txt`:

- `pydantic>=2.0`
- `pytest>=8.0`
- `streamlit>=1.32`
- `python-dotenv>=1.0`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
streamlit run app.py
```

The app opens at `http://localhost:8501`.

On first run, missing runtime files are copied from `data/samples/` into:

- `data/experiences.json`
- `data/constraints.json`
- `data/preferences.json`

Those runtime files and `data/sessions/*.json` are gitignored.

## Mock mode

Mock mode is the default. It does not call an LLM API.

In the Generate Resume section, choose **mock**. Two scenarios are available:

- **Successful generation** (`MOCK_SCENARIO=success`)
- **Deliberately invalid: omit a mandatory experience** (`MOCK_SCENARIO=missing_required_experience`)

Optional `.env` settings:

```bash
LLM_MODE=mock
MOCK_SCENARIO=success
```

Mock output copies source bullet text. It ranks repository records by token overlap with the job description and applies mandatory constraints. The UI labels the result `SIMULATED GENERATION`.

## Optional live mode

Live mode is implemented as an OpenAI-compatible chat-completions client. **It has not been verified against a real API in this repository.** No successful live generation result is recorded here.

To try it locally:

1. Copy `.env.example` to `.env`.
2. Set `OPENAI_API_KEY` in `.env`. Do not commit `.env`.
3. Optionally set `LLM_MODE=live`, `OPENAI_MODEL`, `OPENAI_BASE_URL`, `OPENAI_TIMEOUT_SECONDS`, and `OPENAI_JSON_MODE`.
4. In the UI, choose **live** and generate a draft.

Default live settings if unset:

- model: `gpt-4o-mini`
- base URL: `https://api.openai.com/v1`
- timeout: 60 seconds
- JSON mode: enabled

If live mode is selected without `OPENAI_API_KEY`, generation returns `missing_credentials`.

## Synthetic sample data

Committed fixtures in `data/samples/` are synthetic and are not a real employment history.

Experiences:

| ID | Record |
| --- | --- |
| `exp_work_northstar` | Senior Software Engineer, Northstar Payments |
| `exp_work_harbor` | Data Engineer, Harbor Analytics |
| `exp_proj_cli` | Resume Constraint Checker, Personal project |
| `exp_edu_state` | B.S. Computer Science, Lakeside State University |
| `exp_skill_core` | Core skills inventory |

Sample constraints require `exp_edu_state`, the skill `Python`, and the sections `experience` and `education`. Limits are 8 bullets, 180 characters per bullet, and 400 summary characters. Source IDs are required and identity fields are locked.

`data/samples/constraints_impossible.json` marks `exp_edu_state` as both required and forbidden. Preflight rejects that combination and generation does not run.

Use **Load synthetic sample data** in the Experience Repository section to overwrite local runtime files with these fixtures.

## Representative successful case

This expected output is from mock mode, using the sample repository, sample constraints, and the UI default job description:

- Job title: `Backend Engineer`
- Job description: `Seeking a backend engineer with Python API experience.`
- Scenario: successful generation

Observed mock result:

- Model label: `mock-v1:success`
- Structural validation: passed
- Errors: none
- Warnings: none
- Included entries: Northstar Payments, Harbor Analytics, Lakeside State University, Resume Constraint Checker
- Skills line: `Python, SQL, API design`

Expected Markdown after approval:

```markdown
# Summary

B.S. Computer Science with experience in education, computer-science.

# Experience

**Senior Software Engineer**, Northstar Payments (2021-04 – Present)
Remote
- Designed Python payment APIs that served 2 million requests per day.
- Led a team of four engineers delivering ledger reconciliation features.
- Reduced p95 API latency from 420 ms to 180 ms by adding cache layers.

**Data Engineer**, Harbor Analytics (2018-06 – 2021-03)
Seattle, WA
- Built SQL and Python ETL jobs that loaded 1.5 TB of warehouse data nightly.
- Added data-quality checks that cut reporting incidents by 30 percent.

# Skills

Python, SQL, API design

# Education

**B.S. Computer Science**, Lakeside State University (2014-09 – 2018-05)
Madison, WI
- Coursework in algorithms, databases, and distributed systems.

# Projects

**Resume Constraint Checker**, Personal project (2024-02 – 2024-05)
- Wrote a Python CLI that checks resume drafts against mandatory constraints.
```

The mock summary is produced from the first selected record after required experiences are inserted, which is why this sample summary is education-based.

Review steps for this case:

1. Open **Review and Export**.
2. Compare each generated bullet with the cited source text.
3. Check **I have reviewed the generated content for factual accuracy.**
4. Click **Approve draft**.
5. Download the Markdown resume.

## Missing mandatory experience case

Use mock scenario **Deliberately invalid: omit a mandatory experience** with the same sample data and default job description.

Observed failure:

- Model label: `mock-v1:missing_required_experience`
- Structural validation: failed
- `missing_required_experience`: required experience `exp_edu_state` is missing from resume entries
- `missing_required_section`: required section `education` is missing or empty
- Draft entries: Northstar Payments, Harbor Analytics, Resume Constraint Checker
- Approval remains blocked

Recovery steps:

1. Open **Review and Export**.
2. Click **Restore B.S. Computer Science — Lakeside State University**.
3. Confirm that education is restored with the original coursework bullet and source ID `bul_edu_coursework`.
4. Confirm that structural validation now passes.
5. Complete factual review, approve, and download Markdown.

Required experiences are checked on resume entries. Listing `exp_edu_state` only in selected IDs is not enough.

## Unsupported numerical claim warning

The validator extracts numbers from each generated bullet and from that bullet’s cited source bullets only. Commas are removed and text is lowercased before comparison. If a generated number is absent from the cited sources, validation emits a non-blocking warning:

- code: `potential_unsupported_number`
- path example: `sections[0].entries[0].bullets[0]`

Example: the Northstar source bullet says `2 million requests per day`. If the generated bullet is edited to `9 million requests per day` and corrections are saved, structural validation still passes and the warning reports unmatched value `9`.

This heuristic cannot establish semantic faithfulness. It may flag equivalent representations, such as `2 million` versus `2,000,000`. Human factual review is still required before approval.

## Automated tests

```bash
source .venv/bin/activate
pytest
```

The suite covers models, storage, preflight, draft validation, mock generation, live-client error handling with a stubbed HTTP function, review/restore/approval, Markdown export, numerical-claim warnings, and the inclusion report.

Live-client tests do not call the OpenAI API.

## Implemented, mocked, and deferred functionality

Implemented:

- JSON experience repository, constraints, and preferences
- Streamlit UI for repository, settings, generation, review, and export
- Deterministic preflight and structural validation
- Mock generation with success and missing-required-experience scenarios
- Live OpenAI-compatible client code
- Source comparison, restore, bullet correction, approval, and Markdown export
- Inclusion and omission report
- Non-blocking unsupported-number warnings
- Automated tests

Mocked:

- Default generation path uses the local mock client
- Mock drafts copy source bullet text rather than rewriting it
- Live-client unit tests stub the HTTP call

Deferred or not verified:

- Live LLM generation has not been verified against a real API
- PDF export
- Semantic faithfulness scoring
- Session reload UI after page refresh
- Enforcement of preference fields `tone`, `date_format`, and `target_length`

## Known limitations

- Structural validation and source citations do not prove factual accuracy.
- The number check is a regex heuristic and can miss or over-flag claims.
- Mock generation is deterministic and is not a substitute for live model behavior.
- The current mock success summary for the sample data is education-based.
- Reloading the Streamlit page drops the in-memory review session, even though session JSON files remain on disk.
- The review UI can edit bullet text and restore missing mandatory experiences. It does not edit the summary or skill lines.
- Markdown export has no candidate name or contact block.
- Preference fields for tone, date format, and target length are stored but not applied during generation, validation, or export.
- `max_total_bullets` counts entry bullets, not skill-line text.
- Runtime files under `data/*.json` and `data/sessions/` are local working data and are not part of the submitted source tree.
