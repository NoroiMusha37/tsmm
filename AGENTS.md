# DOX framework

- DOX is highly performant AGENTS.md hierarchy installed here
- Agent must follow DOX instructions across any edits

## Core Contract

- AGENTS.md files are binding work contracts for their subtrees
- Work products, source materials, instructions, records, assets, and durable docs must stay understandable from the nearest applicable AGENTS.md plus every parent AGENTS.md above it

## Read Before Editing

1. Read the root AGENTS.md
2. Identify every file or folder you expect to touch
3. Walk from the repository root to each target path
4. Read every AGENTS.md found along each route
5. If a parent AGENTS.md lists a child AGENTS.md whose scope contains the path, read that child and continue from there
6. Use the nearest AGENTS.md as the local contract and parent docs for repo-wide rules
7. If docs conflict, the closer doc controls local work details, but no child doc may weaken DOX

Do not rely on memory. Re-read the applicable DOX chain in the current session before editing.

## Update After Editing

Every meaningful change requires a DOX pass before the task is done.

Update the closest owning AGENTS.md when a change affects:

- purpose, scope, ownership, or responsibilities
- durable structure, contracts, workflows, or operating rules
- required inputs, outputs, permissions, constraints, side effects, or artifacts
- user preferences about behavior, communication, process, organization, or quality
- AGENTS.md creation, deletion, move, rename, or index contents

Update parent docs when parent-level structure, ownership, workflow, or child index changes. Update child docs when parent changes alter local rules. Remove stale or contradictory text immediately. Small edits that do not change behavior or contracts may leave docs unchanged, but the DOX pass still must happen.

## Hierarchy

- Root AGENTS.md is the DOX rail: project-wide instructions, global preferences, durable workflow rules, and the top-level Child DOX Index
- Child AGENTS.md files own domain-specific instructions and their own Child DOX Index
- Each parent explains what its direct children cover and what stays owned by the parent
- The closer a doc is to the work, the more specific and practical it must be

## Child Doc Shape

- Create a child AGENTS.md when a folder becomes a durable boundary with its own purpose, rules, responsibilities, workflow, materials, or quality standards
- Work Guidance must reflect the current standards of the project or user instructions; if there are no specific standards or instructions yet, leave it empty
- Verification must reflect an existing check; if no verification framework exists yet, leave it empty and update it when one exists

Default section order:
- Purpose
- Ownership
- Local Contracts
- Work Guidance
- Verification
- Child DOX Index

## Style

- Keep docs concise, current, and operational
- Document stable contracts, not diary entries
- Put broad rules in parent docs and concrete details in child docs
- Prefer direct bullets with explicit names
- Do not duplicate rules across many files unless each scope needs a local version
- Delete stale notes instead of explaining history
- Trim obvious statements, repeated rules, misplaced detail, and warnings for risks that no longer exist

## Closeout

1. Re-check changed paths against the DOX chain
2. Update nearest owning docs and any affected parents or children
3. Refresh every affected Child DOX Index
4. Remove stale or contradictory text
5. Run existing verification when relevant
6. Report any docs intentionally left unchanged and why

## User Preferences

When the user requests a durable behavior change, record it here or in the relevant child AGENTS.md

- Git: Commit on your own without asking, but never push. Before every commit, review the new code critically (robust, optimized, readable, won't break) and fix what you find. Stop and ask the user whenever a question, clarification or decision comes up.
- Commit messages: `[verb] rest of the message` (e.g. `[init] project`, `[add] some file`); never mention Claude in commits (no co-author trailer, no "Claude" in the message); keep messages short; doc-only tweaks go into the next real commit, not a separate one
- Worktrees: merge the worktree branch into `main` locally, never push worktree branches, delete the worktree after a successful merge
- Languages: report and slides in Ukrainian; no Ukrainian anywhere in code (identifiers, comments, docstrings, strings), `README.md` or agent docs; Ukrainian figure captions live in the LaTeX sources
- LaTeX: write Overleaf-compatible sources; the students compile on Overleaf; local XeLaTeX checks are possible only on the macOS machine (see `CLAUDE.md`)
- No licence: no LICENSE file and no licence mention anywhere in the repo
- Code: no comments; very short docstrings only on really complex functions and classes
- Python: dependencies via `uv add`, commands via `uv run`; DTOs as pydantic models in the module's `schemas.py`; `__init__.py` files stay empty; full-path imports

## Project

Bachelor research project (NaUKMA, *Theory of Systems and Mathematical Modelling*): Keen's (1995) debt-crisis model on top of Goodwin's growth cycle, after Grasselli & Costa Lima (2012). Deliverables: public reproducible Python repo, Ukrainian LaTeX report (15–20 pp), Beamer slides, live demo, defense pack. The binding execution plan is `planning/agent-plan.md`; follow its session protocol (§0.3) and non-negotiables (§0.2).

## Child DOX Index

- `planning/AGENTS.md` — private, gitignored: agent plan (Plan 2), student overview (Plan 1), course PDF, progress log
- `src/keen/AGENTS.md` — the `keen` package: parameters, model, analysis, solvers, control
- `tests/AGENTS.md` — pytest suite and its fast/slow split
- `scripts/AGENTS.md` — one script per figure/table, run by `run_all.py`
- `report/AGENTS.md` — Ukrainian LaTeX report for Overleaf
- `slides/AGENTS.md` — Ukrainian Beamer slides for Overleaf
- `results/AGENTS.md` — generated numbers and LaTeX macros
- `figures/AGENTS.md` — generated figures
- `demo/AGENTS.md` — live defense demo
- `data/AGENTS.md` — raw observed series for the calibration and their sources

Root-owned files: `README.md` (public overview, install/run), `CLAUDE.md` (Claude Code facts), `pyproject.toml` + `uv.lock` (deps, pytest config), `.python-version` (uv interpreter pin, 3.13), `run_all.py` (regenerates results and figures), `.gitignore`.

The repo holds only what the course deliverables need (code, tests, data, results, figures, demo, report and slides sources) plus these agent docs; everything else stays in `planning/` or is not written.
