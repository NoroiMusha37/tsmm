# CLAUDE.md

This file provides guidance to agents when working with code in this repository.

Start every session by reading `AGENTS.md` (DOX contract and index), then `planning/agent-plan.md` §0.3 (session
protocol) and `planning/progress.md`.

## Facts
Every time you get new information about this project, or new way of interaction with 
library/models/services, or specific instructions from user on how to test/implement new feature,
add short description of acquired knowledge here in bulleted list:
- After work is done in worktrees - merge worktree branch into main locally (`git merge`); do NOT push worktree branches to remote; Delete worktree after successful merge;
- If needed DTO model - create pydantic schema in separate schemas.py file related to working module
- Never add anything to `__init__.py`. Use full-path imports.
- Commit on your own without asking, but never push. Before every commit, review the new code critically (robust, optimized, readable, won't break) and fix what you find. Stop and ask the user whenever a question, clarification or decision comes up. Message format: `[verb] rest of the message` (e.g. `[init] project`, `[add] some file`). Never mention Claude in commits: no `Co-Authored-By` trailer, no "Claude" in the message. Keep messages short; do not make separate commits for doc-only (.md) tweaks, include them in the next real commit.
- No licence: no LICENSE file, no licence mention anywhere.
- No comments in code; very short docstrings only on really complex functions and classes.
- No Ukrainian in code (identifiers, comments, docstrings, string literals) or README; Ukrainian only in the report and slides.
- `planning/` is private and gitignored (plans, course PDF, progress log); commit only what the course deliverables need plus agent docs.
- Python 3.13 venv managed by uv: `uv add <pkg>` (dev: `uv add --dev`), run with `uv run ...` (e.g. `uv run pytest -q`).
- Two machines share the repo (sync via git; `planning/` is gitignored, copy it by hand): Windows 11 (`D:\NaUKMA\Model`, PowerShell 5.1 + Git Bash) and macOS (`~/PycharmProjects/tsmm`, zsh). Use OS-neutral paths in code (`pathlib`). On Windows, Git Bash heredocs and inline `python -c` mangle backslashes (a double backslash collapses to one, `\r` and `\f` turn into control characters); on both machines write LaTeX, regexes and any backslash-heavy text only with the Write/Edit tools or a script file. In zsh, a word starting with `=` (e.g. `echo =====`) is expanded as a command path: quote it.
- LaTeX: write Overleaf-compatible XeLaTeX + polyglossia sources; the students compile on Overleaf. The Windows machine has no LaTeX; the macOS machine has TeX Live 2026 (`xelatex`, `biber`, `latexmk`) for local checks: build a copy in the scratchpad (fontspec there cannot find the CMU fonts by name, so swap `CMU Serif` etc. for the files `cmunrm.otf`, `cmunbx.otf`, `cmunti.otf`, `cmunbi.otf`, `cmunss.otf`, `cmuntt.otf` in the copy only; keep font names in the repo for Overleaf). Never claim a compile or page count you have not seen.
