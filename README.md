# VLM GitHub Releases Navigator (Selector-Based)

A CLI tool that uses a vision-language model (VLM) plus Playwright to navigate GitHub **using selector targets** derived from a compact DOM interaction map. It does **not** use bounding boxes or coordinate clicks. The agent navigates to a repository’s Releases page and extracts the latest release version, tag, and author.

## What This Does
- Opens GitHub and searches for a target repo.
- Navigates to the repository page.
- Opens Releases (or goes to `/releases/latest`).
- Extracts the latest release metadata using a VLM.

## Key Design Points
- **Selector-only navigation:** Actions are executed with Playwright locators driven by VLM targets (role/name, href fragments, labels, placeholders, or unique selectors from the interaction map).
- **Resilient extraction:** Extraction is performed on `/releases/latest` with a full-page screenshot to ensure the latest card is visible.
- **Automatic scrolling:** If the interaction map doesn’t contain a suitable target, the agent scrolls down to explore.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

## Configuration
Required environment variable:
- `OPENAI_API_KEY`

Optional model overrides:
- `OPENAI_MODEL_VLM` (default: `gpt-5-mini`)
- `OPENAI_MODEL_ROUTER` (default: `gpt-5-nano`)
- `OPENAI_MODEL_PROMPT` (default: `gpt-5-mini`)

Two ways to configure:

Option A: export directly
```bash
export OPENAI_API_KEY="your_key_here"
```

Option B: use a .env file
```bash
cp .env.example .env

```

## Usage (Repo Required)
Run with an explicit repo every time:

```bash
python navigate.py --repo "openclaw/openclaw" --mode hybrid_dom
```

Headed mode (debug):
```bash
python navigate.py --repo "openclaw/openclaw" --mode hybrid_dom --headed
```

Custom start URL and prompt:
```bash
python navigate.py --repo "openclaw/openclaw" --mode hybrid_dom \
  --url "https://github.com" \
  --prompt "search for openclaw and get the latest release"
```

Override models:
```bash
python navigate.py --repo "openclaw/openclaw" --mode hybrid_dom \
  --vlm-model gpt-5-mini --router-model gpt-5-nano --prompt-model gpt-5-mini
```

Write JSON to file:
```bash
python navigate.py --repo "openclaw/openclaw" --mode hybrid_dom --out output.json
```

Increase recursion limit (if needed):
```bash
python navigate.py --repo "openclaw/openclaw" --mode hybrid_dom --recursion-limit 100
```

## Output
The tool prints JSON to stdout

## How The Agent Works
- **Observe:** Capture a screenshot and build a compact DOM interaction map.
- **Decide:** Ask the VLM for the next action using the interaction map (selectors only).
- **Act:** Execute actions via Playwright locators (href, role+name, label/placeholder, text, or unique selector).
- **Validate:** Detect progress, recover from stalls, and scroll when targets aren’t present.
- **Extract:** Navigate to `/releases/latest`, capture a full-page screenshot, and parse version/tag/author.

## Debug Artifacts
Each run saves artifacts to `runs/<timestamp>/`:
- `step_01.png`, `step_02.png`, ...
- `step_01_observation.json`
- `step_01_action.json`

## Limitations & Failure Modes
- UI changes, cookie banners, or rate limits may reduce navigation reliability.
- Logged-out GitHub pages sometimes change layout depending on location or experiments.
- Release extraction is screenshot-based; if the latest release card is hidden, extraction may fail.

## Safety & Privacy
- **No login state is stored.**
- Browser profiles, cookies, and caches are ignored via `.gitignore` and are not part of the repo.
- Only raw screenshots are sent to the VLM.

## Reproducibility Notes
- Default viewport: 1280x720
- Default limits: `max_steps=25`, `max_retries=3`
- Use `--headed` to visually debug.
