> Update at the end of any session that changed state. Keep it lean.

## Status
- Status: MVP built, waiting on Vin to merge the draft PR and connect Cloudflare Pages
- Updated: 2026-12-21
- This session (21 Dec, manager): added `.devpulse.json` so the DevPulse hub shows a one-line description and a cover picture for this project (the repo has no GitHub description). Earlier: built the whole app (model, worker training, loss chart, samples, attention maps), tests, README, demo GIF and docs
- Next step: once live, add the address to the README and the tracker row (Autopilot Projects, ML-08); then only fix real bugs
- Waiting on Vin: merge the PR and follow docs/NEEDS-VIN.md

## Before anything
1. Read CLAUDE.md, docs/HANDOVER.md and docs/PLAN.md.
2. Run `npm ci --ignore-scripts` and the checks below to confirm green.

## How to work here
- Work on a `claude/` branch with a draft pull request. Identity: `vincentwesley` noreply.
- Checks: `npm run check && npm run build && npm run check:budgets && npm run test:e2e`
