> Update at the end of any session that changed state. Keep it lean.

## Status
- Status: In review
- Updated: 2026-12-25
- This session (22 Dec, builder): one draft off main applies Dependabot #10 (8 dev tools) and #11 (motion 14 to 15) together, tested here; bug hunt over the model, trainer and worker fixed one real bug: changing the text while it downloaded made the page treat the old model as the new pick (Pause/Resume instead of "Train new model"). Also (25 Dec): the README opens with where to run it, the stage and a picture. Also (25 Dec): Dependabot follows house's preset (monthly, one group, a week's wait after a release).
- Next step: Vin merges the draft, closes Dependabot #2-#11 (old starter folders, and the two this draft covers), and connects Cloudflare Pages (docs/NEEDS-VIN.md)
- Waiting on Vin: merge the draft, close the Dependabot PRs, Cloudflare Pages

## Before anything
1. Read CLAUDE.md, docs/HANDOVER.md and docs/PLAN.md.
2. Run `npm ci --ignore-scripts` and the checks below to confirm green.

## How to work here
- Work on a `claude/` branch with a draft pull request. Identity: `vincentwesley` noreply.
- Checks: `npm run check && npm run build && npm run check:budgets && npm run test:e2e`
