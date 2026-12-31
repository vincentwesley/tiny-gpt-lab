> Update at the end of any session that changed state. Keep it lean.

## Status
- Status: In review
- Updated: 2026-12-31
- 31 Dec (builder, Inbox 650): odd texts of your own (one letter, two letters, emoji, Windows line ends, combining accents, right-to-left scripts, exactly 200 characters, more than 256 different) all train, write and show attention at both sizes. One real fault: a 'Start with' holding letters the model never saw (for example 'Mar' on the lower-case baby names) was read without them, silently, while the page said it carried on from your start. The page now says which letters it left out, or that it began on its own (worker sends `skipped`; skippedNote in src/ui/format.ts). Tests: tokenizer, format, e2e/app.spec.ts. 42 unit, 46 e2e.
- 29 Dec (builder, Inbox 549): with a phone's text turned up (150% and more) on a 360px screen, every step card ran past the edge, because the text choices are a fieldset (as wide as its widest word by default) inside grids that let it grow. Fixed in src/style.css (minmax(0, 1fr), min-width 0, a block for very large text at the end); test e2e/text-size.spec.ts. Reading-help spacing at 320px and a Tab / Shift+Tab walk: fine. 40 unit, 46 e2e.
- 27 Dec (builder, Inbox 399): with a Windows contrast theme on, the loss chart's key was gone and the chosen logo size looked like the rest; redrawn with the theme's own colours at the end of src/style.css and src/brand/logo.css (test in e2e/logo.spec.ts). Anything new that is only a background or a shadow needs a line there.
- This session (22 Dec, builder): one draft off main applies Dependabot #10 (8 dev tools) and #11 (motion 14 to 15) together, tested here; bug hunt over the model, trainer and worker fixed one real bug: changing the text while it downloaded made the page treat the old model as the new pick (Pause/Resume instead of "Train new model"). Also (25 Dec): the README opens with where to run it, the stage and a picture. Also (25 Dec): Dependabot follows house's preset (monthly, one group, a week's wait after a release).
- Next step: Vin merges the draft, closes Dependabot #2-#11 (old starter folders, and the two this draft covers), and connects Cloudflare Pages (docs/NEEDS-VIN.md)
- Waiting on Vin: Vin Steps 41, put it online on Cloudflare Pages (docs/NEEDS-VIN.md, section 2); also merge this draft and close the Dependabot PRs

## Known gaps
- Red check on main (26 Dec): it is the Automerge workflow declining this draft ("Pull request is still a draft"). GitHub files workflow_run runs under main's newest commit, so it shows there; no code or CI fault. It goes away once this draft is merged.

## Before anything
1. Read CLAUDE.md, docs/HANDOVER.md and docs/PLAN.md.
2. Run `npm ci --ignore-scripts` and the checks below to confirm green.

## How to work here
- Work on a `claude/` branch with a draft pull request. Identity: `vincentwesley` noreply.
- Checks: `npm run check && npm run build && npm run check:budgets && npm run test:e2e`
