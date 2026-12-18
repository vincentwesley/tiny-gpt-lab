# Needs Vin

Two things, in this order. Nothing here costs money (Cloudflare Pages free plan).

## 1. Merge the pull request

1. Open the pull request "Tiny GPT Lab: train a tiny GPT in the browser" on https://github.com/vincentwesley/tiny-gpt-lab/pulls.
2. Check the CI tick at the bottom is green.
3. Press **Ready for review** (it is a draft so nothing merges by itself).
4. Press **Squash and merge**, then **Confirm squash and merge**.

## 2. Put it online with Cloudflare Pages (one time, about 5 minutes)

1. Go to https://dash.cloudflare.com and sign in with the same Cloudflare account you use for your portfolio.
2. In the left menu, open **Workers & Pages** (it may sit under **Compute**).
3. Press **Create application** (top right).
4. At the bottom of the page, press the small link **Looking to deploy Pages? Get started**. (Do not use the Workers "Import a repository" button above it.)
5. Next to **Import an existing Git repository**, press **Get started**.
6. Pick your GitHub account **vincentwesley** in the list.
   - If `tiny-gpt-lab` is not in the repository list: press **+ Add account** (or the link to configure the GitHub app), choose **vincentwesley**, keep **Only select repositories**, add **tiny-gpt-lab** to the list, press **Save**, and you come back to Cloudflare.
7. Select **tiny-gpt-lab** and press **Begin setup**.
8. Fill in **Set up builds and deployments**:
   - Project name: `tiny-gpt-lab` (this gives the address https://tiny-gpt-lab.pages.dev)
   - Production branch: `main`
   - Framework preset: **None**
   - Build command: `npm run build`
   - Build output directory: `dist`
   - Root directory: leave empty
9. Open **Environment variables (advanced)**, press **+ Add variable**, and add:
   - Variable name: `NODE_VERSION`
   - Value: `24`
10. Press **Save and Deploy**. Wait for the build log to say **Success** (about 1 to 2 minutes).
11. Open https://tiny-gpt-lab.pages.dev on your phone and your computer. Press **Train** and check the loss number falls and a sample appears at step 100.
12. Tell me in Claude Duet that it is live, or send the address if Cloudflare gave a different one. I'll add it to the README, the GitHub repo's About box (if you want) and the tracker, which meets the project's finish line.

If the build fails, copy the last 20 lines of the build log into Claude Duet and I'll fix it.
