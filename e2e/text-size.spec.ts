import { expect, test } from "@playwright/test";

// A phone's text turned up (Android's largest is 200%: 32px instead of 16) on a 360px screen. Before the fix even 150%
// pushed every step card past the edge: the text choices are a fieldset, which is as wide as its widest word by default,
// and the cards' grid let it grow. Nothing may run off the screen now.
test.use({
  viewport: { width: 360, height: 780 },
  launchOptions: { ...(process.env.PW_CHROMIUM_PATH ? { executablePath: process.env.PW_CHROMIUM_PATH } : {}), args: ["--blink-settings=defaultFontSize=32"] },
});

test("200% text stays on a phone's screen", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("main h2").first()).toBeVisible();
  expect(await page.evaluate(() => getComputedStyle(document.documentElement).fontSize)).toBe("32px");
  const cut = await page.evaluate(() => {
    const edge = document.documentElement.clientWidth + 1;
    const clipped = (el: Element) => {
      for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) if (getComputedStyle(p).overflowX !== "visible") return true;
      return false;
    };
    return [...document.querySelectorAll("body *")]
      .filter((el) => el.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && el.getBoundingClientRect().width > 1)
      .filter((el) => el.getBoundingClientRect().right > edge && !clipped(el))
      .map((el) => `${el.tagName}.${el.getAttribute("class") ?? ""}: ${(el.textContent ?? "").trim().slice(0, 30)}`);
  });
  expect(cut).toEqual([]);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});
