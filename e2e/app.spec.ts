import { expect, test } from "@playwright/test";

test("dark by default, toggles to light, credits present", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.getByRole("heading", { level: 1, name: "Tiny GPT Lab" })).toBeVisible();
  await page.getByRole("button", { name: "Light theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await expect(page.getByText("Made by")).toBeAttached();
});

test("trains on baby names: loss falls, it writes, and attention shows per head", async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto("/");
  await page.getByRole("radio", { name: /Baby names/ }).check();
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect(page.getByRole("button", { name: "Pause" })).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("#st-params")).not.toHaveText("–");

  // The worker writes a sample on its own at step 100.
  await expect(page.locator("#sample-meta")).toContainText("Written on its own at step 100", { timeout: 90_000 });
  await expect(page.locator("#sample")).not.toBeEmpty();

  // Training loss is already well below random guessing (ln of the 27-character vocabulary is about 3.30).
  const loss = Number(await page.locator("#st-loss").textContent());
  expect(loss).toBeGreaterThan(0);
  expect(loss).toBeLessThan(3.0);

  // Attention: one canvas per head, a select with one option per layer.
  await expect(page.locator("#heads canvas")).toHaveCount(4);
  await expect(page.locator("#layer option")).toHaveCount(2);
  await expect(page.locator("#heads canvas").first()).toHaveAttribute("aria-label", /head 1 of 4/);
  await page.locator("#layer").selectOption("1");
  await expect(page.locator("#heads canvas").first()).toHaveAttribute("aria-label", /Layer 2, head 1/);

  // Pause, then write from a start the user typed.
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByRole("button", { name: "Resume" })).toBeVisible();
  await page.getByLabel("Start with").fill("mar");
  await page.getByRole("button", { name: "Write 300 characters" }).click();
  await expect(page.locator("#sample-meta")).toContainText("carrying on from your start");
  await expect(page.locator("#sample")).toHaveText(/^mar[\s\S]{300}$/);
  await expect(page.locator("#sample-meta")).toHaveText(/carrying on from your start:$/);

  // A start with letters the model never saw (the names are lower case) says what it did with them.
  await page.getByRole("textbox", { name: "Start with" }).fill("Mar");
  await page.getByRole("button", { name: "Write 300 characters" }).click();
  await expect(page.locator("#sample-meta")).toContainText("It has never seen “M”, so it read your start without it.");
  await page.getByRole("textbox", { name: "Start with" }).fill("XYZ");
  await page.getByRole("button", { name: "Write 300 characters" }).click();
  await expect(page.locator("#sample-meta")).toContainText("never seen any of your start's characters");

  // The loss chart describes itself for screen readers.
  await expect(page.locator("#chart")).toHaveAttribute("aria-label", /training loss \d\.\d{3}/);
});

test("own text: too short is refused with a clear message", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: /Your own text/ }).check();
  await page.getByLabel("Your text (at least 200 characters)").fill("too short");
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect(page.locator("#status")).toContainText("please paste at least 200");
});

test("own text trains too", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: /Your own text/ }).check();
  await page.getByLabel("Your text (at least 200 characters)").fill("the quick brown fox jumps over the lazy dog. ".repeat(20));
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect(page.locator("#status")).toContainText("Training on 28 different characters", { timeout: 15_000 });
  await expect(page.locator("#st-step")).not.toHaveText("0", { timeout: 15_000 });
  await page.getByRole("button", { name: "Start over" }).click();
  await expect(page.locator("#status")).toContainText("Cleared");
});

test("changing the text while it downloads doesn't pass the old model off as the new pick", async ({ page }) => {
  test.setTimeout(60_000);
  // Hold the Shakespeare download until the pick has changed.
  let release: () => void = () => {};
  const held = new Promise<void>((r) => (release = r));
  await page.route("**/texts/shakespeare.txt", async (route) => {
    await held;
    await route.continue();
  });
  await page.goto("/");
  await page.getByRole("radio", { name: /Shakespeare/ }).check();
  await page.getByRole("button", { name: "Train", exact: true }).click();
  await expect(page.locator("#status")).toHaveText("Loading the text…");
  await page.getByRole("radio", { name: /Baby names/ }).check();
  release();
  // The model trains on Shakespeare, so the page offers a fresh model for Baby names, not Pause/Resume.
  await expect(page.locator("#status")).toContainText("You changed the text or size", { timeout: 20_000 });
  await expect(page.getByRole("button", { name: "Train new model" })).toBeVisible();
});
