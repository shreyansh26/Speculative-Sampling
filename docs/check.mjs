import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const browser = await chromium.launch({ executablePath: process.env.DOCS_CHROMIUM });
try {
  const page = await browser.newPage({ reducedMotion: 'reduce', offline: true });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.clock.install();
  await page.goto(new URL('./index.html', import.meta.url).href);

  const click = (selector) => page.locator(selector).click();
  const read = (locator) => page.locator(locator).innerText();
  const expectCursors = async (...values) => {
    assert.deepEqual(await page.locator('.metric strong').allTextContents(), values.map(String));
  };

  await expectCursors(4, 3, 2);
  await click('#play');
  await page.clock.runFor(2000);
  await expectCursors(4, 3, 4);
  await click('#play');
  await click('#next');
  await expectCursors(4, 3, 5);
  await click('#next');
  await expectCursors(4, 3, 6);
  await click('[data-frame="4"]');
  await expectCursors(4, 7, 6);
  await click('#next');
  assert.match(await read('#decode-view'), /\[1, 0, 1\].*\[1, 0, 0\].*a = 1.*correction = red/);
  await click('#decode-view summary');
  assert.match(await read('#decode-view details'), /Exp\(1\)/);
  await click('#next');
  await expectCursors(6, 5, 4);
  assert.match(await read('#cache-view'), /prior/);
  await click('#next');
  assert.match(await read('#decode-view'), /Next draft input\s+a\s+red/);

  await page.selectOption('#sampler', 'greedy');
  await page.selectOption('#scenario', 'first');
  await click('[data-frame="6"]');
  await expectCursors(5, 4, 3);
  assert.match(await read('#decode-view'), /New output IDs\s+the/);
  await page.selectOption('#scenario', 'all');
  await expectCursors(8, 7, 6);
  assert.match(await read('#decode-view'), /New output IDs\s+a\s+blue\s+kite\s+today/);
  await page.selectOption('#scenario', 'clip');
  await expectCursors(5, 4, 3);
  assert.match(await read('#decode-view'), /The budget keeps only the first proposal/);
  await click('#next');
  assert.match(await read('#decode-view'), /Output budget reached/);

  async function run(prompt, result, expectedTitles) {
    await page.locator('#prompt-length').fill(String(prompt));
    await click('#run-graph');
    assert.match(await page.locator('#request-status .eyebrow').textContent(), result);
    for (const title of expectedTitles) {
      await click('#graph-next');
      assert.equal(await read('#request-status strong'), title);
    }
    assert.equal(await page.locator('#run-graph').isEnabled(), true);
  }

  const replay = ['Draft · Replay', 'Verify · Replay', 'Append · Replay', 'Read the length on the host'];
  const capture = ['Warm up on a side stream', 'Capture three stage graphs', 'Restore request state and RNG', ...replay];
  await run(511, /1 KV split · Cache miss/, capture);
  await run(512, /4 KV splits · Cache miss/, capture);
  await run(4096, /16 KV splits · Cache miss/, capture);
  await run(700, /4 KV splits · Cache hit/, replay);
  await run(511, /1 KV split · Cache hit/, replay);
  assert.deepEqual(await page.locator('[data-bucket]').allTextContents(), Array(3).fill('3 graphs cached'));
  await page.selectOption('#graph-mode', 'eager');
  await run(512, /Eager execution/, ['Draft · Eager', 'Verify · Eager', 'Append · Eager', 'Read the length on the host']);
  await page.selectOption('#graph-mode', 'graph');
  await page.selectOption('#new-tokens', '1');
  await run(4095, /Prefill only/, ['The seed fills the budget']);
  await click('#reset-graph');
  assert.deepEqual(await page.locator('[data-bucket]').allTextContents(), Array(3).fill('Empty'));
  assert.equal(await page.getAttribute('#prompt-length', 'max'), '8184');

  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await click('#run-graph');
  await page.clock.runFor(1400);
  assert.equal(await read('#request-status strong'), 'Warm up on a side stream');
  await click('#graph-pause');
  await page.clock.runFor(2800);
  assert.equal(await read('#request-status strong'), 'Warm up on a side stream');
  await click('#graph-pause');
  await page.clock.runFor(8400);
  assert.equal(await read('#request-status strong'), 'Read the length on the host');
  await page.emulateMedia({ reducedMotion: 'reduce' });

  for (const width of [320, 375, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    const fits = () => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
    await click('[data-frame="4"]');
    await click('#next');
    assert.equal(await fits(), true, `Verify overflows at ${width}px`);
    await click('[data-frame="6"]');
    assert.equal(await fits(), true, `Append overflows at ${width}px`);
  }
  assert.deepEqual(errors, []);
  console.log('Offline decoding, graph cache, and responsive layout checks passed.');
} finally {
  await browser.close();
}
