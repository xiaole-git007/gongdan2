const { chromium } = require("playwright"),
  fs = require("fs");
(async () => {
  const b = await chromium.launch({ channel: "msedge", headless: true });
  try {
    const dir = "reports/demo/";
    fs.mkdirSync(dir, { recursive: true });
    const p = await b.newPage({
      viewport: { width: 1440, height: 900 },
      acceptDownloads: true,
    });
    let paused = false,
      seq = 0,
      latest = Promise.resolve();
    const continuous = process.argv.includes("record");
    const recording = async () => {
      while (!paused) {
        await p.screenshot({
          path: dir + "live" + String(++seq).padStart(5, "0") + ".jpg",
          quality: 89,
        });
        await p.waitForTimeout(135);
      }
    };
    p.on("pageerror", (e) => {
      console.error(e);
      process.exitCode = 1;
    });
    p.on("response", (res) => {
      if (res.status() >= 400) console.log(res.status(), res.url());
    });
    let i = 0;
    async function shot(name) {
      await p.waitForTimeout(300);
      await p.evaluate(() =>
        Promise.all([...document.images].map((img) => img.decode())),
      );
      console.log(++i, name);
      await p.screenshot({ path: dir + name + ".png" });
      if (continuous) await p.waitForTimeout(1800);
      await p.screenshot({
        path: dir + "frame" + String(i).padStart(2, "0") + ".jpg",
        quality: 95,
      });
    }
    const click = async (s) =>
      p.getByRole("button", { name: s }).first().click();
    await p.goto("http://127.0.0.1:8022");
    await p.waitForSelector("table");
    if (continuous) latest = recording();
    await shot("p1");
    await click("数据管理");
    await shot("p2");
    await click("模型验证");
    await p.waitForSelector("img");
    await shot("p3");
    await click("单条推理");
    await p.waitForSelector('p[role=status]:has-text("completed")', {
      timeout: 60000,
    });
    await shot("single");
    await click("D02");
    await p.waitForSelector("img");
    await shot("screw");
    await click("D03");
    await p.waitForSelector("img");
    await shot("casting");
    await click("批量运行");
    await p.waitForSelector('p[role=status]:has-text("completed")', {
      timeout: 60000,
    });
    await shot("batch");
    if (!process.argv.includes("quick")) {
      await click("D04");
      await p.waitForSelector("audio");
      await p.locator("audio").evaluate((a) => a.play());
      await shot("p3-audio");
      await click("D05");
      await p.waitForSelector("audio");
      await click("评测分析");
      await p.waitForSelector("img");
      await shot("domain");
    }
    await click("评测分析");
    await click("D02");
    await p.waitForSelector("img");
    await p
      .locator("section select")
      .nth(1)
      .selectOption({ label: "定位偏差" });
    await p.waitForSelector("img");
    await shot("p4");
    await p.locator(".panel").first().scrollIntoViewIfNeeded();
    await p.evaluate(() => scrollBy(0, 340));
    await shot("detail");
    await p.evaluate(() => scrollTo(0, 0));
    await click("复算指标");
    await p.waitForSelector('p:has-text("复算一致")');
    await shot("replay");
    await click("D01");
    await p.waitForSelector("img");
    const dl = p.waitForEvent("download");
    await p.getByText("导出报告").click();
    await (await dl).saveAs(dir + "export.json");
    await shot("trace");
    await p.getByText("标注、匹配与原始预测 JSON").click();
    await p.evaluate(() => scrollBy(0, 620));
    await shot("json");
    paused = true;
    await latest;
    console.log("frames", seq);
    if (continuous) fs.writeFileSync(dir + "frames.txt", String(seq));
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
