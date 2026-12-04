#!/bin/bash
# progress_report.md -> progress_report.pdf (pandoc HTML + headless Chromium; no LaTeX needed)
cd "$(dirname "$0")"
pandoc progress_report.md -s --mathml -o progress_report.html --metadata pagetitle="Progress report" -c style.css
node -e "
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + process.cwd() + '/progress_report.html', { waitUntil: 'networkidle' });
  await p.pdf({ path: 'progress_report.pdf', format: 'Letter', margin: { top: '0.6in', bottom: '0.6in', left: '0.65in', right: '0.65in' }, printBackground: true });
  await b.close();
})();"
