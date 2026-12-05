#!/bin/bash
# $N.md -> $N.pdf (pandoc HTML + headless Chromium; no LaTeX needed)
cd "$(dirname "$0")"
export N=${1:-progress_report}  # e.g. progress_report_v2
pandoc $N.md -s --mathml -o $N.html --metadata pagetitle="Progress report" -c style.css
node -e "
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + process.cwd() + '/' + process.env.N + '.html', { waitUntil: 'networkidle' });
  await p.pdf({ path: process.env.N + '.pdf', format: 'Letter', margin: { top: '0.7in', bottom: '0.7in', left: '0.75in', right: '0.75in' }, printBackground: true });
  await b.close();
})();"
