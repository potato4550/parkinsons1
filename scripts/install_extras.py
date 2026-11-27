#!/usr/bin/env python3
"""One-time, safe-to-repeat setup: hooks the extras into server/app.py and the upload page.
Run from the repo root:  python scripts/install_extras.py"""
from pathlib import Path
R = Path(__file__).resolve().parents[1]
app = R / 'server/app.py'; t = app.read_text(encoding='utf-8')
if 'scan_extras' not in t:
    app.write_text(t.rstrip('\n') + '\n\nimport scan_extras  # noqa: E402\nscan_extras.install(globals())\n', encoding='utf-8'); print('server/app.py: hooked')
else: print('server/app.py: already hooked')
ui = R / 'web/src/components/ScanUpload.tsx'; u = ui.read_text(encoding='utf-8')
if 'ScanExtras' in u: print('ScanUpload.tsx: already hooked')
else:
    tag = "          <ScanExtras result={result as unknown as { extras?: Extras | null; why?: Why | null }} regions={regions} />\n"
    anchor = next((l for l in u.splitlines(True) if '{result.caveat}' in l), None)
    if anchor is None: print("ScanUpload.tsx: could not find the caveat line. Add this line yourself above it:\n" + tag + "and this import at the top:\nimport { ScanExtras, type Extras, type Why } from './ScanExtras'")
    else:
        u = u.replace(anchor, tag + anchor, 1); first = u.index('\n') + 1
        ui.write_text(u[:first] + "import { ScanExtras, type Extras, type Why } from './ScanExtras'\n" + u[first:], encoding='utf-8'); print('ScanUpload.tsx: hooked')

# Optional: if the stricter server version is installed, its "No score is shown" notes are replaced with wording that
# matches what the extras panel now shows (a clearly labelled exploratory score / textbook-pattern similarity).
import re
u = ui.read_text(encoding='utf-8'); n = u
n = re.sub(r"No score is shown\.", "No validated score is available; an exploratory estimate is shown below and is labelled as such.", n, count=1)
n = re.sub(r"No Alzheimer(?:’|')s estimate is given:", "No validated Alzheimer\u2019s estimate exists (a textbook-pattern similarity is shown below, labelled unvalidated):", n, count=1)
if n != u: ui.write_text(n, encoding='utf-8'); print('ScanUpload.tsx: notice wording updated')
else: print('ScanUpload.tsx: notice wording left as is (no matching text, or already updated)')
