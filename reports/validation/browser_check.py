"""Read-only browser verification against a real pipeline job; run with base Python."""
import json
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
job = json.loads((ROOT/'reports/validation/e2e_job.json').read_text())['job_id']
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=str(Path.home()/'.cache/ms-playwright/chromium-1243/chrome-linux64/chrome'), headless=True, args=['--no-sandbox'])
    page = browser.new_page(viewport={'width':1440,'height':1000})
    page.route('https://fonts.googleapis.com/**', lambda route:route.abort())
    page.route('https://fonts.gstatic.com/**', lambda route:route.abort())
    errors=[]
    page.on('pageerror', lambda error:errors.append(str(error)))
    page.add_init_script(f'localStorage.setItem("rg-report-job", "{job}")')
    page.goto('http://127.0.0.1:5000/',wait_until='domcontentloaded')
    page.wait_for_selector('#stage-list li',timeout=15000)
    assert page.locator('#stage-list li').count()==7
    page.locator('[data-tab="benchmark"]').click()
    assert page.locator('.leaderboard tbody tr').count()==4
    page.locator('[data-tab="style"]').click()
    assert page.locator('#panel-style').is_visible()
    page.locator('[data-tab="report"]').click()
    status=json.load(urllib.request.urlopen(f'http://127.0.0.1:5000/api/report/status/{job}'))['job']
    if status['arguments_ready']:
        assert page.locator('#arguments-card').is_visible()
        for kind in ['arguments'] + (['report'] if status['report_ready'] else []):
            response=urllib.request.urlopen(f'http://127.0.0.1:5000/api/report/{job}/{kind}.docx')
            assert response.read(2)==b'PK'
    if status['report_ready']:
        assert page.locator('#report-card').is_visible()
        assert page.locator('#report-view').inner_text().strip()
        assert 'LoRA' in page.locator('#report-final-stats').inner_text() or 'lora' in page.locator('#report-final-stats').inner_text()
        page.locator('#report-draft summary').click()
        assert 'sections' in page.locator('#report-draft-view').inner_text()
    page.screenshot(path=str(ROOT/'reports/validation/web-desktop.png'))
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.screenshot(path=str(ROOT/'reports/validation/web-mobile.png'))
    assert not errors,errors
    browser.close()
    print('PASS browser; real job status:',status['status'],status['stage'])
