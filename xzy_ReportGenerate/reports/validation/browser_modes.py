"""Browser regression: UI chooses modes; rendering uses actual saved report data."""
import copy,json
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[2]
completed=json.loads((root/'reports/validation/e2e_result.json').read_text())
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path=str(Path.home()/'.cache/ms-playwright/chromium-1243/chrome-linux64/chrome'),headless=True,args=['--no-sandbox'])
 page=browser.new_page(viewport={'width':1440,'height':1000});errors=[];posted=[]
 page.on('pageerror',lambda error:errors.append(str(error)))
 page.route('https://fonts.googleapis.com/**',lambda route:route.abort())
 page.route('https://fonts.gstatic.com/**',lambda route:route.abort())
 def submit(route):
  payload=route.request.post_data_json;posted.append(payload)
  route.fulfill(json={'success':True,'job_id':payload['writing_mode']+'-test'})
 def status(route):
  row=copy.deepcopy(completed)
  mode='api' if 'api-test' in route.request.url else 'lora'
  row['writing_mode']=mode
  if mode=='api':
   row['stages']=[stage for stage in row['stages'] if stage['key']!='draft'];row['stage_index']=len(row['stages'])-1
   row['structured_draft']=None;row['stats']['writer']='api:Qwen/Qwen2.5-72B-Instruct';row['stats']['quality']={}
  route.fulfill(json={'success':True,'job':row})
 page.route('**/api/report/generate',submit)
 page.route('**/api/report/status/*',status)
 page.goto('http://127.0.0.1:5000/',wait_until='domcontentloaded')
 page.locator('#report-query').fill('新加坡人工智能产业发展与治理')
 for mode in ['lora','api']:
  page.locator('#report-writing-mode').select_option(mode)
  page.locator('#btn-generate-report').click()
  page.wait_for_function("document.querySelector('#btn-generate-report').disabled === false")
  assert posted[-1]['writing_mode']==mode
  assert page.locator('#report-card').is_visible()
  assert page.locator('#arguments-card').is_visible()
  assert page.locator('#stage-list li').count()==(7 if mode=='lora' else 6)
  assert page.locator('#report-draft').is_visible()==(mode=='lora')
  if mode=='lora':
   assert '2027' in page.locator('#report-audit').inner_text()
 page.locator('#report-style').select_option('gongwen')
 assert page.locator('#report-writing-mode').input_value()=='api'
 assert page.locator('#report-writing-mode option[value=lora]').evaluate('(el) => el.disabled')
 page.locator('#report-style').select_option('shelun')
 assert not page.locator('#report-writing-mode option[value=lora]').evaluate('(el) => el.disabled')
 page.locator('[data-tab=benchmark]').click();assert page.locator('.leaderboard tbody tr').count()==4
 page.locator('[data-tab=style]').click();assert page.locator('#panel-style').is_visible()
 page.locator('[data-tab=report]').click()
 page.screenshot(path=str(root/'reports/validation/web-modes-desktop.png'))
 page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
 page.screenshot(path=str(root/'reports/validation/web-modes-mobile.png'))
 assert not errors,errors
 browser.close();print('PASS: per-task mode payloads, report/argument rendering, mode-specific progress, audit, draft, style restriction, tabs and mobile layout.')
