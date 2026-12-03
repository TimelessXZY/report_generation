"""UI lifecycle test with a stub model; live generation is tested separately."""
import json
import tempfile
import threading
from pathlib import Path
from werkzeug.serving import make_server
from playwright.sync_api import sync_playwright
from .demo import create_app

class StubLLM:
    calls=[]
    def chat(self,text,temperature=.3,system_message=None):
        self.calls.append(system_message)
        return json.dumps({'claims':[dict(title='核对来源',explanation='根据当前材料分析',evidence_ids=['p1'],stance='cautious',confidence=.8)]})

with tempfile.TemporaryDirectory() as tmp:
    app=create_app(Path(tmp)/'memory.db');app.config['EXPERIENCE_LLM_FACTORY']=StubLLM
    server=make_server('127.0.0.1',0,app,threaded=True)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path=str(Path.home()/'.cache/ms-playwright/chromium-1243/chrome-linux64/chrome'),args=['--no-sandbox'])
            page=browser.new_page(viewport={'width':1280,'height':950});errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(f'http://127.0.0.1:{server.server_port}')
            page.locator('#new').click();page.locator('#claims .claim').first.wait_for()
            page.locator('#claims .claim').nth(1).locator('button').click()
            page.locator('#add').click();assert page.locator('#claims .claim').count()==2
            page.locator('#claims .claim').nth(1).locator('button').click()
            page.locator('[data-field="title"]').fill('审慎判断就业影响')
            page.locator('[data-field="explanation"]').fill('调查只能反映相关关系，不能推出因果。')
            page.locator('#feedback').fill('以后分析就业时不要把相关写成因果；删除了尚未实施却写成已见效的观点。')
            page.locator('#experience-topics').fill('就业')
            page.locator('#approve').click();page.wait_for_function("document.getElementById('approve').disabled")
            page.wait_for_function("document.getElementById('experiences').textContent.includes('active')")
            page.reload();page.wait_for_function("document.getElementById('approve').disabled")
            assert page.locator('#claims .claim').count()==1
            page.locator('#query').fill('港口');page.locator('#recall').click()
            page.wait_for_function("document.getElementById('matches').textContent==='[]'")
            page.locator('#next-query').fill('就业培训');page.locator('#generate').click()
            page.wait_for_function("document.getElementById('topic').textContent.includes('就业培训')")
            assert '本次使用 1 条经验' in page.locator('#topic').inner_text()
            assert any('不要把相关写成因果' in x for x in StubLLM.calls)
            # General feedback alone can be remembered while leaving generated claims unchanged.
            page.locator('#feedback').fill('建议明确执行主体。');page.locator('#approve').click()
            page.wait_for_function("document.getElementById('approve').disabled")
            page.wait_for_function("document.querySelectorAll('#experiences .claim').length===2")
            page.on('dialog',lambda dialog:dialog.accept('明确区分事实、判断和建议。'))
            page.locator('#experiences button').filter(has_text='修订建议').last.click()
            page.wait_for_function("document.getElementById('experiences').textContent.includes('superseded')")
            page.screenshot(path='reports/validation/experience_evolution/review-desktop.png',full_page=True)
            page.set_viewport_size({'width':390,'height':844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.screenshot(path='reports/validation/experience_evolution/review-mobile.png',full_page=True)
            page.locator('#experiences button').filter(has_text='撤销').last.click()
            page.wait_for_function("document.getElementById('experiences').textContent.includes('revoked')")
            assert not errors,errors
            browser.close()
        print('PASS: edit/delete/add, implicit experience capture, general advice only, next-generation recall, scope isolation, revise/revoke, persistence, mobile. Model stub used for UI checks.')
    finally:server.shutdown()
