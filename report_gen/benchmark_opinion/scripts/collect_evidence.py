"""Source collection only: never fabricates or automatically approves evidence."""
import concurrent.futures,hashlib,json,re,time
from pathlib import Path
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[1];E=ROOT/'evidence_v1'
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def fetch(url,folder='sources'):
 key=hashlib.sha256(url.encode()).hexdigest()[:16];path=E/folder/f'{key}.json'
 if path.exists():return json.loads(path.read_text())
 out={'source_id':key,'requested_url':url,'fetched_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'status':'failed'}
 try:
  r=requests.get(url,timeout=25,headers={'User-Agent':'Mozilla/5.0'});out.update(final_url=r.url,http_status=r.status_code)
  if r.encoding in [None,'ISO-8859-1']:r.encoding=r.apparent_encoding
  (E/folder/f'{key}.html').write_bytes(r.content)
  out['sha256']=hashlib.sha256(r.content).hexdigest()
  soup=BeautifulSoup(r.text,'html.parser');out['title']=soup.title.get_text(' ',strip=True) if soup.title else ''
  nex=soup.find('script',id='__NEXT_DATA__');detail=None
  if nex:
   try:detail=json.loads(nex.string)['props']['pageProps']['detailData']['contentDetail']
   except (KeyError,TypeError):pass
  if detail:
   body=BeautifulSoup(detail['content'],'html.parser');out['title']=detail['name'];out['published_at']=detail['pubTime']
   out['body_links']=[{'label':a.get_text(' ',strip=True),'url':urljoin(r.url,a['href'])} for a in body.select('a[href]')]
  else:
   for tag in soup(['script','style','nav','header','footer','noscript']):tag.decompose()
   body=soup
   out['body_links']=[{'label':a.get_text(' ',strip=True),'url':urljoin(r.url,a['href'])} for a in body.select('a[href]')]
  text=body.get_text('\n',strip=True)
  out['text']=text;out['paragraphs']=[{'pid':i,'text':x} for i,x in enumerate(text.splitlines()) if len(x.strip())>=15]
  out['status']='fetched' if r.status_code==200 and len(text)>200 else 'unusable'
 except Exception as exc:out['error']=str(exc)
 write(path,out);return out

def originals():
 rows=json.loads((ROOT/'data/sampled_articles.json').read_text());raw={str(r['contId']):r for r in map(json.loads,(ROOT.parent/'pengpai_shelun/pengpai_shelun_raw.jsonl').read_text().splitlines())}
 def one(a):
  r=fetch(a['url'],'editorials');local=raw[str(a['contId'])]
  norm=lambda s:re.sub(r'\s+','',s)
  return {'id':a['benchmark_id'],'local_found':True,'local_url':local['url'],'source_id':r['source_id'],'online_status':r['status'],'title_match':r.get('title')==a['title'],'body_match_ignoring_whitespace':norm(r.get('text',''))==norm(a['content']),'body_links':r.get('body_links',[]),'cited_documents':list(dict.fromkeys(re.findall('《([^》]+)》',a['content']))),'date':a['pubTime']}
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:out=list(pool.map(one,rows))
 write(E/'reports/editorial_audit.json',out)
 print('Audited',len(out),'fetched',sum(r['online_status']=='fetched' for r in out),'with body links',sum(bool(r['body_links']) for r in out))
if __name__=='__main__':originals()
