import json,random,hashlib,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def save(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    data=json.loads((ROOT/'ArgGenBench/data/test.json').read_text());rng=random.Random(42)
    # Round robin across shuffled topics, alternate construction stages when available.
    topics=collections.defaultdict(list)
    for r in data:topics[r['topic']].append(r)
    names=sorted(topics);rng.shuffle(names)
    for rows in topics.values():rng.shuffle(rows)
    ids=[]
    for i,t in enumerate(names[:50]):
        stage='Stage1' if i%2==0 else 'Stage2'
        choices=[r for r in topics[t] if r['id'].startswith(stage)] or topics[t]
        ids.append(choices[0]['id'])
    save(ROOT/'configs/pilot_ids.json',ids)
    shuffled=list(data);rng.shuffle(shuffled);save(ROOT/'configs/repeat_ids.json',[r['id'] for r in shuffled[:100]])
    save(ROOT/'configs/human_review_ids.json',ids)
    # Independently authored development topics; never use benchmark reference answers.
    subjects=[('a pottery studio','label shared glaze jars with large print'),('a chess club','offer quiet analysis tables'),('a community choir','rotate rehearsal warm-up leaders'),('a makerspace','require tool-return checklists'),('an aquarium hobby club','keep a shared equipment lending register'),('a knitting circle','publish beginner-friendly pattern notes'),('an amateur astronomy club','use red lamps during observation nights'),('a board-game cafe','set aside one shelf for short games'),('a neighborhood seed library','mark seed packets by planting month'),('a small puppet theatre','schedule a relaxed matinee'),('a sailing club','record equipment inspections on paper'),('a ceramics class','allow extra drying time for large pieces'),('an origami club','sort donated paper by thickness'),('a bell-ringing group','record practice attendance'),('a terrarium workshop','provide reusable demonstration kits'),('a juggling club','provide soft practice balls'),('a model railway club','publish a wiring legend'),('a fountain-pen club','use washable ink at beginner events'),('a weaving workshop','lend adjustable stools'),('a calligraphy circle','offer left-handed practice guides')]
    dev=[]
    for i,(setting,proposal) in enumerate(subjects):
        instruction=f'Write a {"150-200" if i%2==0 else "250-300"} word argument {"supporting" if i%3 else "opposing"} the proposal that {setting} should {proposal}. Use a polite tone, causal reasoning, and address a practical objection. Your audience is the group organizers.'
        dev.append({'id':f'Dev-{i+1}','topic':setting+': '+proposal,'instruction':instruction})
    save(ROOT/'configs/dev.json',dev)
    manifest={'test_sha256':hashlib.sha256((ROOT/'ArgGenBench/data/test.json').read_bytes()).hexdigest(),'test_n':len(data),'topics':len(topics),'pilot_selection':'seed42 shuffled topics, one item per first 50 topics; alternate preferred Stage1/Stage2, fallback if unavailable','pilot_stages':dict(collections.Counter(x.split('-')[0] for x in ids)),'development':'20 manually authored topics; no reference answers; semantic non-overlap reviewed before generation'}
    save(ROOT/'configs/data_manifest.json',manifest)
if __name__=='__main__':main()
