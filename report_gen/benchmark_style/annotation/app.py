"""Local benchmark checklist editor. python annotation/app.py --port 5001"""
import argparse
import copy
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from flask import Flask, jsonify, request, send_file

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'pengpai_shelun_benchmark_100.jsonl'
OUTPUT = ROOT / 'pengpai_shelun_benchmark_100_annotated.jsonl'
LOCK = RLock()
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024


def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def initial_checklist(row):
    items = []
    for section in row['input']['sections']:
        # Split explicitly separated facts into independently editable checks.
        for n, fact in enumerate(filter(None, re.split(r'[；;]', section['draft'])), 1):
            items.append({'id': f'content-{section["id"]}-{n}', 'dimension': 'D1',
                          'criterion': f'覆盖以下素材信息（{section["function"]}）：{fact.strip()}',
                          'scoring': '核对信息是否保留、遗漏或含义反转；本项作为 D1 内容覆盖度评分依据，不单独计分。',
                          'origin': 'input.sections'})
    rubric = (ROOT / 'pengpai_rubric_0_5.md').read_text(encoding='utf-8')
    for code, title, body in re.findall(r'### (D\d) ([^\n]+)\n(.*?)(?=\n### |\n## |\Z)', rubric, re.S):
        items.append({'id': f'rubric-{code}', 'dimension': code, 'criterion': title.strip(),
                      'scoring': body.strip(), 'origin': 'pengpai_rubric_0_5.md'})
    return items


def records():
    originals = load(SOURCE)
    saved = {row['benchmark_id']: row for row in load(OUTPUT)} if OUTPUT.exists() else {}
    result = []
    for original in originals:
        row = copy.deepcopy(original)
        prior = saved.get(row['benchmark_id'])
        row['checklist'] = prior['checklist'] if prior else row.get('checklist', initial_checklist(row))
        row['annotation'] = prior.get('annotation', {}) if prior else {'status': 'pending', 'revision': 0}
        result.append(row)
    return result


def persist(rows):
    # Atomic replacement keeps the JSONL valid if the process is interrupted.
    fd, name = tempfile.mkstemp(dir=OUTPUT.parent, prefix='.checklist-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, OUTPUT)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@app.get('/')
def index():
    return send_file(Path(__file__).with_name('index.html'))


@app.get('/api/articles')
def articles():
    with LOCK:
        return jsonify(records())


@app.put('/api/articles/<bid>/checklist')
def save(bid):
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get('checklist'), list):
        return jsonify(message='checklist 必须是数组'), 400
    items = data['checklist']
    if len(items) > 300:
        return jsonify(message='单篇最多 300 条细则'), 400
    ids = set()
    for item in items:
        if not isinstance(item, dict):
            return jsonify(message='每条细则必须是对象'), 400
        for key in ('id', 'dimension', 'criterion', 'scoring'):
            if not isinstance(item.get(key), str) or not item[key].strip() or len(item[key]) > 20000:
                return jsonify(message=f'细则的 {key} 不能为空，且不能超过 20000 字符'), 400
        if item['id'] in ids or item['dimension'] not in [f'D{i}' for i in range(1, 10)]:
            return jsonify(message='条目 ID 必须唯一，维度必须为 D1–D9'), 400
        ids.add(item['id'])
    annotator = data.get('annotator', '')
    if not isinstance(annotator, str) or len(annotator) > 100:
        return jsonify(message='标注员姓名最多 100 字符'), 400
    with LOCK:
        rows = records()
        row = next((r for r in rows if r['benchmark_id'] == bid), None)
        if row is None:
            return jsonify(message='文章不存在'), 404
        revision = row['annotation'].get('revision', 0)
        if data.get('revision') != revision:
            return jsonify(message='该文章已被其他窗口修改，请刷新后重新核对。当前修改仍保留在页面中。'), 409
        row['checklist'] = items
        row['annotation'] = {'status': 'confirmed', 'revision': revision + 1,
                             'annotator': annotator.strip(), 'confirmed_at': datetime.now(timezone.utc).isoformat()}
        persist(rows)
        return jsonify(annotation=row['annotation'], checklist=row['checklist'])


@app.get('/api/export')
def export():
    with LOCK:
        # Export reflects confirmed disk state only, including pending initial checklists.
        content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records())
    return app.response_class(content, mimetype='application/x-ndjson',
        headers={'Content-Disposition': 'attachment; filename="pengpai_shelun_benchmark_100_annotated.jsonl"'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5001)
    parser.add_argument('--host', default='0.0.0.0')
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, threaded=True)
