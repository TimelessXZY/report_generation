"""Run: python -m unittest discover -s annotation -v"""
import copy
import tempfile
import unittest
from pathlib import Path
import app as editor


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.original_output = editor.OUTPUT
        editor.OUTPUT = Path(self.temp.name) / 'annotations.jsonl'
        self.client = editor.app.test_client()

    def tearDown(self):
        editor.OUTPUT = self.original_output
        self.temp.cleanup()

    def test_round_trip_and_conflict(self):
        rows = self.client.get('/api/articles').get_json()
        originals = editor.load(editor.SOURCE)
        self.assertEqual(len(rows), 100)
        for row, original in zip(rows, originals):
            self.assertEqual(row['reference_output'], original['reference_output'])
            self.assertEqual(len([i for i in row['checklist'] if i['id'].startswith('rubric-')]), 9)
        row = rows[0]
        checks = copy.deepcopy(row['checklist'])
        checks.pop(0)
        checks[0]['criterion'] = '人工修改要求'
        checks.append({'id': 'manual-test', 'dimension': 'D6', 'criterion': '新增检查要求', 'scoring': '人工评分细则', 'origin': 'manual'})
        payload = dict(checklist=checks, revision=0, annotator='测试标注员')
        response = self.client.put(f'/api/articles/{row["benchmark_id"]}/checklist', json=payload)
        self.assertEqual(response.status_code, 200)
        saved = editor.load(editor.OUTPUT)
        self.assertEqual(len(saved), 100)
        self.assertEqual(saved[0]['checklist'], checks)
        self.assertEqual(saved[0]['annotation']['status'], 'confirmed')
        self.assertEqual(saved[1]['annotation']['status'], 'pending')
        for result, original in zip(saved, originals):
            for key in original:
                self.assertEqual(result[key], original[key])
        self.assertEqual(self.client.put(f'/api/articles/{row["benchmark_id"]}/checklist', json=payload).status_code, 409)
        self.assertEqual(self.client.get('/api/articles').get_json()[0]['checklist'], checks)
        exported = self.client.get('/api/export')
        self.assertEqual(exported.data.decode(), editor.OUTPUT.read_text())

    def test_invalid_save_does_not_write(self):
        item = {'id': 'x', 'dimension': 'D1', 'criterion': '', 'scoring': 'test'}
        response = self.client.put('/api/articles/pp_editorial_001/checklist', json={'revision': 0, 'checklist': [item]})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(editor.OUTPUT.exists())
        item['criterion'] = 'test'
        response = self.client.put('/api/articles/pp_editorial_001/checklist', json={'revision': 0, 'checklist': [item, item]})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(editor.OUTPUT.exists())


if __name__ == '__main__':
    unittest.main()
