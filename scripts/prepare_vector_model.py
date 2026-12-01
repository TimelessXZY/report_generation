"""Convert the existing, trusted local BGE checkpoint to portable safetensors.
Run in the original compatible environment (Transformers < 4.50), e.g.:
 /home/admin2024/anaconda3/envs/hf-env/bin/python scripts/prepare_vector_model.py
Does not change the original model. Never pass untrusted checkpoint paths.
"""
import argparse
from pathlib import Path
from sentence_transformers import SentenceTransformer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', default='/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116')
parser.add_argument('--output', default=str(Path(__file__).resolve().parents[1] / '.runtime' / 'bge-large-zh-v1.5'))
args = parser.parse_args()
output = Path(args.output)
if output.exists():
    raise SystemExit(f'Refusing to overwrite existing model: {output}')
model = SentenceTransformer(args.source, device='cpu', local_files_only=True)
model.save_pretrained(str(output), safe_serialization=True)
print(f'Saved safe local vector model: {output}')
