import json
import os
import random
import argparse
import ast
from datasets import Dataset
import pandas as pd
from PIL import Image
import base64
import io

from datasets import load_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, default="MATH")
parser.add_argument("--dataset_path", type=str, default=None)
parser.add_argument("--num2sample", type=int, default=500)
args = parser.parse_args()

save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"{args.dataset_name}.json")
os.makedirs(os.path.dirname(save_path), exist_ok=True)

image_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",args.dataset_name)
os.makedirs(os.path.dirname(image_save_path), exist_ok=True)


def shuffle_and_sample(data_list, num2sample):
    data_list = deduplicate(data_list)
    random.seed(2024)
    random.shuffle(data_list)
    return data_list[:num2sample]

def deduplicate(data_list):
    seen_queries = set()
    unique_data = []

    for item in data_list:
        if item["query"] not in seen_queries:
            unique_data.append(item)
            seen_queries.add(item["query"])
    if len(unique_data) < len(data_list):
        print(f">> Duplicate samples removed: {len(data_list) - len(unique_data)}")
    return unique_data

if args.dataset_name == "LiveIdea":
    # Adopted from https://github.com/x66ccff/liveideabench/blob/main/keywords_data/keywordsEverywhere20241216.xlsx
    # Load keywords from Excel file
    excel_path = "keywordsEverywhere20241216.xlsx"
    df = pd.read_excel(excel_path, sheet_name="Sheet1", header=1)
    keywords = df['Keyword'].dropna().astype(str).tolist()
    
    # Extract the template string
    template = "Propose a scientific research idea related to the keyword: '{{keywords}}'. Your idea MUST address a meaningful problem in this specific field, offer a novel contribution, and be technically feasible."


    data_list = []
    for idx, keyword in enumerate(keywords):
        # Build the prompt by replacing the placeholder with the actual keyword
        query = template.replace('{{keywords}}', keyword)
        
        data_list.append({
            "id": f"LiveIdea-{idx}",
            "query": query,
            "tag": "creative scientific idea generation",
            "source": args.dataset_name,    
            "gt": None  # Open-ended creative writing tasks don't have a single ground truth answer
        })
        
    # data_list = shuffle_and_sample(data_list, args.num2sample)


elif args.dataset_name == "ArgumentAnnotatedEssays":
    # Adopted from https://github.com/unisg-ics-dsnlp/clear-emnlp2025
    jsonl_path = "essays_data.jsonl"

    with open(jsonl_path, 'r') as f:
        dataset = [json.loads(line) for line in f]
    
    data_list = []
    for item in dataset:
        data_list.append({
            "id": item["graph_id"].split('.')[0],
            # "argument": item["argument"],
            "query": item["topic_detail"],
            "tag": "creative argument generation",
            "source": args.dataset_name,    
            "gt": None  # Open-ended creative writing tasks don't have a single ground truth answer
        })

    # data_list = shuffle_and_sample(data_list, args.num2sample)


elif args.dataset_name == "MacGyver":
    # Adopted from https://github.com/allenai/MacGyver/blob/main/data/MacGyver/problem_solution_pair.xlsx
    xlsx_path = "problem_solution_pair.xlsx"

    df = pd.read_excel(xlsx_path, sheet_name="Sheet1")
    data_list = []
    for idx, row in df.iterrows():
        problem = row['Problem']
        if row['Solvable?'] == 'Yes':
            data_list.append({
                "id": row['ID'],
                "query": problem,
                "tag": "creative problem-solving",
                "source": args.dataset_name,    
                "gt": None  # Open-ended creative writing tasks don't have a single ground truth answer
            })
    # data_list = shuffle_and_sample(data_list, args.num2sample)


elif args.dataset_name == "ArenaHard":
    # Adopted from https://github.com/lmarena/arena-hard-auto
    input_path = "arena_hard.jsonl"

    with open(input_path, 'r') as f:
        dataset = [json.loads(line) for line in f]

    data_list = []
    for item in dataset:
        data_list.append({
            "id": item["uid"],
            "query": item["prompt"],
            "tag": "creative writing",
            "source": args.dataset_name,
            "gt": None  # Open-ended creative writing tasks don't have a single ground truth answer
        })
    # data_list = shuffle_and_sample(data_list, args.num2sample)

else:
    raise ValueError(f"Dataset {args.dataset_name} not supported.")

print(f">> A data sample from the pool:\n{data_list[0]}")

print(f"{'='*50}\n There are {len(data_list)} queries in the pool.")

with open(save_path, 'w') as output_json:
    json.dump(data_list, output_json, indent=4)
