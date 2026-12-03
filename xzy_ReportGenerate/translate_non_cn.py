import argparse
import json
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any


def contains_chinese(text: str) -> bool:
    """
    判断文本中是否包含中文字符。
    
    注意：CJK Unified Ideographs (\u4e00-\u9fff) 范围包含中文、日语和韩语共用的汉字。
    为了更准确判断是否为中文，我们检查：
    1. 是否包含 CJK 统一汉字
    2. 同时不包含明显的日语假名（平假名、片假名）或韩语谚文
    
    如果文本包含汉字且没有日语/韩语特征字符，则认为是中文。
    如果文本包含日语假名或韩语谚文，则不是中文，需要翻译替换。
    """
    if not text:
        return False
    
    has_cjk_ideograph = False
    has_japanese_kana = False
    has_korean_hangul = False
    
    for ch in text:
        # CJK 统一汉字（中文、日语、韩语共用）
        if "\u4e00" <= ch <= "\u9fff":
            has_cjk_ideograph = True
        # 日语平假名
        elif "\u3040" <= ch <= "\u309f":
            has_japanese_kana = True
        # 日语片假名
        elif "\u30a0" <= ch <= "\u30ff":
            has_japanese_kana = True
        # 韩语谚文
        elif "\uac00" <= ch <= "\ud7af":
            has_korean_hangul = True
    
    # 如果包含日语假名或韩语谚文，则不是中文（需要翻译）
    if has_japanese_kana or has_korean_hangul:
        return False
    
    # 如果包含汉字且没有日语/韩语特征，则认为是中文
    if has_cjk_ideograph:
        return True
    
    return False


def extract_translation_parts(value: str) -> Tuple[str, str]:
    """
    从 txt_analysis_json[0]['value'] 中提取翻译后的 title 和 content。

    按用户描述，该 value 形如：
        "翻译后的标题\\n\\n翻译后的内容"

    实际数据示例中往往长这样：
        "标题：xxx\\n\\n内容：yyy"

    这里的策略：
    - 先按第一个 '\\n\\n' 进行 split 成两段
    - 第一段作为新 title，第二段作为新 content
    - 如果只有一段，就同时赋给 title 和 content
    """
    if not value:
        return "", ""

    parts = value.split("\n\n", 1)
    if len(parts) == 2:
        new_title, new_content = parts
    else:
        new_title = new_content = value
    return new_title.strip(), new_content.strip()


def find_translation_item(txt_analysis_json: Any) -> Optional[Dict[str, Any]]:
    """
    在 txt_analysis_json 列表中找到第一个 key == '翻译' 的元素。
    """
    if not isinstance(txt_analysis_json, list):
        return None
    for item in txt_analysis_json:
        if isinstance(item, dict) and item.get("key") == "翻译":
            return item
    return None


def process_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    处理单条记录：
    - 如果 title 和 content 中任一个包含中文，则不做修改
    - 否则尝试从 txt_analysis_json 中取翻译并替换 title / content
    """
    title = record.get("title") or ""
    content = record.get("content") or ""

    # 如果任意一个字段已经是中文，则认为不需要替换
    if contains_chinese(title) or contains_chinese(content):
        return record

    txt_analysis_json = record.get("txt_analysis_json")
    translation_item = find_translation_item(txt_analysis_json)
    if not translation_item:
        return record

    value = translation_item.get("value")
    if not isinstance(value, str):
        return record

    new_title, new_content = extract_translation_parts(value)

    # 如果解析后仍然为空，就不替换
    if not new_title and not new_content:
        return record

    record["title"] = new_title or record.get("title")
    record["content"] = new_content or record.get("content")
    return record


def process_jsonl_file(src_path: Path, dst_path: Path) -> Tuple[int, int]:
    """
    处理单个 jsonl 文件：
    - 一次性读取所有数据到 list
    - 对每条记录应用 process_record
    - 一次性写入所有数据

    返回：(总行数, 被修改的行数)
    """
    # 一次性读取所有数据
    records = []
    with src_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append(obj)
            except json.JSONDecodeError:
                # 保持原样，避免丢数据
                records.append({"__raw_line__": line})

    # 对每条记录进行处理
    total = 0
    modified = 0
    processed_records = []
    
    for record in records:
        # 如果是原始行（JSON 解析失败），直接保留
        if "__raw_line__" in record:
            processed_records.append(record["__raw_line__"])
            total += 1
            continue

        before_title = record.get("title")
        before_content = record.get("content")

        record = process_record(record)

        after_title = record.get("title")
        after_content = record.get("content")

        if before_title != after_title or before_content != after_content:
            modified += 1

        processed_records.append(record)
        total += 1

    # 一次性写入所有数据
    with dst_path.open("w", encoding="utf-8") as fout:
        for item in processed_records:
            if isinstance(item, str):
                # 原始行（JSON 解析失败的情况）
                fout.write(item + "\n")
            else:
                # 处理后的记录
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    return total, modified


def iter_jsonl_files(dir_path: Path) -> List[Path]:
    """
    遍历目录下所有 .jsonl 文件（不递归），返回路径列表。
    """
    return sorted(p for p in dir_path.glob("*.jsonl") if p.is_file())


def main():
    parser = argparse.ArgumentParser(
        description=(
            "遍历指定目录下所有 JSONL 文件："
            "如果检测到 title 和 content 不是中文，则使用 txt_analysis_json 中的翻译替换。"
        )
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="包含 JSONL 文件的目录路径，例如 /home/admin2024/repos/xzy_ReportGenerate/tweets",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_translated",
        help="输出文件后缀（默认: _translated，对应 xxx_translated.jsonl）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help=(
            "新的 JSONL 文件输出目录（默认: 空，表示输出到原文件所在目录）。"
            "仅在未使用 --overwrite 时生效。"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖原始文件（谨慎使用）。指定该参数时，将直接在原文件上修改，不再生成 *_translated.jsonl",
    )

    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    if not data_dir.exists() or not data_dir.is_dir():
        print(f"错误: data_dir {data_dir} 不是有效目录")
        raise SystemExit(1)

    jsonl_files = iter_jsonl_files(data_dir)
    if not jsonl_files:
        print(f"目录 {data_dir} 下未找到任何 .jsonl 文件")
        raise SystemExit(0)

    print(f"将在目录 {data_dir} 下处理 {len(jsonl_files)} 个 JSONL 文件")

    output_dir: Optional[Path] = None
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    grand_total = 0
    grand_modified = 0

    for src_path in jsonl_files:
        # 决定输出文件路径：
        # 1) 如果使用 --overwrite，则直接写回原文件
        # 2) 否则：
        #    - 若指定 --output_dir，则写入该目录下的 <原文件名+suffix>.jsonl
        #    - 否则在原目录下生成 <原文件名+suffix>.jsonl
        if args.overwrite:
            dst_path = src_path
        else:
            target_dir = output_dir if output_dir is not None else src_path.parent
            dst_name = src_path.stem + args.suffix + src_path.suffix
            dst_path = target_dir / dst_name

        print(f"\n处理文件: {src_path.name} -> {dst_path}")

        total, modified = process_jsonl_file(src_path, dst_path)
        print(f"  总行数: {total}, 替换了翻译的行数: {modified}")

        grand_total += total
        grand_modified += modified

    print("\n全部处理完成")
    print(f"总记录数: {grand_total}, 其中替换为翻译的记录数: {grand_modified}")


if __name__ == "__main__":
    main()


