from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from pathlib import Path
from tqdm import tqdm
import argparse
import json
import time
import os


class TweetElasticsearchIndexer:
    """
    Tweet Elasticsearch 索引管理类

    与 wikiCorpus/index.py 中的 ElasticsearchIndexer 类似，但用于：
    - 使用独立的 ES 端口 / 索引
    - 针对 tweets JSONL 数据（单一索引，不区分 article / paragraph）
    - 基于 content_id 去重：已存在相同 content_id 的文档将被跳过
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9201,
        index_name: str = "tweets_index",
        model_path: str = "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116",
    ):
        self.index_name = index_name
        # 配置 Elasticsearch 客户端，兼容 Elasticsearch 7.x 服务器
        # 注意：客户端版本 8.x 连接 7.x 服务器需要禁用 SSL 验证
        self.es = Elasticsearch(
            [f"http://{host}:{port}"],
            request_timeout=30,
            max_retries=3,
            retry_on_timeout=True,
            # 兼容 Elasticsearch 7.x 的设置
            verify_certs=False,  # 禁用 SSL 证书验证（适用于 HTTP 连接）
            ssl_show_warn=False,  # 不显示 SSL 警告
        )

        self.model_path = model_path
        self.model = None

        # 测试连接，添加更详细的错误信息
        try:
            # 使用 info() 方法测试连接，更可靠
            info = self.es.info()
            print(f"✓ 成功连接到 Elasticsearch: http://{host}:{port}")
            print(f"  集群名称: {info.get('cluster_name', 'unknown')}")
            print(f"  版本: {info.get('version', {}).get('number', 'unknown')}")
        except Exception as e:
            # 如果 info() 失败，尝试 ping()
            try:
                if not self.es.ping():
                    raise ConnectionError(f"无法连接到 Elasticsearch: http://{host}:{port}")
            except Exception as ping_error:
                raise ConnectionError(
                    f"无法连接到 Elasticsearch: http://{host}:{port}\n"
                    f"错误详情: {str(ping_error)}\n"
                    f"原始异常: {str(e)}\n"
                    f"请确保 Elasticsearch 服务正在运行，可以使用以下命令检查:\n"
                    f"  curl http://{host}:{port}\n"
                    f"注意：Elasticsearch 客户端版本 8.x 连接 7.x 服务器可能存在兼容性问题"
                )

    # -----------------------------
    # 模型相关
    # -----------------------------
    def load_model(self):
        """加载本地向量模型"""
        if self.model is not None:
            return self.model

        print(f"加载本地模型: {self.model_path}")
        try:
            self.model = SentenceTransformer(str(self.model_path))
            print("模型加载成功!")
        except Exception as e:
            print(f"模型加载失败: {e}")
            print("尝试使用备用路径...")
            fallback_path = str(self.model_path).rsplit("/snapshots/", 1)[0]
            self.model = SentenceTransformer(fallback_path)
            print(f"使用备用路径加载成功: {fallback_path}")
        return self.model

    def generate_vector(self, text: str):
        """为文本生成向量嵌入"""
        if not text:
            return None
        if not self.model:
            self.load_model()
        return self.model.encode(text).tolist()

    # -----------------------------
    # 索引相关
    # -----------------------------
    def create_index(self):
        """
        创建 tweets 索引结构

        这里只定义一个统一的 tweet 文档结构：
        - 使用 content_id 作为 _id，便于基于 content_id 去重
        - 存储原始 tweet 及分析字段
        """
        mapping = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
            },
            "mappings": {
                "properties": {
                    "content_id": {"type": "keyword"},
                    "task_id": {"type": "keyword"},
                    "platform": {"type": "keyword"},
                    "collect_type": {"type": "keyword"},
                    "collect_keyword": {"type": "keyword"},
                    "title": {"type": "text"},
                    "author_name": {"type": "keyword"},
                    "source_url": {"type": "keyword"},
                    "video_url": {"type": "keyword"},
                    "cover_url": {"type": "keyword"},
                    "content": {"type": "text"},
                    "like_count": {"type": "integer"},
                    "share_count": {"type": "integer"},
                    "total_comment_count": {"type": "integer"},
                    "publish_time": {
                        "type": "date",
                        "format": "yyyy-MM-dd||strict_date_optional_time||epoch_millis",
                    },
                    "content_type": {"type": "keyword"},
                    "create_time": {
                        "type": "date",
                        "format": "yyyy-MM-dd||strict_date_optional_time||epoch_millis",
                    },
                    "update_time": {
                        "type": "date",
                        "format": "yyyy-MM-dd||strict_date_optional_time||epoch_millis",
                    },
                    "del_flag": {"type": "keyword"},
                    "analysis_content": {"type": "text"},
                    "analysis_tag": {"type": "keyword"},
                    "video_analysis_json": {"type": "object", "enabled": False},
                    "txt_analysis_json": {"type": "object", "enabled": False},
                    "analysis_summary": {"type": "text"},
                    "analysis_search": {"type": "text"},
                    # 语义向量
                    "text_vector": {
                        "type": "dense_vector",
                        "dims": 1024,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            },
        }

        if self.es.indices.exists(index=self.index_name):
            print(f"索引 {self.index_name} 已存在")
            return False

        self.es.indices.create(index=self.index_name, body=mapping)
        print(f"索引 {self.index_name} 已创建")
        return True

    def bulk_index_tweets(self, tweets, batch_size: int = 100):
        """
        批量索引 tweets 数据

        使用 content_id 作为 _id，并通过 bulk + op_type=create 实现“如果已存在则跳过”。
        ES 中若已存在相同 _id，会返回 version_conflict_engine_exception，
        我们将其计为 skipped，而不是 failed。
        """
        if not tweets:
            return 0, 0, []

        operations = []
        success_count = 0
        skipped_count = 0
        failed_docs = []

        def _flush_ops(ops):
            nonlocal success_count, skipped_count, failed_docs
            if not ops:
                return
            response = self.es.bulk(operations=ops)
            if not response or "items" not in response:
                return

            for op_item, tweet in zip(response["items"], tweets_iter_chunk):
                index_res = op_item.get("create", {}) or op_item.get("index", {})
                error = index_res.get("error")
                if not error:
                    success_count += 1
                else:
                    # 如果是版本冲突，说明 content_id 已存在，视为跳过
                    error_type = error.get("type")
                    if error_type == "version_conflict_engine_exception":
                        skipped_count += 1
                    else:
                        failed_docs.append({"doc": tweet, "error": error})

        # 遍历 tweets，构建 bulk operations
        tweets_iter = iter(tweets)
        while True:
            tweets_iter_chunk = []
            operations = []
            try:
                for _ in range(batch_size):
                    tweet = next(tweets_iter)
                    tweets_iter_chunk.append(tweet)

                    if "content_id" not in tweet:
                        failed_docs.append(
                            {
                                "doc": tweet,
                                "error": {
                                    "type": "missing_content_id",
                                    "reason": "tweet 缺少 content_id 字段",
                                },
                            }
                        )
                        continue

                    # 保证 _id 是字符串
                    doc_id = str(tweet["content_id"])

                    # 生成文本向量（使用 title + content 拼接）
                    text_for_embedding = (tweet.get("title") or "") + "\n" + (
                        tweet.get("content") or ""
                    )
                    if text_for_embedding.strip():
                        tweet["text_vector"] = self.generate_vector(text_for_embedding)

                    # 使用 op_type=create，如果 _id 已存在则跳过
                    operations.append(
                        {
                            "create": {
                                "_index": self.index_name,
                                "_id": doc_id,
                            }
                        }
                    )
                    operations.append(tweet)

            except StopIteration:
                # 正常结束迭代
                pass

            if not tweets_iter_chunk:
                break

            _flush_ops(operations)

        return success_count, skipped_count, failed_docs

    def count_documents(self):
        return self.es.count(index=self.index_name)["count"]

    def refresh_index(self):
        self.es.indices.refresh(index=self.index_name)

    def delete_index(self):
        """删除索引（谨慎使用）"""
        if self.es.indices.exists(index=self.index_name):
            self.es.indices.delete(index=self.index_name)
            print(f"索引 {self.index_name} 已删除")
            return True
        else:
            print(f"索引 {self.index_name} 不存在")
            return False

    def export_failed_docs(self, failed_docs, output_path: Path):
        output_path = Path(output_path)
        with output_path.open("w", encoding="utf-8") as f:
            for item in failed_docs:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"已将 {len(failed_docs)} 个失败文档导出到: {output_path}")


def iter_jsonl_files(dir_path: Path):
    """遍历目录下的所有 .jsonl 文件（不递归）"""
    for p in sorted(dir_path.glob("*.jsonl")):
        if p.is_file():
            yield p


def process_jsonl_file(
    file_path: Path,
    indexer: TweetElasticsearchIndexer,
    batch_size: int = 100,
    limit: int | None = None,
    start_line: int = 0,
    output_stats_dir: Path = None,
):
    """
    处理单个 JSONL 文件并索引到 Elasticsearch

    参数与 wikiCorpus/index.py 中的 process_file 类似，但针对 tweets：
    - 使用 content_id 作为唯一标识
    - 没有 article / paragraph 区分
    """
    batch = []
    success_count = 0
    skipped_count = 0
    total_count = 0
    failed_docs = []
    line_num = 0

    print(f"从 {file_path} 导入 tweets...")
    print(f"限制: {limit if limit else '无限制'}, 起始行: {start_line}")

    try:
        with file_path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(tqdm(f, desc=f"读取 {file_path.name}"), 1):
                if line_num < start_line:
                    continue

                if limit and total_count >= limit:
                    print(f"已达到限制数量 {limit}，停止导入该文件")
                    break

                line = line.strip()
                if not line or not line.endswith("}"):
                    if line_num % 1000 == 0:
                        print(f"跳过第 {line_num} 行: 不完整的 JSON 对象")
                    continue

                try:
                    tweet = json.loads(line)
                except json.JSONDecodeError as e:
                    if line_num % 1000 == 0:
                        print(f"跳过第 {line_num} 行: JSON 解析错误 - {e}")
                    continue

                if "content_id" not in tweet:
                    if line_num % 1000 == 0:
                        print(f"跳过第 {line_num} 行: 缺少 content_id 字段")
                    continue

                batch.append(tweet)
                total_count += 1

                if len(batch) >= batch_size:
                    sc, sk, batch_failed = indexer.bulk_index_tweets(
                        batch, batch_size=batch_size
                    )
                    success_count += sc
                    skipped_count += sk
                    failed_docs.extend(batch_failed)
                    batch = []
                    time.sleep(0.05)

    except Exception as e:
        print(f"导入文件 {file_path} 时出错: {e}")

    # 剩余批次
    if batch:
        sc, sk, batch_failed = indexer.bulk_index_tweets(batch, batch_size=batch_size)
        success_count += sc
        skipped_count += sk
        failed_docs.extend(batch_failed)

    # 刷新索引
    indexer.refresh_index()

    # 如果有失败文档，导出
    if failed_docs:
        failed_path = output_stats_dir / f"failed_imports_{file_path.stem}.jsonl"
        indexer.export_failed_docs(failed_docs, failed_path)

    stats = {
        "file": str(file_path),
        "total": total_count,
        "success": success_count,
        "skipped_existing": skipped_count,
        "failed": len(failed_docs),
        "indexed_total": indexer.count_documents(),
        "processed_until_line": line_num,
    }

    # 保存该文件的进度
    progress_path = output_stats_dir / f"import_progress_{file_path.stem}.json"
    with progress_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="将指定目录下的 tweets JSONL 文件导入到 Elasticsearch（按 content_id 去重）"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="包含 JSONL 文件的目录路径",
    )
    parser.add_argument(
        "--output_stats_dir",
        type=str,
        required=True,
        help="index 处理统计报告输出文件夹路径",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Elasticsearch 主机 (默认: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9201,
        help="Elasticsearch 端口",
    )
    parser.add_argument(
        "--index_name",
        type=str,
        default="tweets_index",
        help="Elasticsearch 索引名 (默认: tweets_index)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=100,
        help="批量导入大小 (默认: 100)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="单个文件限制导入的文档数量 (默认: 0 表示无限制)",
    )
    parser.add_argument(
        "--continue_from",
        type=int,
        default=0,
        help="从指定行继续导入（针对单文件，可在 data_dir 下只保留该文件）",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116",
        help="本地向量模型路径",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="更新模式：删除现有索引并重新创建，索引内只包含此次输入的 JSONL 文件内容",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists() or not data_dir.is_dir():
        print(f"错误: data_dir {data_dir} 不是有效目录")
        exit(1)

    output_stats_dir = Path(args.output_stats_dir)
    if not output_stats_dir.exists() or not output_stats_dir.is_dir():
        print(f"错误: output_stats_dir {output_stats_dir} 不是有效目录")
        exit(1)

    limit = args.limit if args.limit > 0 else None

    print(
        f"开始导入 tweets：目录={data_dir}, 索引={args.index_name}, host={args.host}, port={args.port}"
    )

    indexer = TweetElasticsearchIndexer(
        host=args.host,
        port=args.port,
        index_name=args.index_name,
        model_path=args.model_path,
    )

    # 如果启用更新模式，先删除现有索引
    if args.update:
        print(f"\n更新模式：删除现有索引 {args.index_name}...")
        indexer.delete_index()
        print("索引已删除，将重新创建并导入数据\n")

    # 创建索引（如果不存在）
    indexer.create_index()

    all_stats = []
    for jsonl_file in iter_jsonl_files(data_dir):
        # 如果用户指定 continue_from，只对第一个文件生效，之后文件从头开始
        start_line = args.continue_from if not all_stats else 0
        stats = process_jsonl_file(
            jsonl_file,
            indexer,
            batch_size=args.batch,
            limit=limit,
            start_line=start_line,
            output_stats_dir=output_stats_dir,
        )
        all_stats.append(stats)

    # 汇总结果
    total_processed = sum(s["total"] for s in all_stats)
    total_success = sum(s["success"] for s in all_stats)
    total_skipped = sum(s["skipped_existing"] for s in all_stats)
    total_failed = sum(s["failed"] for s in all_stats)

    print("\n所有文件导入完成:")
    print(f"总处理: {total_processed} 条")
    print(f"成功导入: {total_success} 条")
    print(f"因已存在而跳过: {total_skipped} 条")
    print(f"导入失败: {total_failed} 条")
    print(f"索引中文档总数: {indexer.count_documents()} 条")

    # 保存汇总统计
    summary_path = output_stats_dir / "import_stats_tweets.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "total_processed": total_processed,
                "total_success": total_success,
                "total_skipped_existing": total_skipped,
                "total_failed": total_failed,
                "index_total": indexer.count_documents(),
                "file_details": all_stats,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"统计信息已保存到: {summary_path}")


if __name__ == "__main__":
    main()


