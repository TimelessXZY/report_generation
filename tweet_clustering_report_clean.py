#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
早报段落聚类和报告生成脚本
基于 zaobao_paragraphs_new 索引，实现段落检索、聚类和报告生成
"""

from modules.runtime_secrets import get_api_key
from modules.argument_review.markdown_review import (
    save_arguments_markdown_from_game_result,
    save_arguments_markdown_from_summaries,
)
from modules.retrieval_artifacts import (
    DEFAULT_ARTICLE_INDEX,
    build_review_artifacts_dir,
    retrieve_top_articles,
    save_articles_at_argument_phase,
)

DEFAULT_PARAGRAPH_INDEX = "zaobao_paragraphs_new"

import numpy as np
import json
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
from tqdm import tqdm
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from datetime import datetime
import argparse
from models_inference.api_model import APIModel
from modules.query_rewriter import rewrite_query
from modules.plan_write_agent import PlanWriteAgent, resolve_writing_mode
from modules.vector_search import search_vectors
from modules.agentic_report.workflow import run_agentic_report_game
from modules.agentic_report.metrics import build_and_save_run_metrics
from modules.agentic_report.llm_judge import build_and_save_llm_judge

def load_prompt(prompt_name: str, prompts_dir: Optional[Path] = None) -> str:
    """
    从文件加载prompt模板
    
    Args:
        prompt_name: prompt文件名（不含扩展名）
        prompts_dir: prompts目录路径，如果为None则使用默认路径
        
    Returns:
        prompt模板字符串
    """
    if prompts_dir is None:
        # 获取脚本所在目录，然后定位到prompts目录
        script_dir = Path(__file__).parent
        prompts_dir = script_dir / "prompts"
    
    prompt_file = prompts_dir / f"{prompt_name}.txt"
    
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt文件不存在: {prompt_file}")
    
    with prompt_file.open('r', encoding='utf-8') as f:
        return f.read().strip()


class TweetClustering:
    """
    早报段落聚类工具类：检索 zaobao 段落、聚类并使用大模型总结论点。
    类名保留 TweetClustering 以兼容现有脚本与审阅模块。
    """
    
    def __init__(self, es_host="localhost", es_port=9201, 
                 model_path=None, llm_api_key=None,
                 paragraph_index: str = DEFAULT_PARAGRAPH_INDEX,
                 article_index: str = DEFAULT_ARTICLE_INDEX):
        """
        初始化聚类工具
        
        Args:
            es_host: Elasticsearch主机地址
            es_port: Elasticsearch端口
            model_path: 向量模型路径
            llm_api_key: 大语言模型API密钥
            paragraph_index: 段落索引名称
            article_index: 文章索引名称
        """
        self.paragraph_index = paragraph_index
        self.article_index = article_index
        # 连接Elasticsearch，添加超时和重试设置
        self.es = Elasticsearch(
            [f"http://{es_host}:{es_port}"],
            request_timeout=30,
            max_retries=3,
            retry_on_timeout=True
        )
        
        # 测试连接，添加更详细的错误信息
        try:
            if not self.es.ping():
                raise ConnectionError(f"无法连接到Elasticsearch: http://{es_host}:{es_port}")
            print(f"✓ 成功连接到Elasticsearch: http://{es_host}:{es_port}")
        except Exception as e:
            raise ConnectionError(
                f"无法连接到Elasticsearch: http://{es_host}:{es_port}\n"
                f"错误详情: {str(e)}\n"
                f"请确保 Elasticsearch 服务正在运行，可以使用以下命令检查:\n"
                f"  curl http://{es_host}:{es_port}"
            )
        
        # 加载向量模型
        if not model_path:
            # 默认模型路径
            import os
            prepared = Path(__file__).resolve().parent / ".runtime" / "bge-large-zh-v1.5"
            model_path = os.environ.get("RG_MODEL_PATH") or (str(prepared) if (prepared / "model.safetensors").exists() else
                "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116")
        
        self.model_path = model_path
        self.model = None
        
        # 初始化大语言模型API
        if not llm_api_key:
            llm_api_key = get_api_key("default")
        
        self.llm = APIModel(
            model="Qwen/Qwen2.5-32B-Instruct",
            api_key=llm_api_key,
            api_url="https://api.siliconflow.cn/v1"
        )
    
    def load_model(self):
        """加载向量模型(如果尚未加载)"""
        if not self.model:
            print(f"加载文本向量模型: {self.model_path}")
            self.model = SentenceTransformer(str(self.model_path))
        return self.model
    
    def search_paragraphs(self, query: str, size: int = 100,
                          index_name: Optional[str] = None) -> List[Dict]:
        """
        根据查询语句在段落索引中做语义检索。

        Args:
            query: 查询语句
            size: 返回结果数量
            index_name: 段落索引名称，默认 self.paragraph_index

        Returns:
            段落列表（含 text、article_id 等字段）
        """
        index_name = index_name or self.paragraph_index
        self.load_model()

        query_vector = self.model.encode(query).tolist()

        print(f"搜索相关段落，索引={index_name}，查询: '{query}'")

        try:
            response = search_vectors(self.es, index_name, "text_vector", query_vector, size,
                                      ["id", "text_str", "article_id", "regions", "elements", "china_related"])
        except Exception as e:
            print(f"搜索出错: {e}")
            return []

        results = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            paragraph_id = source.get("id", hit["_id"])
            text = (source.get("text_str") or "").strip()
            results.append({
                "score": hit["_score"],
                "id": str(hit["_id"]),
                "content_id": str(paragraph_id),
                "text": text,
                "article_id": source.get("article_id"),
                "regions": source.get("regions"),
                "elements": source.get("elements"),
                "china_related": source.get("china_related"),
            })

        print(f"找到 {len(results)} 个相关段落")
        return results

    def search_tweets(self, query: str, size: int = 100,
                      index_name: Optional[str] = None) -> List[Dict]:
        """兼容旧接口：实际检索 zaobao 段落。"""
        return self.search_paragraphs(
            query, size=size, index_name=index_name or self.paragraph_index
        )

    def cluster_paragraphs(self, paragraphs: List[Dict],
                           eps: float = 0.3, min_samples: int = 2) -> Dict[str, Any]:
        """
        使用 DBSCAN 对段落进行聚类。

        Args:
            paragraphs: 段落列表，每项需含 id、text
            eps: DBSCAN 的 eps 参数
            min_samples: DBSCAN 的 min_samples 参数

        Returns:
            聚类结果
        """
        if not paragraphs:
            return {"error": "没有输入段落"}

        self.load_model()
        texts = [p["text"] for p in paragraphs]

        print("生成段落向量嵌入...")
        embeddings = self.model.encode(
            texts,
            batch_size=8,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        print(f"使用DBSCAN进行聚类 (eps={eps}, min_samples={min_samples})...")
        clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(embeddings)

        labels = clustering.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"识别出 {n_clusters} 个聚类，有 {list(labels).count(-1)} 个噪声点")

        clusters = {}

        def _item_payload(idx: int) -> Dict[str, Any]:
            p = paragraphs[idx]
            return {
                "id": p["id"],
                "content_id": p.get("content_id", p["id"]),
                "text": p["text"],
                "article_id": p.get("article_id"),
                "regions": p.get("regions"),
                "elements": p.get("elements"),
                "china_related": p.get("china_related"),
                "score": p.get("score"),
                "embedding": embeddings[idx].tolist(),
            }

        for i, label in enumerate(labels):
            if label == -1:
                clusters.setdefault("noise", []).append(_item_payload(i))
            else:
                cluster_id = f"cluster_{label}"
                clusters.setdefault(cluster_id, []).append(_item_payload(i))
        
        # 为每个聚类选择代表性样本
        representative_samples = {}
        for cluster_id, items in clusters.items():
            if cluster_id == "noise" or len(items) <= 1:
                continue
                
            # 获取聚类的代表性样本（离中心最近的样本）
            representative = self._select_representative_samples(items)
            representative_samples[cluster_id] = representative
        
        return {
            "n_clusters": n_clusters,
            "n_noise": list(labels).count(-1),
            "clusters": clusters,
            "representative_samples": representative_samples
        }

    def cluster_tweets(self, tweets: List[Dict],
                       eps: float = 0.3, min_samples: int = 2) -> Dict[str, Any]:
        """兼容旧接口：实际对段落聚类。"""
        return self.cluster_paragraphs(tweets, eps=eps, min_samples=min_samples)
    
    def _select_representative_samples(self, cluster_items: List[Dict], 
                                     num_samples: int = 3) -> List[Dict]:
        """
        从聚类中选择代表性样本
        
        Args:
            cluster_items: 聚类中的项目
            num_samples: 要选择的样本数量
            
        Returns:
            代表性样本列表
        """
        if len(cluster_items) <= num_samples:
            return cluster_items
        
        # 计算聚类的中心点
        embeddings = np.array([item["embedding"] for item in cluster_items])
        center = np.mean(embeddings, axis=0)
        
        # 计算每个点到中心的距离
        distances = np.array([np.linalg.norm(e - center) for e in embeddings])
        
        # 选择距离中心最近的几个点
        closest_indices = np.argsort(distances)[:num_samples]
        
        return [cluster_items[i] for i in closest_indices]
    
    def generate_argument_summary(self, 
                                 cluster_results: Dict[str, Any], 
                                 prompt_template: Optional[str] = None) -> Dict[str, str]:
        """
        使用大模型总结每个聚类的主要论点
        
        Args:
            cluster_results: 聚类结果
            prompt_template: 提示模板，如果为None则从文件加载
            
        Returns:
            每个聚类的论点总结
        """
        if not prompt_template:
            prompt_template = load_prompt("argument_summary_prompt")
        
        summaries = {}
        representative_samples = cluster_results.get("representative_samples", {})
        
        for cluster_id, samples in representative_samples.items():
            paragraphs_text = ""
            for i, sample in enumerate(samples):
                paragraphs_text += f"段落{i+1}：{sample['text']}\n\n"

            prompt = prompt_template.format(paragraphs=paragraphs_text)
            
            # 调用大模型生成总结
            print(f"生成聚类 {cluster_id} 的论点总结...")
            try:
                summary = self.llm.chat(prompt, temperature=0.3)
                summaries[cluster_id] = summary
                print(f"聚类 {cluster_id} 的论点总结生成完成")
            except Exception as e:
                print(f"生成聚类 {cluster_id} 总结时出错: {e}")
                summaries[cluster_id] = f"生成总结失败: {str(e)}"
        
        return summaries


def generate_markdown_report(report: Dict[str, Any]) -> str:
    """
    生成 Markdown 格式的报告
    
    Args:
        report: 报告字典，包含标题、摘要、聚类等信息
        
    Returns:
        Markdown 格式的报告字符串
    """
    md_lines = []
    
    # 标题
    md_lines.append(f"# {report['title']}")
    md_lines.append("")
    md_lines.append(f"**生成时间**: {report['generated_date']}")
    md_lines.append(f"**查询关键词**: {report['query']}")
    md_lines.append("")
    
    # 统计信息
    stats = report['stats']
    md_lines.append("## 统计信息")
    md_lines.append("")
    total = stats.get("total_paragraphs", stats.get("total_tweets", 0))
    md_lines.append(f"- 总段落数: {total}")
    md_lines.append(f"- 聚类数: {stats['cluster_count']}")
    md_lines.append(f"- 噪声点数: {stats['noise_count']}")
    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")
    
    # 第一部分：按报告风格展示正文标题
    report_style = report.get("report_style", "shelun")
    section_title_map = {
        "shelun": "社论",
        "gongwen": "公文报告"
    }
    section_title = section_title_map.get(report_style, "报告摘要")
    md_lines.append(f"## 一、{section_title}")
    md_lines.append("")
    md_lines.append(report['summary'])
    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")
    
    # 第二部分：细节分析
    md_lines.append("## 二、细节分析")
    md_lines.append("")
    
    # 遍历每个聚类
    for i, cluster in enumerate(report['clusters'], 1):
        cluster_id = cluster['id']
        summary = cluster['summary']
        cluster_items = cluster.get('tweets', cluster.get('paragraphs', []))
        
        md_lines.append(f"### 聚类 {i}: {cluster_id.replace('_', ' ').title()}")
        md_lines.append("")
        
        # 添加论点总结（包含解释和证据）
        # summary 已经包含了论点、解释和证据（根据 prompt 要求）
        md_lines.append("#### 论点分析")
        md_lines.append("")
        md_lines.append(summary)
        md_lines.append("")
        
        if cluster_items:
            md_lines.append("#### 相关段落参考")
            md_lines.append("")
            md_lines.append("以下是与该聚类相关的代表性早报段落，用于验证上述论点中的证据来源：")
            md_lines.append("")
            for j, para in enumerate(cluster_items, 1):
                md_lines.append(f"**段落 {j}**")
                md_lines.append("")
                if para.get("article_id") is not None:
                    md_lines.append(f"- **文章ID**: {para['article_id']}")
                if para.get("id"):
                    md_lines.append(f"- **段落ID**: {para.get('content_id', para.get('id'))}")
                if para.get("score") is not None:
                    md_lines.append(f"- **相关度分数**: {para['score']:.4f}")
                if para.get("regions"):
                    md_lines.append(f"- **区域标签**: {para['regions']}")
                if para.get("elements"):
                    md_lines.append(f"- **要素标签**: {para['elements']}")
                md_lines.append(f"- **内容**: {para.get('text', '')}")
                md_lines.append("")
        
        md_lines.append("---")
        md_lines.append("")
    
    return "\n".join(md_lines)


def generate_report(clustering_tool: TweetClustering, query: str, 
                   size: int = 200, eps: float = 0.2, 
                   min_samples: int = 3, output_path: Optional[str] = None,
                   report_style: str = "shelun",
                   index_name: Optional[str] = None,
                   article_index: Optional[str] = None,
                   progress=None, arguments_ready=None,
                   evaluate: bool = True,
                   writing_mode: Optional[str] = None) -> Dict[str, Any]:
    """
    生成完整的报告
    
    Args:
        clustering_tool: TweetClustering实例
        query: 查询关键词
        size: 搜索返回的段落数量
        eps: DBSCAN的eps参数
        min_samples: DBSCAN的min_samples参数
        output_path: 输出文件路径（可选）
        report_style: 报告风格，可选 "shelun"(社论) 或 "gongwen"(公文)
        index_name: 段落 ES 索引名
        article_index: 文章 ES 索引名
        
    Returns:
        完整的报告字典
    """
    paragraph_index = index_name or clustering_tool.paragraph_index
    article_index_name = article_index or clustering_tool.article_index
    notify = progress or (lambda stage, message: None)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    artifacts_dir = build_review_artifacts_dir(query, run_timestamp)
    try:
        writing_mode = resolve_writing_mode(report_style, writing_mode)
        notify("rewrite", "正在改写查询并检索相关文章与段落…")
        print(f"搜索关键词: '{query}', 索引={paragraph_index}, 获取{size}个段落")
        print("  [1/6] 正在调用 LLM 改写查询词（约 10-30 秒）…")
        rewrite_state = rewrite_query(query=query, llm=clustering_tool.llm, report_type=report_style)
        rewritten_queries = rewrite_state.get("rewritten_queries", [query])
        print(f"  [1/6] 查询词改写完成，共 {len(rewritten_queries)} 个检索词")

        retrieved_articles = retrieve_top_articles(
            clustering_tool,
            query=query,
            article_index=article_index_name,
        )

        per_query_size = max(1, size // max(1, len(rewritten_queries)))
        merged_paragraphs: List[Dict[str, Any]] = []
        seen_ids = set()

        for rewritten_query in rewritten_queries:
            batch = clustering_tool.search_paragraphs(
                rewritten_query, size=per_query_size, index_name=paragraph_index
            )
            for para in batch:
                unique_key = str(para.get("content_id") or para.get("id"))
                if unique_key in seen_ids:
                    continue
                seen_ids.add(unique_key)
                merged_paragraphs.append(para)
                if len(merged_paragraphs) >= size:
                    break
            if len(merged_paragraphs) >= size:
                break

        paragraphs = merged_paragraphs

        if not paragraphs:
            return {
                "success": False,
                "message": f"未找到相关段落（索引: {paragraph_index}）"
            }

        # Store retrieved evidence before later agents can fail.
        (artifacts_dir / "retrieved_paragraphs.json").write_text(
            json.dumps(paragraphs, ensure_ascii=False, indent=2), encoding="utf-8")
        notify("cluster", f"正在对 {len(paragraphs)} 个段落进行聚类…")

        print(f"  [2/6] 检索到 {len(paragraphs)} 个段落，开始 ES 多查询搜索…")
        print(f"  [3/6] 对{len(paragraphs)}个段落进行 DBSCAN 聚类分析 (eps={eps}, min_samples={min_samples})…")
        cluster_results = clustering_tool.cluster_paragraphs(
            paragraphs,
            eps=eps,
            min_samples=min_samples,
        )
        
        if "error" in cluster_results:
            return {
                "success": False,
                "message": cluster_results["error"]
            }

        normalized_style = report_style.strip().lower()
        if normalized_style not in {"shelun", "gongwen"}:
            return {
                "success": False,
                "message": f"不支持的报告风格: {report_style}，可选值: shelun 或 gongwen"
            }

        arguments_markdown_path = artifacts_dir / f"arguments_{normalized_style}.md"

        # 第三步：Agentic v2 多角色博弈观点生成
        notify("argument", "正在进行多角色观点生成、质询、事实裁判与筛选…")
        print("  [4/6] 启动 Agentic v2 观点生成：5 专家角色 + 反方质询 + 政策审查 + 事实裁判 + 收益筛选")
        game_result = run_agentic_report_game(
            query=query,
            report_style=normalized_style,
            cluster_results=cluster_results,
            llm=clustering_tool.llm,
            retrieved_articles=retrieved_articles,
            progress=lambda message: notify("argument", message),
        )
        summaries = game_result.to_cluster_summaries()

        agentic_debug_path = artifacts_dir / f"agentic_{normalized_style}.json"
        agentic_debug_payload = {
            "query": query,
            "report_style": normalized_style,
            "agentic_version": "v2",
            **game_result.to_debug_dict(),
        }
        agentic_debug_path.write_text(
            json.dumps(agentic_debug_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Agentic 中间结果已保存: {agentic_debug_path}")


        article_save_info = save_articles_at_argument_phase(
            retrieved_articles,
            query=query,
            artifacts_dir=artifacts_dir,
            report_style=normalized_style,
            cluster_results=cluster_results,
            clustering_tool=clustering_tool,
            article_index=article_index_name,
        )

        evidence_stats = {
            "primary_evidence": "paragraph",
            "run_timestamp": run_timestamp,
            "artifacts_dir": str(artifacts_dir),
            "top_articles_dir": str(artifacts_dir),
            "top_articles_count": article_save_info.get("article_count", len(retrieved_articles)),
            "argument_paragraph_article_count": article_save_info.get("argument_paragraph_article_count", 0),
            "agentic_version": "v2",
            "agentic_roles": ["regional_expert", "political_expert", "economic_expert",
                              "security_expert", "social_culture_expert",
                              "challenger", "policy_reviewer", "fact_judge"]
        }
        argument_markdown_path = save_arguments_markdown_from_game_result(
            query=query,
            report_style=normalized_style,
            game_result=game_result,
            cluster_results=cluster_results,
            path=arguments_markdown_path,
            stats=evidence_stats,
        )
        if arguments_ready:
            arguments_ready(Path(argument_markdown_path).read_text(encoding="utf-8"))
        
        # 第四步：组织报告结构（直接使用 GameResult 生成的 clusters）
        clusters = game_result.to_report_clusters()
        print(f"  [5/6] 观点生成完成，共 {len(game_result.claims)} 个观点，{len(clusters)} 个聚类")

        # 第五步：Plan-Write Agent 写作（AutoSurvey 思路）
        notify("draft" if writing_mode == "lora" else "writing", "观点文档已完成，正在进入最终写作…")
        print("  [6/6] 启动 Plan-Write Agent 撰写报告…")
        # 优先使用 Agentic 社论规划，无则由 PlanWriteAgent 自行规划。
        editorial_plan = game_result.editorial_plan if game_result.editorial_plan.get("sections") else None
        agent_writer = PlanWriteAgent(
            llm=clustering_tool.llm,
            load_prompt_func=load_prompt,
            max_workers=4
        )
        try:
            agent_result = agent_writer.generate(
                query=query,
                report_style=normalized_style,
                clusters=clusters,
                editorial_plan=editorial_plan,
                game_result=game_result,
                artifacts_dir=artifacts_dir,
                progress=notify,
                writing_mode=writing_mode,
            )
            report_summary = agent_result.get("final_text", "")
            if not report_summary.strip():
                raise RuntimeError("写作模型没有返回正文")
            writing_meta = {k: v for k, v in agent_result.items() if k not in {"final_text", "title"}}
        except Exception as e:
            print(f"生成报告摘要时出错: {e}")
            raise RuntimeError(f"最终写作失败（观点文档已保留）：{e}") from e
        
        # 构建完整报告
        report = {
            'title': agent_result.get("title") or f"关于\"{query}\"的早报段落论点分析报告",
            'generated_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'summary': report_summary,
            'query': query,
            'report_style': normalized_style,
            'clusters': clusters,
            'writing_meta': writing_meta,
            'stats': {
                'total_paragraphs': len(paragraphs),
                'total_tweets': len(paragraphs),
                'cluster_count': cluster_results["n_clusters"],
                'noise_count': cluster_results["n_noise"],
                'paragraph_index': paragraph_index,
                'article_index': article_index_name,
                'primary_evidence': 'paragraph',
                'run_timestamp': run_timestamp,
                'artifacts_dir': str(artifacts_dir),
                'top_articles_dir': str(artifacts_dir),
                'top_articles_count': article_save_info.get("article_count", len(retrieved_articles)),
                'argument_paragraph_article_count': article_save_info.get("argument_paragraph_article_count", 0),
                'argument_markdown_path': str(argument_markdown_path),
                'writer': agent_result.get('writer', 'legacy_plan_write'),
                'writing_mode': writing_mode,
                'draft_mode': agent_result.get('draft_mode'),
                'quality': agent_result.get('quality', {}),
                'controller_input_path': str(artifacts_dir / 'controller_input.json') if agent_result.get('structured_draft') else None,
            }
        }
        
        # 如果指定了输出路径，保存报告
        if output_path:
            output_path_obj = Path(output_path)
            
            # 判断是目录还是文件路径
            # 如果路径存在且是目录，或者是目录路径（没有扩展名且不存在），则在目录下生成文件
            if (output_path_obj.exists() and output_path_obj.is_dir()) or \
               (not output_path_obj.suffix and not output_path_obj.exists()):
                # 如果是目录，在目录下生成文件
                output_dir = output_path_obj
                output_dir.mkdir(parents=True, exist_ok=True)
                
                # 根据报告风格生成文件名
                # 文件名格式：
                # - 公文: 关于{query}的公文报告_tweets分析_YYYYMMDD_HHMMSS.md
                # - 社论: 关于{query}的社论报告_tweets分析_YYYYMMDD_HHMMSS.md
                # 清理query中的特殊字符，用于文件名（保留中文、英文、数字、下划线、连字符）
                safe_query = re.sub(r'[^\w\s-]', '', query).strip()[:50]
                safe_query = re.sub(r'[\s]+', '_', safe_query)  # 将空格替换为下划线
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                report_label_map = {
                    "gongwen": "公文报告",
                    "shelun": "社论报告"
                }
                report_label = report_label_map.get(normalized_style, "社论报告")
                filename = f"关于{safe_query}的{report_label}_早报段落分析_{timestamp}.md"
                output_file = output_dir / filename
            else:
                # 如果是文件路径，直接使用
                output_file = output_path_obj
                if output_file.suffix != '.md':
                    output_file = output_file.with_suffix('.md')
                output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # 生成并保存 Markdown 格式的报告
            markdown_content = generate_markdown_report(report)
            with output_file.open('w', encoding='utf-8') as f:
                f.write(markdown_content)
            print(f"报告已保存到: {output_file}")

            # 单跑量化报告：过程 + 终稿指标，落盘到同次 artifacts 目录
            try:
                metrics_payload, metric_paths = build_and_save_run_metrics(
                    artifacts_dir,
                    game_result,
                    query=query,
                    report_text=markdown_content,
                    report_path=str(output_file),
                    embedder=getattr(clustering_tool, "model", None),
                )
                report["stats"]["metrics_json_path"] = str(metric_paths["json"])
                report["stats"]["metrics_md_path"] = str(metric_paths["md"])
                print(f"量化报告已保存: {metric_paths['md']}")
            except Exception as metrics_err:
                metrics_payload = None
                print(f"量化报告生成失败（不影响主流程）: {metrics_err}")

            if evaluate:
                # 终稿 LLM 四维评测（无人审阅时的主质量信号）
                try:
                    _, judge_paths = build_and_save_llm_judge(
                        artifacts_dir,
                        clustering_tool.llm,
                        query=query,
                        report_text=markdown_content,
                        game_result=game_result,
                        metrics=metrics_payload,
                        report_path=str(output_file),
                    )
                    report["stats"]["llm_judge_json_path"] = str(judge_paths["json"])
                    report["stats"]["llm_judge_md_path"] = str(judge_paths["md"])
                    print(f"LLM 四维评测已保存: {judge_paths['md']}")
                except Exception as judge_err:
                    print(f"LLM 四维评测失败（不影响主流程）: {judge_err}")
        else:
            # 无终稿落盘时仍输出过程指标
            try:
                _, metric_paths = build_and_save_run_metrics(
                    artifacts_dir,
                    game_result,
                    query=query,
                    embedder=getattr(clustering_tool, "model", None),
                )
                report["stats"]["metrics_json_path"] = str(metric_paths["json"])
                report["stats"]["metrics_md_path"] = str(metric_paths["md"])
                print(f"量化报告已保存: {metric_paths['md']}")
            except Exception as metrics_err:
                print(f"量化报告生成失败（不影响主流程）: {metrics_err}")
        
        return {
            "success": True,
            "report": report
        }
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"报告生成错误: {e}")
        print(error_trace)
        return {
            "success": False,
            "message": f"报告生成失败: {str(e)}",
            "traceback": error_trace
        }


def main():
    parser = argparse.ArgumentParser(
        description="早报段落聚类和报告生成工具"
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="查询关键词"
    )
    parser.add_argument(
        "--size",
        type=int,
        default=200,
        help="搜索返回的段落数量 (默认: 200)"
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.2,
        help="DBSCAN的eps参数 (默认: 0.2)"
    )
    parser.add_argument(
        "--min_samples",
        type=int,
        default=3,
        help="DBSCAN的min_samples参数 (默认: 3)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Elasticsearch主机 (默认: localhost)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9201,
        help="Elasticsearch端口 (默认: 9201)"
    )
    parser.add_argument(
        "--index_name",
        type=str,
        default=DEFAULT_PARAGRAPH_INDEX,
        help=f"Elasticsearch 段落索引名 (默认: {DEFAULT_PARAGRAPH_INDEX})"
    )
    parser.add_argument(
        "--article_index",
        type=str,
        default=DEFAULT_ARTICLE_INDEX,
        help=f"Elasticsearch 文章索引名 (默认: {DEFAULT_ARTICLE_INDEX})"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="向量模型路径"
    )
    parser.add_argument(
        "--llm_api_key",
        type=str,
        default=None,
        help="大语言模型API密钥"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出报告Markdown文件路径 (可选，会自动添加.md扩展名)"
    )
    parser.add_argument(
        "--report_style",
        type=str,
        default="shelun",
        choices=["shelun", "gongwen"],
        help='报告风格: "shelun"(社论) 或 "gongwen"(公文)，默认: shelun'
    )
    
    parser.add_argument("--writing_mode", choices=["lora", "api"], default=None,
                        help="最终写作：lora=文风控制器，api=原 Plan–Write；默认社论lora、公文api")
    args = parser.parse_args()
    
    # 创建聚类工具
    print("初始化早报段落聚类工具...")
    clustering_tool = TweetClustering(
        es_host=args.host,
        es_port=args.port,
        model_path=args.model_path,
        llm_api_key=args.llm_api_key,
        paragraph_index=args.index_name,
        article_index=args.article_index,
    )

    result = generate_report(
        clustering_tool=clustering_tool,
        query=args.query,
        size=args.size,
        eps=args.eps,
        min_samples=args.min_samples,
        output_path=args.output,
        report_style=args.report_style,
        index_name=args.index_name,
        article_index=args.article_index,
        writing_mode=args.writing_mode,
    )
    
    if result["success"]:
        print("\n" + "="*50)
        print("报告生成成功！")
        print("="*50)
        print(f"标题: {result['report']['title']}")
        print(f"生成时间: {result['report']['generated_date']}")
        print(f"查询关键词: {result['report']['query']}")
        print(f"统计信息:")
        print(f"  - 总段落数: {result['report']['stats'].get('total_paragraphs', result['report']['stats'].get('total_tweets'))}")
        print(f"  - 段落索引: {result['report']['stats'].get('paragraph_index', args.index_name)}")
        print(f"  - 相关文章目录: {result['report']['stats'].get('top_articles_dir')}")
        print(f"  - 观点证据文档: {result['report']['stats'].get('argument_markdown_path')}")
        print(f"  - 聚类数: {result['report']['stats']['cluster_count']}")
        print(f"  - 噪声点数: {result['report']['stats']['noise_count']}")
        print(f"  - 聚类数: {len(result['report']['clusters'])}")
        print("\n报告摘要:")
        print(result['report']['summary'])
        print("\n" + "="*50)
    else:
        print("\n报告生成失败:")
        print(result.get("message", "未知错误"))
        if "traceback" in result:
            print("\n错误详情:")
            print(result["traceback"])


if __name__ == "__main__":
    main()

