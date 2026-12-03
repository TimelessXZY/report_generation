#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
早报段落聚类和报告生成脚本
基于 zaobao_paragraphs_new 索引，实现段落检索、聚类和报告生成
"""

from modules.runtime_secrets import get_api_key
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
from modules.plan_write_agent import PlanWriteAgent
from modules.argument_review import (
    ArgumentAnalyzer,
    ArgumentFormatter,
    ExpertReviewSession,
    ReviewSessionStore,
)
from modules.argument_review.workflow import run_argument_review_phase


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
            model_path = "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116"
        
        self.model_path = model_path
        self.model = None
        
        # 初始化大语言模型API
        if not llm_api_key:
            llm_api_key = get_api_key("legacy")
        
        self.llm = APIModel(
            model="Qwen/Qwen2.5-72B-Instruct",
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
        """在段落索引中做语义检索。"""
        index_name = index_name or self.paragraph_index
        self.load_model()

        query_vector = self.model.encode(query).tolist()
        search_query = {
            "size": size,
            "query": {
                "script_score": {
                    "query": {"match_all": {}},
                    "script": {
                        "source": "cosineSimilarity(params.query_vector, 'text_vector') + 1.0",
                        "params": {"query_vector": query_vector},
                    },
                }
            },
            "_source": ["id", "text_str", "article_id", "regions", "elements", "china_related"],
        }

        print(f"搜索相关段落，索引={index_name}，查询: '{query}'")

        try:
            response = self.es.search(index=index_name, body=search_query)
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
        """使用 DBSCAN 对段落进行聚类。"""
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

        representative_samples = {}
        for cluster_id, items in clusters.items():
            if cluster_id == "noise" or len(items) <= 1:
                continue
            representative_samples[cluster_id] = self._select_representative_samples(items)

        return {
            "n_clusters": n_clusters,
            "n_noise": list(labels).count(-1),
            "clusters": clusters,
            "representative_samples": representative_samples,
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
        使用大模型总结每个聚类的主要论点（兼容旧接口）。

        内部委托 modules.argument_review.ArgumentAnalyzer。
        """
        analyzer = ArgumentAnalyzer(
            llm=self.llm,
            load_prompt_func=load_prompt,
        )
        session = analyzer.build_review_session(
            query="",
            report_style="shelun",
            cluster_results=cluster_results,
            prompt_template=prompt_template,
        )
        return analyzer.summaries_dict(session)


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
    if stats.get("paragraph_index"):
        md_lines.append(f"- 段落索引: {stats['paragraph_index']}")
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
        
        theme = cluster.get("theme", "")
        if theme:
            md_lines.append(f"**共同主题**: {theme}")
            md_lines.append("")
        expert_note = cluster.get("expert_cluster_note", "")
        if expert_note:
            md_lines.append(f"**专家聚类意见**: {expert_note}")
            md_lines.append("")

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


def generate_report_from_review(
    clustering_tool: TweetClustering,
    review_session_path: str,
    query: Optional[str] = None,
    output_path: Optional[str] = None,
    report_style: Optional[str] = None,
    interactive: bool = False,
) -> Dict[str, Any]:
    """
    从已保存的专家审阅会话继续生成报告（跳过检索与聚类）。
    """
    store = ReviewSessionStore()
    session = store.load(Path(review_session_path))
    if query:
        session.query = query
    if report_style:
        session.report_style = report_style.strip().lower()

    normalized_style = session.report_style
    if normalized_style not in {"shelun", "gongwen"}:
        return {"success": False, "message": f"不支持的报告风格: {session.report_style}"}

    if interactive:
        session = ExpertReviewSession(session, store=store).run(interactive=True)

    clusters = ArgumentFormatter.to_report_clusters(session)
    return _finalize_report(
        clustering_tool=clustering_tool,
        query=session.query,
        clusters=clusters,
        report_style=normalized_style,
        output_path=output_path,
        review_session=session,
        stats=session.stats,
    )


def _finalize_report(
    clustering_tool: TweetClustering,
    query: str,
    clusters: List[Dict[str, Any]],
    report_style: str,
    output_path: Optional[str],
    review_session: Optional[Any] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """基于已审阅的 clusters 完成 Plan-Write 与报告输出。"""
    agent_writer = PlanWriteAgent(
        llm=clustering_tool.llm,
        load_prompt_func=load_prompt,
        max_workers=4,
    )
    try:
        agent_result = agent_writer.generate(
            query=query,
            report_style=report_style,
            clusters=clusters,
        )
        report_summary = agent_result.get("final_text", "") or "无法生成风格化报告正文，但已完成论点聚类分析。"
        writing_meta = {
            "plan": agent_result.get("plan", {}),
            "section_drafts": agent_result.get("section_drafts", []),
            "quality": agent_result.get("quality", {}),
        }
    except Exception as e:
        print(f"生成报告摘要时出错: {e}")
        report_summary = "无法生成风格化报告正文，但已完成论点聚类分析。"
        writing_meta = {"plan": {}, "section_drafts": [], "quality": {}}

    review_meta = None
    if review_session is not None:
        review_meta = {
            "approved": review_session.approved,
            "expert_name": review_session.expert_name,
            "updated_at": review_session.updated_at,
            "clusters_review": [c.to_dict() for c in review_session.clusters],
        }

    report = {
        "title": f"关于\"{query}\"的早报段落论点分析报告",
        "generated_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": report_summary,
        "query": query,
        "report_style": report_style,
        "clusters": clusters,
        "writing_meta": writing_meta,
        "review_meta": review_meta,
        "stats": stats or {},
    }

    if output_path:
        _save_markdown_report(report, output_path, query, report_style)

    return {"success": True, "report": report}


def _save_markdown_report(
    report: Dict[str, Any],
    output_path: str,
    query: str,
    report_style: str,
) -> None:
    """保存 Markdown 报告到指定路径。"""
    output_path_obj = Path(output_path)
    normalized_style = report_style.strip().lower()
    fallback_dir = Path(__file__).resolve().parent / "reports"

    def _resolve_output_file(base_path: Path) -> Path:
        if (base_path.exists() and base_path.is_dir()) or \
           (not base_path.suffix and not base_path.exists()):
            output_dir = base_path
            output_dir.mkdir(parents=True, exist_ok=True)
            safe_query = re.sub(r"[^\w\s-]", "", query).strip()[:50]
            safe_query = re.sub(r"[\s]+", "_", safe_query)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_label_map = {"gongwen": "公文报告", "shelun": "社论报告"}
            report_label = report_label_map.get(normalized_style, "社论报告")
            filename = f"关于{safe_query}的{report_label}_早报段落分析_{timestamp}.md"
            return output_dir / filename

        output_file = base_path
        if output_file.suffix != ".md":
            output_file = output_file.with_suffix(".md")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        return output_file

    try:
        output_file = _resolve_output_file(output_path_obj)
    except PermissionError:
        print(
            f"输出路径无写权限: {output_path_obj}，"
            f"将回退到项目目录: {fallback_dir}"
        )
        fallback_dir.mkdir(parents=True, exist_ok=True)
        output_file = _resolve_output_file(fallback_dir)

    markdown_content = generate_markdown_report(report)
    with output_file.open("w", encoding="utf-8") as f:
        f.write(markdown_content)
    print(f"报告已保存到: {output_file}")


def generate_report(clustering_tool: TweetClustering, query: str,
                   size: int = 200, eps: float = 0.2,
                   min_samples: int = 3, output_path: Optional[str] = None,
                   report_style: str = "shelun",
                   interactive: bool = False,
                   review_only: bool = False,
                   review_session_path: Optional[str] = None,
                   index_name: Optional[str] = None,
                   article_index: Optional[str] = None) -> Dict[str, Any]:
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
        interactive: 是否在论点生成后进入专家交互审阅（工作流可暂停于此）
        review_only: 仅完成检索、聚类、论点审阅并保存会话，不生成最终报告
        review_session_path: 加载已有审阅会话 JSON，跳过 LLM 论点生成
        index_name: 段落 ES 索引名
        article_index: 文章 ES 索引名

    Returns:
        完整的报告字典；review_only 时返回 review_session_path
    """
    paragraph_index = index_name or clustering_tool.paragraph_index
    article_index_name = article_index or clustering_tool.article_index
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    artifacts_dir = build_review_artifacts_dir(query, run_timestamp)
    if review_session_path and review_only:
        store = ReviewSessionStore()
        session = store.load(Path(review_session_path))
        if interactive:
            session = ExpertReviewSession(session, store=store).run(interactive=True)
        path = store.save(session)
        clusters = ArgumentFormatter.to_report_clusters(session)
        return {
            "success": True,
            "review_only": True,
            "review_session_path": str(path),
            "review_session": session.to_dict(),
            "clusters": clusters,
        }

    if review_session_path and not review_only:
        return generate_report_from_review(
            clustering_tool=clustering_tool,
            review_session_path=review_session_path,
            query=query,
            output_path=output_path,
            report_style=report_style,
            interactive=interactive,
        )

    try:
        print(f"搜索关键词: '{query}', 索引={paragraph_index}, 获取{size}个段落")
        rewrite_state = rewrite_query(query=query, llm=clustering_tool.llm, report_type=report_style)
        rewritten_queries = rewrite_state.get("rewritten_queries", [query])
        print(f"查询词改写完成，共 {len(rewritten_queries)} 个检索词")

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

        print(f"对{len(paragraphs)}个段落进行聚类分析 (eps={eps}, min_samples={min_samples})")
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
        article_save_info = save_articles_at_argument_phase(
            retrieved_articles,
            query=query,
            artifacts_dir=artifacts_dir,
            report_style=normalized_style,
            cluster_results=cluster_results,
            clustering_tool=clustering_tool,
            article_index=article_index_name,
        )

        stats = {
            "total_paragraphs": len(paragraphs),
            "total_tweets": len(paragraphs),
            "cluster_count": cluster_results["n_clusters"],
            "noise_count": cluster_results["n_noise"],
            "paragraph_index": paragraph_index,
            "article_index": article_index_name,
            "primary_evidence": "paragraph",
            "run_timestamp": run_timestamp,
            "artifacts_dir": str(artifacts_dir),
            "top_articles_dir": str(artifacts_dir),
            "top_articles_count": article_save_info.get("article_count", len(retrieved_articles)),
            "argument_paragraph_article_count": article_save_info.get("argument_paragraph_article_count", 0),
            "argument_markdown_path": str(arguments_markdown_path),
        }

        # 第三步：论点生成 + 专家交互审阅（工作流可停留于此）
        print("生成聚类论点总结并进行专家审阅准备...")
        review_session, clusters, saved_path = run_argument_review_phase(
            llm=clustering_tool.llm,
            load_prompt_func=load_prompt,
            query=query,
            report_style=normalized_style,
            cluster_results=cluster_results,
            interactive=True,
            review_session_path=review_session_path,
            stats=stats,
            arguments_markdown_path=arguments_markdown_path,
        )

        if review_only:
            store = ReviewSessionStore()
            path = saved_path or store.save(review_session)
            print(f"\n[review_only] 工作流已停在专家审阅阶段。会话文件: {path}")
            print("后续可使用 --load-review 继续生成完整报告。")
            return {
                "success": True,
                "review_only": True,
                "review_session_path": str(path),
                "review_session": review_session.to_dict(),
                "clusters": clusters,
            }

        if not review_session.approved and interactive:
            return {
                "success": False,
                "message": "专家审阅未完成确认，未生成最终报告。请使用 continue 或 --load-review 继续。",
                "review_session_path": str(saved_path) if saved_path else None,
            }

        return _finalize_report(
            clustering_tool=clustering_tool,
            query=query,
            clusters=clusters,
            report_style=normalized_style,
            output_path=output_path,
            review_session=review_session,
            stats=stats,
        )
        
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
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="启用专家交互审阅：展示论点与证据，支持编辑后再生成报告"
    )
    parser.add_argument(
        "--review-only",
        action="store_true",
        help="仅完成检索、聚类、论点生成与专家审阅，保存会话后不生成最终报告"
    )
    parser.add_argument(
        "--load-review",
        type=str,
        default=None,
        help="从已保存的审阅会话 JSON 继续生成报告（跳过检索与聚类）"
    )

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
    
    if args.load_review:
        result = generate_report_from_review(
            clustering_tool=clustering_tool,
            review_session_path=args.load_review,
            query=args.query,
            output_path=args.output,
            report_style=args.report_style,
            interactive=args.interactive,
        )
    else:
        result = generate_report(
            clustering_tool=clustering_tool,
            query=args.query,
            size=args.size,
            eps=args.eps,
            min_samples=args.min_samples,
            output_path=args.output,
            report_style=args.report_style,
            interactive=args.interactive,
            review_only=args.review_only,
            review_session_path=args.load_review,
            index_name=args.index_name,
            article_index=args.article_index,
        )

    if result["success"] and result.get("review_only"):
        print("\n" + "=" * 50)
        print("论点审阅阶段完成（未生成最终报告）")
        print("=" * 50)
        print(f"审阅会话: {result.get('review_session_path')}")
        print("使用以下命令继续生成报告:")
        print(
            f"  python tweet_clustering_report.py --query \"{args.query}\" "
            f"--load-review \"{result.get('review_session_path')}\" "
            f"--report_style {args.report_style}"
            + (f' --output "{args.output}"' if args.output else "")
        )
    elif result["success"]:
        print("\n" + "="*50)
        print("报告生成成功！")
        print("="*50)
        print(f"标题: {result['report']['title']}")
        print(f"生成时间: {result['report']['generated_date']}")
        print(f"查询关键词: {result['report']['query']}")
        print(f"统计信息:")
        print(f"  - 总段落数: {result['report']['stats'].get('total_paragraphs', result['report']['stats'].get('total_tweets'))}")
        print(f"  - 段落索引: {result['report']['stats'].get('paragraph_index', args.index_name)}")
        if result['report']['stats'].get('top_articles_dir'):
            print(f"  - 相关文章目录: {result['report']['stats']['top_articles_dir']}")
        if result['report']['stats'].get('argument_markdown_path'):
            print(f"  - 观点证据文档: {result['report']['stats']['argument_markdown_path']}")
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

