"""자료 찾기 시험: 단어 검색, 뜻 검색, 하이브리드를 같은 문제지로 비교한다. 답을 만드는 AI는 부르지 않는다.

python eval_search.py            세 가지 비교 (질문을 벡터로 바꾸는 임베딩만 부름)
python eval_search.py --bm25     단어 검색만 (키 없이 됨)

문제지는 사이트 검색과 같은 eval/retrieval/questions.json. 범위 밖 질문은 분류기가 거르므로 뺀다.
"담당 자료에서"는 분류기가 담당을 항상 맞게 골랐다고 칠 때의 점수라서, 실제보다 높을 수 있다.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from langchain_core.embeddings import DeterministicFakeEmbedding

from docs import load_docs
from search import TOP_K, HybridSearch, rrf

KIND = {"길찾기": "howto", "에러": "fix", "비교": "concept", "용어": "concept"}  # 문제 종류 → 맡을 담당
QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "retrieval" / "questions.json"


def is_hit(expected: list[str], found: list[str]) -> bool:
    """'first-push'처럼 길찾기 이름만 쓰면 그 길찾기의 어느 단계든 맞다. '#단계!번호'는 그 단계의 에러 조각이다."""
    bases = [f.split("!")[0] for f in found]
    return any(b == e or b.startswith(f"{e}#") for e in expected for b in bases)


def score(items: list[dict], find, by_role: bool) -> dict[str, list[int]]:
    table: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for item in items:
        ok = is_hit(item["expect"], find(item["question"], KIND[item["category"]] if by_role else None)[:TOP_K])
        for name in (item["category"], "전체"):
            table[name][0] += ok
            table[name][1] += 1
    return table


def main() -> None:
    if not QUESTIONS.exists():
        sys.exit("문제지 eval/retrieval/questions.json이 없어요. PR 18이 main에 머지되면 생겨요.")
    items = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["expect"]]
    if "--bm25" in sys.argv:
        hybrid = HybridSearch(load_docs(), DeterministicFakeEmbedding(size=2), "none")
        methods = {"단어(BM25)": hybrid.bm25_search}
    else:
        from main import load_env, make_search
        load_env()
        hybrid = make_search()
        # 질문 벡터를 한 번에 만들어 둔다 (질문마다 부르면 느리다)
        vectors = dict(zip([q["question"] for q in items], hybrid.embeddings.embed_documents([q["question"] for q in items])))
        by_vector = lambda q, kind: hybrid.rank_vector(np.array(vectors[q], dtype=np.float32), kind)
        methods = {"단어(BM25)": hybrid.bm25_search, "뜻(벡터)": by_vector,
                   "하이브리드": lambda q, kind: rrf([hybrid.bm25_search(q, kind), by_vector(q, kind)])}
    for title, by_role in [("전체 자료에서 찾기", False), ("담당 자료에서 찾기", True)]:
        results = {name: score(items, find, by_role) for name, find in methods.items()}
        print(f"\n## {title}\n| 종류 | " + " | ".join(results) + " |\n|---|" + "---|" * len(results))
        for category in (*KIND, "전체"):
            cells = [f"{100 * r[category][0] / r[category][1]:.0f}% ({r[category][0]}/{r[category][1]})" for r in results.values()]
            print(f"| {category} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
