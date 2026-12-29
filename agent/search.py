"""2단계: 하이브리드 검색. 단어로 찾기(BM25) + 뜻으로 찾기(벡터) → 등수로 합치기(RRF)."""
import hashlib
import re
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from docs import Doc, synonyms

CACHE = Path(__file__).resolve().parent / ".cache"
N_CANDIDATES = 10  # 검색마다 뽑는 후보 수
TOP_K = 3          # 마지막에 남기는 수


# 어느 질문에나 나오는 말은 비교에서 뺀다. 안 빼면 "뭐예요"가 "commit"만큼 중요해진다
STOP = set("""해요 어요 아요 세요 돼요 나요 까요 했어 했더 더니 이랑 랑커 뭐예 예요 뭐가 어떻 떻게 게해 싶어 고싶 는데 했는 이거 거왜 안돼 어때
하는 하나 해야 부터 는법 오늘 요즘 어떤 으로 에서 에게 습니 니다 알려 려주 주세 무슨 가요 인가 이에 에요 git 깃""".split())


def tokenize(text: str) -> list[str]:
    """영어·숫자는 단어로, 한글은 두 글자씩 자른다. ("커밋했어요"와 "커밋"이 맞도록)"""
    text = text.lower().replace("깃허브", "github")
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]*", text)
    for run in re.findall(r"[가-힣]+", text):
        tokens += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    return [t for t in tokens if t not in STOP]


def rrf(rankings: list[list[str]], k: int = TOP_K, c: int = 60) -> list[str]:
    """점수는 버리고 등수만 본다. 두 순위표에서 모두 앞쪽이면 합친 뒤에도 앞에 온다."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            score[doc_id] = score.get(doc_id, 0) + 1 / (c + rank)
    return sorted(score, key=lambda d: -score[d])[:k]


class HybridSearch:
    def __init__(self, docs: list[Doc], embeddings: Embeddings, cache_name: str = "openai-small"):
        self.docs = {d.id: d for d in docs}
        self.ids = list(self.docs)
        self.kinds = np.array([d.kind for d in docs])
        texts = [f"{d.title}\n{d.text}" for d in docs]
        # 제목은 한 번 더 넣어서 본문보다 중요하게 본다
        self.bm25 = BM25Okapi([tokenize(d.title) + tokenize(t) for d, t in zip(docs, texts)])
        self.synonyms = synonyms()
        self.embeddings = embeddings
        self.vectors = self._embed_docs(texts, cache_name)

    def _embed_docs(self, texts: list[str], name: str) -> np.ndarray:
        # 자료가 그대로면 저장해 둔 벡터를 다시 쓴다 (실행할 때마다 돈이 들지 않게)
        key = hashlib.sha256("\0".join(texts).encode()).hexdigest()[:16]
        file = CACHE / f"{name}-{key}.npy"
        if file.exists():
            return np.load(file)
        vectors = np.array(self.embeddings.embed_documents(texts), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        CACHE.mkdir(exist_ok=True)
        np.save(file, vectors)
        return vectors

    def _top(self, scores: np.ndarray, kind: str | None) -> list[str]:
        order = np.argsort(-scores, kind="stable")
        return [self.ids[i] for i in order if kind in (None, self.kinds[i]) and scores[i] > 0][:N_CANDIDATES]

    def bm25_search(self, query: str, kind: str | None = None) -> list[str]:
        # 용어 사전으로 한글과 영어를 이어 준다: "커밋"으로 물어도 "commit" 자료를 찾게
        q = query.lower()
        extra = [f"{ko} {en}" for ko, en in self.synonyms if ko in q or en in q]
        return self._top(self.bm25.get_scores(tokenize(" ".join([query, *extra]))), kind)

    def vector_search(self, query: str, kind: str | None = None) -> list[str]:
        return self.rank_vector(np.array(self.embeddings.embed_query(query), dtype=np.float32), kind)

    def rank_vector(self, q: np.ndarray, kind: str | None = None) -> list[str]:
        return self._top(self.vectors @ (q / np.linalg.norm(q)), kind)  # 코사인 유사도

    def search(self, query: str, kind: str | None = None, k: int = TOP_K) -> list[Doc]:
        """담당(kind)의 자료 안에서만 찾는다. None이면 전체에서 찾는다."""
        found = rrf([self.bm25_search(query, kind), self.vector_search(query, kind)], k)
        return [self.docs[i] for i in found]
