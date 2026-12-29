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
TOP_K = 3          # 마지막에 남기는 사이트 자료 수
TOP_K_GIT = 2      # 거기에 더하는 공식 문서 자료 수. 따로 뽑아야 사이트 자료를 밀어내지 않는다
# "커밋이 사라졌어요"처럼 에러인지 할 일인지 애매한 질문은 분류가 바뀔 수 있다. 그래도 답하도록 옆 담당의 자료를 조금 더한다
NEIGHBOR = {"fix": "howto", "howto": "fix"}
TOP_K_NEIGHBOR = 1  # 사이트 자료 1개 + 공식 문서 1개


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
        self.kinds = [d.kind for d in docs]
        texts = [f"{d.title}\n{d.text}" for d in docs]
        # 제목은 한 번 더 넣어서 본문보다 중요하게 본다
        words = [tokenize(d.title) + tokenize(t) for d, t in zip(docs, texts)]
        # 드문 단어일수록 점수가 높은데, 공식 문서를 섞으면 그 드문 정도가 바뀐다. 그래서 단어 색인을 따로 만든다
        self.official = np.array([d.id.startswith("git:") for d in docs])
        self.bm25 = {o: BM25Okapi([w for w, same in zip(words, self.official == o) if same]) for o in (False, True)}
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

    def _top(self, scores: np.ndarray, kind: str | None, official: bool) -> list[str]:
        order = np.argsort(-scores, kind="stable")
        return [self.ids[i] for i in order if kind in (None, self.kinds[i]) and scores[i] > 0
                and self.official[i] == official][:N_CANDIDATES]

    def bm25_search(self, query: str, kind: str | None = None, official: bool = False) -> list[str]:
        """official=False는 사이트 자료, True는 공식 문서 자료에서 찾는다."""
        # 용어 사전으로 한글과 영어를 이어 준다: "커밋"으로 물어도 "commit" 자료를 찾게
        q = query.lower()
        extra = [f"{ko} {en}" for ko, en in self.synonyms if ko in q or en in q]
        scores = np.zeros(len(self.ids))
        scores[self.official == official] = self.bm25[official].get_scores(tokenize(" ".join([query, *extra])))
        return self._top(scores, kind, official)

    def vector_search(self, query: str, kind: str | None = None, official: bool = False) -> list[str]:
        return self.rank_vector(self.embed(query), kind, official)

    def embed(self, query: str) -> np.ndarray:
        return np.array(self.embeddings.embed_query(query), dtype=np.float32)

    def rank_vector(self, q: np.ndarray, kind: str | None = None, official: bool = False) -> list[str]:
        return self._top(self.vectors @ (q / np.linalg.norm(q)), kind, official)  # 코사인 유사도

    def search(self, query: str, kind: str | None = None) -> list[Doc]:
        """사이트 자료 3개 + 공식 문서 자료 2개 + 옆 담당의 자료 2개. kind가 None이면 전체에서 찾는다."""
        q = self.embed(query)  # 여러 번 찾아도 임베딩은 한 번만 부른다
        plan = [(kind, False, TOP_K), (kind, True, TOP_K_GIT)]
        if kind in NEIGHBOR:
            plan += [(NEIGHBOR[kind], False, TOP_K_NEIGHBOR), (NEIGHBOR[kind], True, TOP_K_NEIGHBOR)]
        found = [i for where, official, k in plan
                 for i in rrf([self.bm25_search(query, where, official), self.rank_vector(q, where, official)], k)]
        return [self.docs[i] for i in found]
