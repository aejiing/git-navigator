# Git 네비게이터 에이전트

질문을 분류하고, 맡은 담당이 자료를 찾아 출처와 함께 답해요. 아직 사이트에는 연결하지 않았고, 내 컴퓨터에서만 돌아가요.

```
질문 → 분류기 → 개념 담당 ─┐
             → 길 안내 담당 ─┼→ 안전 검사 → 답 + 출처
             → 에러 담당 ──┘
             → 인사·거절 ────────────→ 정해진 문장
```

## 읽는 순서
| 순서 | 파일 | 하는 일 | 수업 내용 |
|---|---|---|---|
| 1 | `docs.py`, `git_docs.json` | 사이트 내용과 공식 문서 정리를 자료 조각으로 나누기 | chunk |
| 2 | `search.py` | 단어(BM25) + 뜻(벡터)을 등수로 합치기(RRF) | 하이브리드 검색 |
| 3 | `agents.py` | 담당 3개: 도구, 범위, 규칙, 상한 | 실습 1, 2 |
| 4 | `safety.py` | 위험한 명령어를 지어냈는지, 경고가 있는지 코드로 검사 | |
| 5 | `graph.py` | 분류기와 담당을 그래프로 잇기 | 실습 4 (`Command`) |
| 6 | `main.py` | 터미널에서 물어보기 | |

## 처음 한 번 (Windows PowerShell)
```powershell
cd agent
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```
그다음 `.env`를 열어 `OPENAI_API_KEY=` 뒤에 키를 넣어요. `.env`는 커밋되지 않아요.

## 써 보기
```powershell
.venv\Scripts\python main.py "push했더니 rejected가 떠요"
.venv\Scripts\python main.py --search fix "rejected"
.venv\Scripts\python main.py --routes
.venv\Scripts\python eval_search.py
.venv\Scripts\python -m pytest -q
```
- `main.py "질문"`: 모델을 최대 4번 불러요 (분류 1번 + 담당 최대 3번).
- `--routes`: 분류 시험 30개. 모델을 30번 불러요.
- `eval_search.py`: 자료 찾기 시험. 임베딩만 불러요. 사이트 문제지 `eval/retrieval/questions.json`은 PR 18에 있고, 없으면 공식 문서 시험만 해요. `--bm25`를 붙이면 키 없이 돼요.
- `pytest`: AI를 부르지 않아요.

## 자료 두 가지
- **사이트 자료** (`src/data/*.json`): 검색할 때마다 3개
- **공식 문서 자료** (`git_docs.json`, 32개): 사이트에 없는 주제를 [Git 공식 문서](https://git-scm.com/docs)에서 골라 쉬운 말로 정리한 것. 2개를 더해요. 길 안내와 에러 담당은 서로의 자료도 2개 더 봐요. 따로 뽑아서 사이트 자료를 밀어내지 않아요.

공식 문서 자료를 더할 때: 원문을 읽고 `git_docs.json`에 한 조각을 넣고(`page`는 원문 주소 끝부분), 지우는 명령어가 있으면 `dangerNote`를 쓰고, `git_questions.json`에 질문을 하나 넣은 뒤 `pytest`를 돌려요.
