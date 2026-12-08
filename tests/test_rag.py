"""문서 검색(RAG) 테스트. 원문에 있는 문구가 검색 결과 3개 안에 들어오는지 확인한다."""
import re

import pytest

from tools.rag import search_docs

CASES = [
    ("1시간권 초과 요금은 얼마인가요?", "60분초과시5분마다200원", 2),
    ("몇 시간 넘게 빌리면 도난으로 간주되나요?", "4시간초과시도난", 3),
    ("이용요금 감면 대상은 누구인가요?", "감면대상자는", 6),
    ("공공자전거를 파손하면 어떻게 되나요?", "손해배상", 6),
    ("횡단보도에서 자전거 타도 되나요?", "횡단보도", 3),
    ("2시간권 대여 시간은?", "120분", None),
    ("청소년도 할인되나요?", "청소년", None),
]


def squash(t):
    return re.sub(r"\s+", "", t)


@pytest.mark.parametrize("q,phrase,page", CASES)
def test_answer_text_is_retrieved(q, phrase, page):
    r = search_docs(q)
    hits = [x for x in r["results"] if phrase in squash(x["text"])]
    assert hits, f"'{phrase}'가 검색 결과에 없음"
    if page:
        assert any(x["page"] == page for x in hits)
    assert all(x["doc"] and x["page"] >= 1 for x in r["results"])


@pytest.mark.parametrize("q", ["오늘 날씨 어때?", "파이썬 리스트 정렬 방법"])
def test_unrelated_question_returns_nothing(q):
    r = search_docs(q)
    assert r["results"] == [] and "찾을 수 없습니다" in r["message"]


@pytest.mark.parametrize("q,k", [("", 3), ("a", 3), ("x" * 300, 3), ("요금", 0), ("요금", 9), ("요금", "많이")])
def test_bad_input(q, k):
    assert "error" in search_docs(q, k)
