# 따릉이 대여·반납 플래너

한성대·한성대입구역·혜화 주변 따릉이 대여소의 이용 기록(2026년 5~6월)과 따릉이 요금 규정을 바탕으로,
대여·반납 대여소와 이용권을 추천하는 AI 에이전트입니다. (2026 인공지능 개론 기말 프로젝트)

- 문제 유형: 모니터링(대여소 바닥·만차 위험) + 분석(시간대별 흐름, 구간 이동시간) + 추천
- LLM: Gemini API (`google-genai` 공식 라이브러리). 에이전트 반복과 하네스는 `agent.py`에 직접 구현 (에이전트 프레임워크 미사용)

## 구조
| 파일 | 내용 |
|---|---|
| `app.py` | Streamlit 화면 (목표 입력, 단계 기록, 답·근거, 차트, 실행 기록) |
| `agent.py` | 생각→행동→관찰 반복, 허용 도구표, 단계 한도 8, 오류 처리, 실행 기록 |
| `tools/rag.py` | `search_docs`: PDF 청크 + 글자 n-gram TF-IDF 검색, 문서 이름·쪽 표시 |
| `tools/analysis.py` | `find_stations`, `station_flow`, `trip_estimate` (Pandas·NumPy) |
| `tools/chart.py` | `draw_chart` |
| `tests/` | 도구·RAG·하네스 테스트 (`python -m pytest -q`) |
| `scripts/preprocess_rentals.py` | 원본 대여이력 CSV를 생활권만 남기도록 줄이는 스크립트 |

## 실행
```
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # 키 입력
streamlit run app.py
```

## 데이터와 문서 출처
- 서울 열린데이터광장「서울시 공공자전거 대여이력 정보」(OA-15182), 2026년 5~6월, 이용허락범위 제한 없음. 대여·반납 대여소 이름에 한성대·혜화·돈암·성북구청·성신여대가 들어간 기록만 남김
- 서울 열린데이터광장「서울시 공공자전거 대여소 정보」(2026년 6월 기준), 이용허락범위 제한 없음
- 서울시 교통분야 누리집「서울시 공공자전거 '따릉이'」(https://news.seoul.go.kr/traffic/archives/33719, 2026-03-10 수정), 공공누리 제4유형(출처표시·상업적 이용금지·변경금지). 원문 그대로 PDF로 저장
- 「서울특별시 자전거이용 활성화에 관한 조례」(서울특별시조례 제10176호, 2026-10-01 시행), 국가법령정보센터
