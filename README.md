# 알약 사진 식별 (알약 정보 챗봇 이미지 파트)

알약, 은박 포장, 상자 사진을 올리면 일반의약품 2,744종 중에서 후보 3개를 찾아 주는 코드입니다.

TAVE 18기 스터디에서 2인 팀으로 만든 "알약 정보 챗봇" 중 제가 맡은 이미지 파트만 모았습니다. 복용법과 주의사항을 답하는 텍스트 RAG(`rag.py`)와 최종 화면은 [팀 레포](https://github.com/gaeun-k/DRAG/tree/main/week6-integration/team1)에 있습니다.

| 구분 | 내용 |
| --- | --- |
| 기간 | 2026년 10월 |
| 내 역할 | 낱알식별 데이터 수집, 이미지 인덱스, 사진 식별 파이프라인, 정확도 개선, Gradio 앱의 처리 함수와 RAG 연결 |
| 팀원 역할 | 텍스트 RAG, 마스터 테이블(식약처 데이터 2종 결합) |
| 기술 | Python, SigLIP2, FAISS, Gemini API, Qwen2.5-VL, rapidfuzz, OpenCV, Gradio |

## 동작 방식

```mermaid
flowchart LR
    A[사진] --> B[Gemini<br/>제품명, 각인, 색, 모양을 JSON으로 추출]
    A --> C[SigLIP2 + FAISS<br/>비슷한 DB 사진 검색]
    B --> D[점수 결합]
    C --> D
    D --> E[후보 3개]
    E --> F[사용자가 실물과 비교해 선택]
```

- 점수: 각인 0.6 + 이미지 유사도 0.2 + 색과 모양 0.2, 제품명이 맞으면 보너스
- Gemini 호출이 실패하면 이미지 유사도만으로 후보를 냅니다.

## 결과

직접 찍은 실물 사진 33장(약 11종, 낱알이 보이는 앞면, 은박 뒷면, 상자)으로 평가했습니다.

| 방식 | Top-1 | Top-3 |
| --- | --- | --- |
| SigLIP2만 | 15.2% | 15.2% |
| Gemini만 | 60.6% | 66.7% |
| Qwen2.5-VL-3B + SigLIP2 결합 | 27.3% | 30.3% |
| Gemini + SigLIP2 결합 | 63.6% | 63.6% |
| 가중치 조정 후 | 66.7% | 66.7% |
| 색과 모양 컬럼 인식 등을 고친 뒤 (개선 비교 기준) | 69.7% (23장) | 69.7% |
| 최종 (자모 비교 + 각인 규칙 변경) | 78.8% (26장) | 81.8% |

개선 전후 비교는 [eval/results.csv](eval/results.csv)와 [06_improve.ipynb](notebooks/06_improve.ipynb)에 있습니다.

## 문제 해결

### 1. 이미지 유사도만으로는 거의 못 맞힘

DB 사진은 배경이 깨끗한 낱알 사진인데 실제 사진은 상자, 은박, 손에 든 낱알이라 SigLIP2만으로는 Top-1이 15.2%였습니다. 생김새 대신 각인과 제품명 같은 글자를 VLM으로 읽어 가장 큰 단서로 쓰고, 이미지 유사도는 보조 신호로 낮췄습니다.

### 2. 정확도가 70% 근처에서 멈춤

가중치를 더 만지는 대신 틀린 사진을 원인별로 나눠 봤습니다.

| 찾은 문제 | 바꾼 점 | 효과 |
| --- | --- | --- |
| 마스터 테이블의 색과 모양 컬럼명을 코드가 인식하지 못해 이 점수가 항상 0점 | 컬럼 인식 수정 | 가중치 0.2가 실제로 반영됨 (69.7%를 재기 전에 수정) |
| VLM이 제품명을 한 글자만 잘못 읽어도 매칭 실패 (머슬렌정을 머슬린정으로) | 한글을 자모로 풀어서 비교 | Top-1 23장 → 26장, 상자 사진 11장 모두 정답 |
| 읽은 각인 중 하나만 같아도 만점이라 "500"이 찍힌 약이 모두 동점 | 읽은 각인이 모두 맞아야 높은 점수 | Top-3 69.7% → 72.7%, Top-1은 그대로 (1장 맞히고 1장 놓침) |

헷갈리는 글자 보정(O와 0 등), 알약만 잘라 검색하기는 효과가 없어 적용하지 않았습니다.

### 3. 틀린 약을 확신 있게 보여줄 위험

1등 후보에 제품명이나 각인 근거가 없으면(각인 점수 0.8 미만) "정확히 찾지 못했어요"라고 안내하고 다시 찍도록 했습니다. 테스트에서 틀린 7장에는 모두 안내가 떴고, 맞힌 26장에는 한 번도 뜨지 않았습니다.

## 한계

- 평가 사진이 33장뿐이고 가중치와 설정도 같은 사진으로 골라서, 수치는 경향 확인용입니다.
- 남은 오답 7장 중 6장은 VLM이 각인을 읽지 못한 사진입니다.
- 사진 1장에 평균 13.3초가 걸리고 93%가 Gemini 호출입니다 (사진 3장으로 측정).

## 폴더 구성

| 경로 | 내용 |
| --- | --- |
| `identify.py` | 사진 식별 파이프라인 |
| `app.py` | Gradio 앱. 식별 결과를 RAG에 넘기는 처리 함수와 기본 화면 |
| `pill_chatbot/index/identify_config.json` | 가중치, 모델, 개선 기능 설정 |
| `notebooks/01_collect.ipynb` | 식약처 낱알식별 API 수집 |
| `notebooks/02_preprocess.ipynb` | DB 사진에서 알약만 자르기 |
| `notebooks/03_index.ipynb` | SigLIP2 임베딩과 FAISS 인덱스 (벡터 8,176개) |
| `notebooks/03b_testset.ipynb` | 실물 사진 평가셋 정리 |
| `notebooks/04_identify.ipynb` | VLM 비교와 가중치 조정 |
| `notebooks/06_improve.ipynb` | 오답 분석과 개선 비교 (노트북의 `identify_dev.py`는 이 레포의 `identify.py`) |
| `eval/results.csv` | 설정별 정확도 |

## 실행 방법

Google Colab GPU 환경에서 만들었습니다. 노트북 안의 드라이브 경로는 본인 경로로 바꿔야 합니다.

1. `pip install -r requirements.txt`
2. [팀 레포](https://github.com/gaeun-k/DRAG/tree/main/week6-integration/team1)의 `pill_chatbot/master.parquet`을 `pill_chatbot/`에 넣습니다. 이 파일은 컬럼명이 소문자라서, 노트북 01, 03, 03b, 04의 `KEY_COL = "ITEM_SEQ"`를 `"item_seq"`로 바꿔야 합니다.
3. 노트북 01, 02, 03을 차례로 실행해 `pill_chatbot/index/`에 인덱스를 만듭니다. 01에는 공공데이터포털 키(`DATA_GO_KR_KEY`)가 필요합니다.
4. 환경변수 `GEMINI_API_KEY`를 설정하고 실행합니다.

```python
import identify

identify.load("pill_chatbot")
identify.identify("photo.jpg")
# [{"item_seq": ..., "name": ..., "image_url": ..., "score": ...}, ...]
```

`app.py`까지 실행하려면 팀 레포의 `src/rag.py`를 같은 폴더에 두고 팀 레포의 `requirements.txt`도 설치해야 합니다.

용량이 큰 인덱스, DB 사진, 평가용 실물 사진은 넣지 않았습니다.

## 데이터 출처

식품의약품안전처 의약품 낱알식별정보, 의약품개요정보(e약은요) (공공데이터포털)

이 코드의 결과는 참고용이며 진단이나 처방이 아닙니다. 복용 전 약사나 의사와 상담하세요.
