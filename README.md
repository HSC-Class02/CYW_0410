# AI 기반 노인 우울증 및 사회적 고립 예방

WHO의 노인 정신건강 근거와 한국고용정보원 고령화연구패널조사(KLoSA) 제10차 자료를 활용해, 노인의 우울 증상과 사회적 관계·사회활동의 관련성을 탐색하고 지역사회 간호중재 방향을 제안하는 프로젝트입니다.

> **현재 저장소 상태:** 제10차 원자료 코드북과 유저가이드를 반영한 분석 코드·변수 매핑·실행 설정을 정리했습니다. 실제 SPSS 원자료는 이용조건과 개인정보 보호를 위해 저장소에 올리지 않았으며, 이 저장소에는 실제 분석 결과를 꾸며서 넣지 않았습니다.

## 1. 연구 질문

1. 사회활동 모임 참여가 적은 노인일수록 CES-D10 우울 증상 점수가 높은가?
2. 비동거 자녀와의 대면 만남 및 전화·문자 연락 빈도는 우울 증상과 어떤 관련이 있는가?
3. 연령과 성별을 함께 고려했을 때 사회활동 및 가족 교류 변수는 우울 위험 분류에 얼마나 기여하는가?
4. 결과를 지역사회 간호, 정서 지원, 사회참여 프로그램과 어떻게 연결할 수 있는가?

## 2. 데이터와 변수

- 자료: KLoSA 제10차 기본조사(2024) 원자료
- 분석 파일: `w10_20260413.sav`
- 대상: 연령 변수 기준 만 65세 이상, CES-D10 10문항 완전 응답자
- 우울 척도: `w10C142`~`w10C151`
- 긍정문항 역코딩: `w10C146`, `w10C149`
- 연령: `w10A002_age`
- 성별: `w10gender1`
- 사회활동: `w10A033m01`~`w10A033m07`, 모임 없음 `w10A033m08`
- 비동거 자녀와의 대면 만남: `w10Ba019_01`~`w10Ba019_10`
- 비동거 자녀와의 연락: `w10Ba020_01`~`w10Ba020_10`

변수별 설명과 점수화 근거는 [제10차 변수 매핑표](docs/VARIABLE_DICTIONARY_TEMPLATE.md)를 확인하세요. 유저가이드와 코드북에서 확인한 내용과 연구자가 정한 분석 선택을 구분해 기록했습니다.

## 3. 분석 방법

1. SPSS 원자료 불러오기 및 필수 변수 확인
2. 만 65세 이상 대상자 필터링
3. CES-D10 10문항 점수화: 1·2 응답=0점, 3·4 응답=1점, 5번·8번 긍정문항 역코딩
4. 사회활동 모임 참여 개수 및 주 1회 이상 비동거 자녀 교류 수 산출
5. 기술통계와 CES-D10 점수 분포 확인
6. 로지스틱 회귀와 랜덤 포레스트 비교
7. ROC-AUC, F1, 정밀도, 민감도, 특이도 및 혼동행렬 확인

**절단점 주의:** 예시 설정의 CES-D10 4점 이상은 공식 유저가이드가 지정한 임상 기준이 아닙니다. 탐색 분석용 임시 기준이며, 최종 보고서에는 국내 노인 표본 타당화 문헌을 확인해 근거를 명시해야 합니다. CES-D10은 진단도구로 단정하지 않습니다.

## 4. 실행 방법

### 자료 준비

1. [KLoSA 공식 자료실](https://survey.keis.or.kr/klosa/klosadownload/List.jsp)에서 이용 절차에 따라 제10차 **원자료(w10)** 를 내려받습니다.
2. `w10_20260413.sav`를 프로젝트의 `data/raw/` 폴더에 둡니다.
3. `config.example.json`을 복사해 `config.json`으로 저장합니다. 분석 대상 파일 경로가 다르면 `data_path`를 수정합니다.

### 환경 설치 및 실행

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python src/analyze.py --config config.json
```

분석 결과는 `outputs/`에 저장됩니다.

- `analysis_dataset.csv`: 개인식별자를 포함하지 않는 분석용 변수
- `summary.json`: 표본 수와 CES-D10 요약
- `model_metrics.json`: 모델 평가 지표
- `cesd10_distribution.png`: CES-D10 분포
- `roc_curves.png`, `confusion_matrix_*.png`: 모델 평가 그림

## 5. 저장소 구조

```
CYW_0410/
├── README.md
├── config.example.json
├── requirements.txt
├── src/
│   └── analyze.py
└── docs/
    ├── DATA_SOURCES.md
    ├── KLOSA_DATA_ACQUISITION.md
    ├── VARIABLE_DICTIONARY_TEMPLATE.md
    ├── METHODS_AND_LIMITATIONS.md
    └── NURSING_INTERVENTIONS.md
```

## 6. 간호학적 활용

- 우울 위험 신호가 관찰되면 표준화된 선별도구와 간호사 면담으로 추가 사정합니다.
- 사회활동 참여가 적거나 가족 교류가 부족한 대상자는 외로움, 실제 지지망, 이동·비용·건강상의 참여 장벽을 확인합니다.
- 대상자의 선호와 동의를 바탕으로 방문간호, 정신건강복지센터, 노인복지관, 말벗·동행 및 지역사회 모임을 연계합니다.
- 자살사고 등 즉각적인 위험이 의심되면 AI 결과와 무관하게 기관의 위기대응 절차에 따라 즉시 전문 평가와 안전 확보를 진행합니다.

세부 내용은 [간호중재 제안](docs/NURSING_INTERVENTIONS.md)을 참고하세요.

## 7. 한계와 윤리

- 제10차 단면자료이므로 인과관계를 설명하지 못합니다.
- 현재 모델은 제한된 변수만 사용하며, 복합표본설계와 가중치를 적용하지 않습니다. 따라서 결과를 전국 노인 인구의 유병률 추정치로 해석하지 않습니다.
- 비동거 자녀 교류는 동거 자녀 교류를 포함하지 않습니다.
- 예측 결과는 임상 진단이 아니며, 전문가 평가를 대체하지 않습니다.
- 원자료·개인식별정보·실제 설정 파일은 공개 GitHub 저장소에 올리지 않습니다.

## 8. 공식 자료 및 참고자료

- 한국고용정보원, [고령화연구패널 자료 다운로드](https://survey.keis.or.kr/klosa/klosadownload/List.jsp)
- 한국고용정보원, [고령화연구패널 유저가이드](https://survey.keis.or.kr/klosa/klosaguide/index.jsp)
- WHO, [Mental health of older adults](https://www.who.int/news-room/fact-sheets/detail/mental-health-of-older-adults)
- WHO, [Reducing social isolation and loneliness among older people](https://www.who.int/health-topics/ageing/reducing-social-isolation-and-loneliness-among-older-people)
