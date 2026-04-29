# FP Portfolio Optimization — 위험률차손익 기반

손해율 예측 + GMM 리스크 세그먼트 + 예측모델 + Offline RL(IQL)을 통한 FP(Financial Planner) 포트폴리오 최적화 프로젝트.

---

## 프로젝트 개요

본 저장소는 손해율 mock 데이터셋(2,406행 × 32컬럼)에 대해 설계서(`위험률차손익_FP포트폴리오_데이터마트_설계서`) 기준 6단계 분석 파이프라인을 적용한 결과물입니다.

**최종 deliverable**: `View1_FP군_통합권고.xlsx` — FP군별 IQL vs Behavior 정책 비교 + Bootstrap 신뢰구간 + 우선순위 + 100명 채용 배분 시뮬레이션

상세한 분석 결과는 [`분석보고서_v1.md`](분석보고서_v1.md)를 참조하세요.

---

## 분석 파이프라인 (8단계)

| 단계 | 스크립트 | 역할 | 주요 산출물 |
|---|---|---|---|
| 1 | `analysis_lmm.py` | Mixed-Effects 통계 검증 (LMM/WLS) | 13변수 omnibus 결과 |
| 2 | `analysis_gmm.py` | GMM 리스크 세그먼트 (K=2) + 무청구 분리 | `손해율분석_..._GMM.xlsx` (3-Tier 라벨) |
| 3 | `analysis_postgmm.py` | Post-GMM 3종 집계 + 영업소 outlier | `PostGMM_집계테이블.xlsx` |
| 4 | `analysis_casestudy.py` | BR_007 Case Study (모럴 해저드 분석) | `CaseStudy_BR007.xlsx` |
| 5 | `analysis_3target_timesplit.py` | 3-Target × 시간분할 학습 (LR/GB/TabNet/Ridge) | `PredictionModel_3Target_TimeSplit.xlsx` |
| 6 | `tabnet_attention.py` | TabNet attention mask 시각화 | 3 PNG + `TabNet_Attention.xlsx` |
| 7 | `build_rl_state_mart.py` | RL State 마트 빌드 (FP군 4축, 65컬럼) | `RL_State_Mart.xlsx` |
| 8 | `run_iql.py` | IQL Offline RL + FQE OPE | `IQL_offline_RL_results.xlsx` |
| **9** | `build_view1_recommendation.py` | **최종 의사결정 도구** | **`View1_FP군_통합권고.xlsx`** |

부수 스크립트:
- `analysis_tabnet.py` / `analysis_tabnet_v2.py` — TabNet 초기 실험 버전 (단계 5 단순화 전 단계)

---

## 실행 방법

### 1. 환경 설정
```bash
pip install -r requirements.txt
```

권장 환경: Python 3.11+, GPU 불필요 (CPU로 동작 검증됨)

### 2. 입력 데이터 준비
`손해율분석_mock데이터셋_v4_Input.xlsx` 가 작업 폴더에 위치해야 합니다.

### 3. 순차 실행

```bash
# 1단계: 통계 검증
python analysis_lmm.py

# 2단계: GMM 군집 (이후 모든 단계의 입력)
python analysis_gmm.py

# 3단계: Post-GMM 집계
python analysis_postgmm.py

# 4단계: BR_007 케이스
python analysis_casestudy.py

# 5단계: 예측모델
python analysis_3target_timesplit.py

# 6단계: TabNet attention
python tabnet_attention.py

# 7단계: RL State 마트
python build_rl_state_mart.py

# 8단계: IQL Offline RL
python run_iql.py

# 9단계: 최종 권고 표
python build_view1_recommendation.py
```

각 스크립트는 이전 단계 산출물(`*.xlsx`)을 입력으로 사용합니다.

### 4. 경로 수정 (실행 전 필수)
모든 스크립트는 절대 경로(`c:/Users/CHECK/...`)를 사용합니다. 본인 환경에 맞게 수정하세요:

```python
# 상단 PATH 변수만 변경
PATH = "본인_환경의_경로/손해율분석_mock데이터셋_v4_Input.xlsx"
```

---

## 분석 결과 요약

### 통계 검증 (13개 속성)
- **유의 7개**: 경과연차, 고객연령대·소득·라이프스테이지, 영업소ID, 모집채널, FP위촉전경력
- **비유의 6개**: 가입금액, 갱신여부, 급부, 급부통제그룹, FP연령대, FP위촉코호트

### GMM 군집
- 무청구군 4.5% / 정상군 77.1% / **고위험군 18.4%**
- BIC 최저 K=2 (정상/고위험), 무청구는 deterministic 분리

### 핵심 발견 — BR_007 영업소
- 영업소 표준화 잔차 **z=+19.10** (전사 평균 대비 4.9배 고위험)
- 사실상 2명의 FP(FP_0024, FP_0025, 우수직장 40대)가 만든 outlier
- **모럴 해저드 시그널**: 월신계약 +62%, 활동지수 −22%, 90일내청구 3배

### 예측모델 성능 (시간분할 test)
| Target | 최고 모델 | AUC / R² |
|---|---|---|
| high_risk | LogisticRegression | AUC 0.820 |
| risk_profit_rate | Ridge | R² 0.362 |
| claim_within_90d | GradientBoosting | AUC 0.725 |

### TabNet Sequential Reasoning
- **Step 1 (WHO)**: 고객연령대 → 급부통제그룹 → FP위촉전경력
- **Step 2 (WHEN/WHERE)**: FP위촉코호트 → 라이프스테이지 → 영업소ID
- **Step 3 (HOW)**: 모집채널 → 고객소득 → 갱신여부

### IQL Offline RL
- 5,000 step 학습, FQE OPE 3,000 step
- IQL 정책 = Behavior보다 안정적 (variance 22% 감소)
- 일관된 시그널: "흑자 그룹 점진 축소"

---

## 파일 구조

```
.
├── README.md                                # 이 파일
├── 분석보고서_v1.md                            # 8단계 분석 종합 보고서
├── requirements.txt                          # Python 의존성
├── 위험률차손익_FP포트폴리오_데이터마트_설계서.md       # 데이터마트 설계서 (Markdown)
├── 위험률차손익_FP포트폴리오_데이터마트_설계서(claude).docx
├── 손해율_분석_3단계_데이터마트_기획안_v4(RL추가).docx
│
├── 손해율분석_mock데이터셋_v4_Input.xlsx        # 원본 mock 데이터 (입력)
├── 손해율분석_mock데이터셋_v4_GMM.xlsx          # GMM 라벨 추가 (Stage 2 출력)
│
├── analysis_lmm.py                          # Stage 1
├── analysis_gmm.py                          # Stage 2
├── analysis_postgmm.py                      # Stage 3
├── analysis_casestudy.py                    # Stage 4
├── analysis_3target_timesplit.py            # Stage 5
├── analysis_tabnet.py                       # Stage 5 초기 실험
├── analysis_tabnet_v2.py                    # Stage 5 + pretraining
├── tabnet_attention.py                      # Stage 6
├── build_rl_state_mart.py                   # Stage 7
├── run_iql.py                               # Stage 8
├── build_view1_recommendation.py            # Stage 9 (최종 deliverable)
│
├── PostGMM_집계테이블.xlsx                    # Stage 3 출력
├── CaseStudy_BR007.xlsx                     # Stage 4 출력
├── PredictionModel_HighRisk.xlsx            # Stage 5 초기 실험 출력
├── PredictionModel_HighRisk_v2.xlsx         # Stage 5 v2 출력
├── PredictionModel_3Target_TimeSplit.xlsx   # Stage 5 메인 출력
├── TabNet_Attention.xlsx                    # Stage 6 출력
├── RL_State_Mart.xlsx                       # Stage 7 출력
├── IQL_offline_RL_results.xlsx              # Stage 8 출력
├── View1_FP군_통합권고.xlsx                   # Stage 9 — 최종 의사결정 도구
│
├── tabnet_attention_heatmap.png             # Stage 6 시각화
├── tabnet_attention_byclass.png             # Stage 6 시각화
└── tabnet_step_evolution.png                # Stage 6 시각화
```

---

## 한계 (Mock 데이터 한정)

1. **표본 부족**: IQL 604 transition (실데이터 권장 5천+)
2. **FP군 26개** (실데이터 200~500 예상)
3. **시간 길이 12개월** (test 구간) → 시즈널 효과 미검증
4. **2025-12 anomaly**: mock 데이터 생성 artifact
5. **외부 변수 부재**: 경제지표·캠페인·계절성 미반영

실데이터 진입 시 동일 코드로 재실행 가능합니다 — `PATH` 변수만 교체하면 됩니다.

---

## 기술 스택

- **통계**: statsmodels (LMM/WLS), scipy (Bootstrap)
- **머신러닝**: scikit-learn (LR/Ridge/GB), pytorch-tabnet (TabNet)
- **딥러닝**: torch
- **강화학습**: d3rlpy (IQL + FQE OPE)
- **시각화**: matplotlib, seaborn
- **데이터**: pandas, openpyxl

---

## 라이선스

(라이선스 추후 결정)

## 문의

본 저장소는 데이터마트 설계서 검증 및 RL 적용 가능성 탐색을 목적으로 작성되었습니다.
