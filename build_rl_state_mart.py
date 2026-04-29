import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

# ====================================================================
# 1. 데이터 로드 + 기본 파생
# ====================================================================
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_GMM.xlsx"
df = pd.read_excel(PATH, sheet_name="mart_with_gmm")

ctrl_map = {"사망":"uncontrol","진단":"uncontrol","입원":"control","수술":"control","실손":"control"}
df["급부통제그룹"] = df["급부"].map(ctrl_map)
df["log_가입금액"] = np.log(df["가입금액"])

# 청구 시점 파생
df["최초계약일자"] = pd.to_datetime(df["최초계약일자"])
df["첫청구일자_dt"] = pd.to_datetime(df["첫청구일자"], errors="coerce")
df["days_to_first_claim"] = (df["첫청구일자_dt"] - df["최초계약일자"]).dt.days
df["claim_within_90d"]  = ((df["days_to_first_claim"]<=90)  & df["days_to_first_claim"].notna()).astype(int)
df["claim_within_180d"] = ((df["days_to_first_claim"]<=180) & df["days_to_first_claim"].notna()).astype(int)

# 평가기준월
df["평가기준월"] = df["마감연월"].astype(str)
df["평가기준월_dt"] = pd.to_datetime(df["평가기준월"]+"-01")

# === FP군 4축 재정의 (설계서 §7.1 정합) ===
df["fp_group_v2"] = (df["모집채널"].astype(str) + "_" +
                      df["FP위촉전경력"].astype(str) + "_" +
                      df["FP연령대"].astype(str) + "_" +
                      df["FP위촉코호트"].astype(str))

print("="*84)
print("📂 데이터 + FP군 재정의")
print("="*84)
print(f"   N={len(df):,}  /  평가기준월 unique={df['평가기준월'].nunique()}  "
      f"/  FP군(4축) unique={df['fp_group_v2'].nunique()}")

# FP군별 FP수, 계약수
fpg_summary = df.groupby("fp_group_v2").agg(
    n_obs=("계약ID","count"),
    n_fp=("FP_ID","nunique"),
    n_contract=("계약ID","nunique")).sort_values("n_obs",ascending=False)
print(f"\n[FP군 분포 Top 10]\n{fpg_summary.head(10).to_string()}")
print(f"...(총 {len(fpg_summary)} 그룹)")

# ====================================================================
# 2. Ridge 학습 (시간분할 train) → 전체 행에 prob 부여
# ====================================================================
print("\n" + "="*84)
print("🤖 Ridge 재학습 (시간분할 train) → 전체 데이터 risk_profit_rate 예측")
print("="*84)

cat_features = ["모집채널","급부","급부통제그룹","FP위촉전경력","FP연령대","영업소ID",
                "고객연령대","고객라이프스테이지","고객소득","갱신여부","심사강도"]
num_features = ["경과연차","log_가입금액","월리드배분건수","월신계약건수","월활동지수","FP위촉코호트"]
features = cat_features + num_features

df_lr = pd.get_dummies(df[features].copy(), columns=cat_features, drop_first=True)
X = df_lr.values.astype(np.float32)
y = df["위험률차손익률"].values.astype(np.float32)

train_mask = df["평가기준월_dt"] < pd.Timestamp("2025-01-01")
ridge = Ridge(alpha=1.0, random_state=SEED).fit(X[train_mask], y[train_mask])
df["ridge_pred_profit_rate"] = ridge.predict(X)

print(f"   Train R² = {ridge.score(X[train_mask], y[train_mask]):.4f}")
print(f"   전체 예측 평균 = {df['ridge_pred_profit_rate'].mean():.4f}, "
      f"std = {df['ridge_pred_profit_rate'].std():.4f}")

# ====================================================================
# 3. FP군 × 평가기준월 집계 함수 (설계서 §7.2 모든 컬럼)
# ====================================================================
def agg_fp_group(g):
    n = len(g)
    prm = g["위험보험료"].sum()
    payout = g["지급보험금"].sum()
    return pd.Series({
        # ① 비중 관련
        "fp_group_contract_cnt": n,
        "fp_group_premium_sum": int(prm),
        "fp_group_payout_sum": int(payout),
        # ② 리스크 관련 (실측)
        "fp_group_loss_ratio": payout/prm if prm>0 else 0.0,
        "fp_group_profit_rate": g["위험률차손익률"].mean(),
        "fp_group_profit_amount": int(prm - payout),
        "fp_group_high_risk_ratio": (g["high_risk"]==1).mean(),
        "fp_group_prob_high_risk_avg": g["prob_high_risk"].mean(),
        "fp_group_no_claim_ratio": (g["risk_cluster"]==0).mean(),
        "fp_group_early_claim_90_ratio":  g["claim_within_90d"].mean(),
        "fp_group_early_claim_180_ratio": g["claim_within_180d"].mean(),
        # ② 리스크 관련 (예측)
        "fp_group_pred_profit_rate_ridge": g["ridge_pred_profit_rate"].mean(),
        # ③ 고객 Mix
        "age_20_ratio":   (g["고객연령대"]=="20대").mean(),
        "age_30_ratio":   (g["고객연령대"]=="30대").mean(),
        "age_40_ratio":   (g["고객연령대"]=="40대").mean(),
        "age_50_ratio":   (g["고객연령대"]=="50대").mean(),
        "age_60p_ratio":  (g["고객연령대"]=="60대+").mean(),
        "income_1_ratio": (g["고객소득"]=="1분위").mean(),
        "income_2_ratio": (g["고객소득"]=="2분위").mean(),
        "income_3_ratio": (g["고객소득"]=="3분위").mean(),
        "income_4_ratio": (g["고객소득"]=="4분위").mean(),
        "income_5_ratio": (g["고객소득"]=="5분위").mean(),
        "lifestage_single_ratio":  (g["고객라이프스테이지"]=="미혼").mean(),
        "lifestage_newly_ratio":   (g["고객라이프스테이지"]=="신혼").mean(),
        "lifestage_infant_ratio":  (g["고객라이프스테이지"]=="영유아").mean(),
        "lifestage_school_ratio":  (g["고객라이프스테이지"]=="자녀학령기").mean(),
        "lifestage_indep_ratio":   (g["고객라이프스테이지"]=="자녀독립").mean(),
        # ④ 급부 Mix
        "benefit_death_ratio":     (g["급부"]=="사망").mean(),
        "benefit_diagnosis_ratio": (g["급부"]=="진단").mean(),
        "benefit_hospital_ratio":  (g["급부"]=="입원").mean(),
        "benefit_surgery_ratio":   (g["급부"]=="수술").mean(),
        "benefit_medical_ratio":   (g["급부"]=="실손").mean(),
        "controllable_ratio":      (g["급부통제그룹"]=="control").mean(),
        "uncontrollable_ratio":    (g["급부통제그룹"]=="uncontrol").mean(),
        "avg_sum_assured":         g["가입금액"].mean(),
        "renewal_ratio":           (g["갱신여부"]==1).mean(),
        # 영업활동 (모럴 해저드 시그널)
        "avg_lead_cnt":     g["월리드배분건수"].mean(),
        "avg_new_policy":   g["월신계약건수"].mean(),
        "avg_activity_idx": g["월활동지수"].mean(),
    })

print("\n" + "="*84)
print("🏗️  Stage 1: FP군 × 평가기준월 집계 마트 빌드")
print("="*84)

state_mart = df.groupby(["평가기준월","fp_group_v2"]).apply(agg_fp_group).reset_index()
state_mart["평가기준월_dt"] = pd.to_datetime(state_mart["평가기준월"]+"-01")

# FP군 메타 컬럼 분해 (4축 복원)
parts = state_mart["fp_group_v2"].str.split("_", expand=True)
state_mart["meta_채널"]   = parts[0]
state_mart["meta_경력"]   = parts[1]
state_mart["meta_연령대"] = parts[2]
state_mart["meta_코호트"] = parts[3]

print(f"   집계 마트 행 수: {len(state_mart):,}  ({state_mart['평가기준월'].nunique()}개월 × {state_mart['fp_group_v2'].nunique()}그룹)")

# ====================================================================
# 4. 평가기준월별 FP군 비중 정규화
# ====================================================================
print("\n[Stage 2] 평가기준월별 FP군 비중 계산 (cnt 기준 + premium 기준)")
state_mart["fp_group_weight_cnt"] = (state_mart.groupby("평가기준월")["fp_group_contract_cnt"]
                                      .transform(lambda x: x/x.sum()))
state_mart["fp_group_weight_premium"] = (state_mart.groupby("평가기준월")["fp_group_premium_sum"]
                                          .transform(lambda x: x/x.sum() if x.sum()>0 else 0))

# ====================================================================
# 5. Lag-1 지표 (설계서 §8.1 — RL state 핵심)
# ====================================================================
print("\n[Stage 3] Lag-1 지표 생성 (전월 값)")
sm = state_mart.sort_values(["fp_group_v2","평가기준월_dt"]).copy()
lag_cols = ["fp_group_loss_ratio","fp_group_profit_rate","fp_group_profit_amount",
            "fp_group_high_risk_ratio","fp_group_early_claim_90_ratio",
            "fp_group_early_claim_180_ratio","fp_group_weight_cnt","fp_group_weight_premium"]
for c in lag_cols:
    sm[c+"_lag1"] = sm.groupby("fp_group_v2")[c].shift(1)

# ====================================================================
# 6. Action & Reward 컬럼 (설계서 §8.2, §8.3)
# ====================================================================
print("\n[Stage 4] Action & Reward 생성")
# Action: weight_t+1 - weight_t (포트폴리오 정책 = 비중 변화)
sm["weight_t"] = sm["fp_group_weight_premium"]
sm["weight_t_plus_1"] = sm.groupby("fp_group_v2")["fp_group_weight_premium"].shift(-1)
sm["action_delta_weight"] = sm["weight_t_plus_1"] - sm["weight_t"]
def bucketize(x):
    if pd.isna(x): return np.nan
    if x < -0.005: return "감소"
    if x >  0.005: return "증가"
    return "유지"
sm["action_bucket"] = sm["action_delta_weight"].apply(bucketize)
sm["action_strength"] = sm["action_delta_weight"].abs()

# Reward
sm["reward_profit_amount_t1"] = sm.groupby("fp_group_v2")["fp_group_profit_amount"].shift(-1)
sm["reward_profit_rate_t1"]   = sm.groupby("fp_group_v2")["fp_group_profit_rate"].shift(-1)
# reward_adj: 손익 - 쏠림 penalty - 변동성 penalty (간이판)
# 쏠림 penalty: 단일 FP군 비중^2 (HHI 형태)
# 변동성 penalty: 손익률 변동성(과거 lag와의 차이)
sm["penalty_concentration"] = sm["fp_group_weight_premium"]**2
sm["penalty_volatility"]    = (sm["fp_group_profit_rate"] - sm["fp_group_profit_rate_lag1"]).abs().fillna(0)

# 정규화 weight (concentration scale 보정)
PEN_W_C = 0.1   # 쏠림
PEN_W_V = 0.05  # 변동성
sm["reward_adj_t1"] = (sm["reward_profit_rate_t1"] -
                        PEN_W_C * sm["penalty_concentration"] -
                        PEN_W_V * sm["penalty_volatility"])

# ====================================================================
# 7. 결과 검증
# ====================================================================
print("\n" + "="*84)
print("📊 RL State 마트 검증")
print("="*84)
print(f"\n[전체 컬럼 수: {len(sm.columns)}]")
print(f"[행 수: {len(sm):,}]  / 평가기준월 {sm['평가기준월'].nunique()}개 × FP군 {sm['fp_group_v2'].nunique()}개")
print(f"\n[유효 transition (s,a,r,s')]: {sm['reward_profit_amount_t1'].notna().sum():,}건  "
      f"= 다음달 데이터가 존재하는 행")

# 평가기준월별 비중 합계 검증 (1.0 근처여야)
wc = sm.groupby("평가기준월")["fp_group_weight_premium"].sum()
print(f"\n[비중 합계 검증] 평가기준월별 weight_premium 합 = mean {wc.mean():.4f}, range [{wc.min():.4f}, {wc.max():.4f}]")

# ====================================================================
# 8. 핵심 통계 — FP군별 손익 랭킹 (마지막 평가기준월 기준)
# ====================================================================
last_month = sm["평가기준월"].max()
print(f"\n" + "="*84)
print(f"🏆 마지막 평가기준월 ({last_month}) — FP군별 손익 랭킹")
print("="*84)
last = sm[sm["평가기준월"]==last_month].copy()
cols_show = ["fp_group_v2","fp_group_contract_cnt","fp_group_weight_premium",
             "fp_group_profit_rate","fp_group_pred_profit_rate_ridge",
             "fp_group_high_risk_ratio","fp_group_loss_ratio"]
print(last[cols_show].sort_values("fp_group_profit_rate", ascending=False)
      .head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# Action 분포
print(f"\n[Action 분포 (전체 transition)]")
print(sm["action_bucket"].value_counts(dropna=False).to_string())

# Reward 분포
print(f"\n[Reward 통계]")
print(sm[["reward_profit_amount_t1","reward_profit_rate_t1","reward_adj_t1"]].describe().round(4).to_string())

# ====================================================================
# 9. 시계열 추이 — 전체 포트폴리오 손익률
# ====================================================================
print("\n" + "="*84)
print("📈 전체 포트폴리오 시계열 (위험보험료 가중평균)")
print("="*84)
ts = sm.groupby("평가기준월").apply(lambda g: pd.Series({
    "총_계약": int(g["fp_group_contract_cnt"].sum()),
    "총_위험보험료": int(g["fp_group_premium_sum"].sum()),
    "총_지급보험금": int(g["fp_group_payout_sum"].sum()),
    "포트폴리오_손해율": g["fp_group_payout_sum"].sum()/g["fp_group_premium_sum"].sum() if g["fp_group_premium_sum"].sum()>0 else 0,
    "포트폴리오_손익률": 1 - g["fp_group_payout_sum"].sum()/g["fp_group_premium_sum"].sum() if g["fp_group_premium_sum"].sum()>0 else 0,
    "고위험비중":  (g["fp_group_high_risk_ratio"]*g["fp_group_contract_cnt"]).sum()/g["fp_group_contract_cnt"].sum(),
    "활성_FP군수": (g["fp_group_contract_cnt"]>0).sum(),
})).reset_index()
print(f"\n[2024-2025 추이 (월별)]")
print(ts.tail(18).to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# ====================================================================
# 10. 저장
# ====================================================================
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/RL_State_Mart.xlsx"
print("\n" + "="*84)
print("💾 결과 저장")
print("="*84)

# 컬럼 순서 정리
key_cols = ["평가기준월","fp_group_v2","meta_채널","meta_경력","meta_연령대","meta_코호트"]
weight_cols = ["fp_group_contract_cnt","fp_group_premium_sum","fp_group_payout_sum",
               "fp_group_weight_cnt","fp_group_weight_premium"]
risk_cols = ["fp_group_loss_ratio","fp_group_profit_rate","fp_group_profit_amount",
             "fp_group_pred_profit_rate_ridge",
             "fp_group_high_risk_ratio","fp_group_prob_high_risk_avg",
             "fp_group_no_claim_ratio","fp_group_early_claim_90_ratio","fp_group_early_claim_180_ratio"]
mix_cols = [c for c in sm.columns if c.endswith("_ratio") and c not in risk_cols+weight_cols]
mix_cols += ["avg_sum_assured","avg_lead_cnt","avg_new_policy","avg_activity_idx"]
lag_cols_full = [c for c in sm.columns if c.endswith("_lag1")]
action_cols = ["weight_t","weight_t_plus_1","action_delta_weight","action_bucket","action_strength"]
reward_cols = ["reward_profit_amount_t1","reward_profit_rate_t1","reward_adj_t1",
               "penalty_concentration","penalty_volatility"]

ordered = key_cols + weight_cols + risk_cols + mix_cols + lag_cols_full + action_cols + reward_cols
ordered = [c for c in ordered if c in sm.columns]
extra = [c for c in sm.columns if c not in ordered and c != "평가기준월_dt"]
sm_out = sm[ordered + extra].copy()

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    sm_out.to_excel(w, sheet_name="01_RL_state_mart", index=False)
    fpg_summary.to_excel(w, sheet_name="02_FP군_분포")
    ts.to_excel(w, sheet_name="03_포트폴리오_시계열", index=False)
    last[ordered].sort_values("fp_group_profit_rate", ascending=False).to_excel(w, sheet_name="04_마지막월_랭킹", index=False)
    # 컬럼 사전
    col_dict = pd.DataFrame([
        {"컬럼": c, "분류": ("키" if c in key_cols else
                            "비중" if c in weight_cols else
                            "리스크" if c in risk_cols else
                            "Mix" if c in mix_cols else
                            "Lag1" if c.endswith("_lag1") else
                            "Action" if c in action_cols else
                            "Reward" if c in reward_cols else "기타")}
        for c in ordered
    ])
    col_dict.to_excel(w, sheet_name="05_컬럼사전", index=False)

print(f"   ✅ {out_path}")
print(f"   시트: 01_RL_state_mart, 02_FP군_분포, 03_포트폴리오_시계열, 04_마지막월_랭킹, 05_컬럼사전")
print(f"\n   📐 마트 규모: {len(sm):,}행 × {len(ordered)}컬럼")
print(f"   📐 유효 transition (s,a,r,s'): {sm['reward_profit_amount_t1'].notna().sum():,}건 ← RL 학습 가능 표본")
