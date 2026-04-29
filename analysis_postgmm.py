import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# === 데이터 로드 (GMM 결과 포함) ===
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_GMM.xlsx"
df = pd.read_excel(PATH, sheet_name="mart_with_gmm")

# 급부통제그룹 파생
ctrl_map = {"사망":"uncontrol","진단":"uncontrol","입원":"control","수술":"control","실손":"control"}
df["급부통제그룹"] = df["급부"].map(ctrl_map)

print("="*78)
print(f"📂 데이터: N={len(df):,}  /  전체 고위험 비중={df['high_risk'].mean()*100:.2f}%")
print("="*78)

# 공용 집계 함수
def agg_block(g):
    return pd.Series({
        "계약수": len(g),
        "위험보험료_합계": int(g["위험보험료"].sum()),
        "지급보험금_합계": int(g["지급보험금"].sum()),
        "평균_손해율": g["손해율"].mean(),
        "평균_위험률차손익률": g["위험률차손익률"].mean(),
        "무청구비중": (g["risk_cluster"]==0).mean(),
        "정상비중": (g["risk_cluster"]==1).mean(),
        "고위험비중": (g["risk_cluster"]==2).mean(),
        "평균_prob_high_risk": g["prob_high_risk"].mean(),
    })

# ====================================================================
# Table 1: FP 속성별 리스크 세그먼트 (설계서 §5.4 ①)
# Key: FP위촉전경력 · FP연령대 · FP위촉코호트
# ====================================================================
print("\n" + "="*78)
print("📊 Table 1 — FP 속성별 리스크 세그먼트")
print("   Key: FP위촉전경력 × FP연령대 × FP위촉코호트")
print("="*78)

t1 = df.groupby(["FP위촉전경력","FP연령대","FP위촉코호트"]).apply(agg_block).reset_index()
t1 = t1.sort_values("고위험비중", ascending=False)

# 표시 (계약수 ≥ 30 인 의미있는 셀만 상위)
print(f"\n전체 셀: {len(t1)}개")
print(f"\n[Top 15] 고위험비중 내림차순")
print(t1.head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

print(f"\n[Bottom 5] 고위험비중 오름차순 (계약수≥30)")
t1_filt = t1[t1["계약수"]>=30].sort_values("고위험비중")
print(t1_filt.head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# ====================================================================
# Table 2: 채널 × 급부 리스크 세그먼트 (설계서 §5.4 ②)
# Key: 모집채널 · 급부 · 급부통제그룹
# ====================================================================
print("\n" + "="*78)
print("📊 Table 2 — 모집채널 × 급부 × 급부통제그룹 리스크 세그먼트")
print("="*78)

t2 = df.groupby(["모집채널","급부통제그룹","급부"]).apply(agg_block).reset_index()
t2 = t2.sort_values(["모집채널","급부통제그룹","고위험비중"], ascending=[True,True,False])

print(t2.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# 채널 단위 요약
print(f"\n[Table 2-요약] 모집채널 × 급부통제그룹 (집계)")
t2_sum = df.groupby(["모집채널","급부통제그룹"]).apply(agg_block).reset_index()
print(t2_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# ====================================================================
# Table 3: 영업소 outlier 테이블 (설계서 §5.4 ③)
# Key: 영업소ID · 모집채널, 표준화 잔차, outlier_flag
# ====================================================================
print("\n" + "="*78)
print("📊 Table 3 — 영업소 Outlier 테이블")
print("   Key: 영업소ID × 모집채널 + Chi² 표준화 잔차 + outlier_flag")
print("="*78)

t3 = df.groupby(["영업소ID","모집채널"]).apply(agg_block).reset_index()

# Chi-square 표준화 잔차 계산 (영업소 단위, high_risk vs not)
# 영업소ID × high_risk 분할표
ct_obs = pd.crosstab(df["영업소ID"], df["high_risk"])  # rows=영업소, cols=[0,1]
chi2_stat, p_chi, dof, expected = stats.chi2_contingency(ct_obs)
ct_exp = pd.DataFrame(expected, index=ct_obs.index, columns=ct_obs.columns)

# Adjusted standardized residual: (O-E)/sqrt(E*(1-row_p)*(1-col_p))
N = ct_obs.values.sum()
row_p = ct_obs.sum(axis=1).values.reshape(-1,1) / N
col_p = ct_obs.sum(axis=0).values.reshape(1,-1) / N
adj_resid = (ct_obs.values - expected) / np.sqrt(expected * (1-row_p) * (1-col_p))

# high_risk=1 컬럼의 잔차만 추출 (영업소가 고위험과 얼마나 연관)
high_risk_col_idx = list(ct_obs.columns).index(1)
resid_series = pd.Series(adj_resid[:, high_risk_col_idx], index=ct_obs.index, name="표준화_잔차_고위험")

# Expected high_risk 비중 vs 관측
exp_high = pd.Series(expected[:, high_risk_col_idx], index=ct_obs.index, name="기대_고위험건수")
obs_high = ct_obs[1].rename("관측_고위험건수")

# Merge
t3 = t3.merge(resid_series, left_on="영업소ID", right_index=True)
t3 = t3.merge(exp_high, left_on="영업소ID", right_index=True)
t3 = t3.merge(obs_high, left_on="영업소ID", right_index=True)

# Outlier flag: |z| > 1.96 (5%), > 2.58 (1%), > 3.29 (0.1%)
def flag(z):
    if abs(z) > 3.29: return "***outlier(0.1%)"
    if abs(z) > 2.58: return "**outlier(1%)"
    if abs(z) > 1.96: return "*outlier(5%)"
    return ""
t3["outlier_flag"] = t3["표준화_잔차_고위험"].apply(flag)

# 컬럼 순서 정리
t3 = t3[["영업소ID","모집채널","계약수","위험보험료_합계","지급보험금_합계",
         "평균_손해율","평균_위험률차손익률",
         "정상비중","고위험비중","평균_prob_high_risk",
         "관측_고위험건수","기대_고위험건수","표준화_잔차_고위험","outlier_flag"]]
t3 = t3.sort_values("표준화_잔차_고위험", ascending=False)

print(f"\nChi-square test (영업소 × high_risk): χ²={chi2_stat:.2f}, df={dof}, p={p_chi:.2e}")
print(f"\n[Table 3] 영업소별 표준화 잔차 (높을수록 고위험 outlier)")
print(t3.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# ====================================================================
# Bonus: FP 단위 outlier 테이블 (선택)
# ====================================================================
print("\n" + "="*78)
print("📊 Bonus — FP_ID 단위 Outlier (FP 29명 중 극단치)")
print("="*78)

ct_fp = pd.crosstab(df["FP_ID"], df["high_risk"])
chi2_fp, p_fp, dof_fp, exp_fp = stats.chi2_contingency(ct_fp)
N_fp = ct_fp.values.sum()
rp_fp = ct_fp.sum(axis=1).values.reshape(-1,1) / N_fp
cp_fp = ct_fp.sum(axis=0).values.reshape(1,-1) / N_fp
adj_fp = (ct_fp.values - exp_fp) / np.sqrt(exp_fp * (1-rp_fp) * (1-cp_fp))
hr_idx = list(ct_fp.columns).index(1)

fp_resid = pd.DataFrame({
    "FP_ID": ct_fp.index,
    "관측_고위험": ct_fp[1].values,
    "기대_고위험": exp_fp[:, hr_idx],
    "표준화_잔차": adj_fp[:, hr_idx],
})
fp_summary = df.groupby("FP_ID").apply(lambda g: pd.Series({
    "모집채널": g["모집채널"].iloc[0],
    "영업소ID": g["영업소ID"].iloc[0],
    "FP위촉전경력": g["FP위촉전경력"].iloc[0],
    "FP연령대": g["FP연령대"].iloc[0],
    "계약수": len(g),
    "고위험비중": (g["risk_cluster"]==2).mean(),
})).reset_index()
fp_out = fp_summary.merge(fp_resid, on="FP_ID")
fp_out["outlier_flag"] = fp_out["표준화_잔차"].apply(flag)
fp_out = fp_out.sort_values("표준화_잔차", ascending=False)

print(f"Chi-square (FP × high_risk): χ²={chi2_fp:.2f}, p={p_fp:.2e}")
print(f"\n[Top 5 outlier (고위험 과다)]")
print(fp_out.head(5).to_string(index=False, float_format=lambda x: f"{x:.3f}" if isinstance(x,float) and abs(x)<10 else str(x)))
print(f"\n[Bottom 5 outlier (고위험 과소 = 우수 FP)]")
print(fp_out.tail(5).to_string(index=False, float_format=lambda x: f"{x:.3f}" if isinstance(x,float) and abs(x)<10 else str(x)))

# ====================================================================
# 저장
# ====================================================================
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/PostGMM_집계테이블.xlsx"
print("\n" + "="*78)
print("💾 결과 저장")
print("="*78)

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    t1.to_excel(w, sheet_name="T1_FP속성별", index=False)
    t2.to_excel(w, sheet_name="T2_채널x급부", index=False)
    t2_sum.to_excel(w, sheet_name="T2_채널x통제그룹_요약", index=False)
    t3.to_excel(w, sheet_name="T3_영업소_outlier", index=False)
    fp_out.to_excel(w, sheet_name="Bonus_FP_outlier", index=False)
print(f"   ✅ {out_path}")
print(f"   시트 5종: T1_FP속성별, T2_채널x급부, T2_채널x통제그룹_요약, T3_영업소_outlier, Bonus_FP_outlier")

# ====================================================================
# 핵심 인사이트 요약
# ====================================================================
print("\n" + "="*78)
print("💡 핵심 인사이트")
print("="*78)

# T1
worst_t1 = t1.head(1).iloc[0]
best_t1 = t1_filt.head(1).iloc[0]
print(f"\n[T1] FP 속성 조합 (계약수≥30):")
print(f"   최악: 경력={worst_t1['FP위촉전경력']}, 연령={worst_t1['FP연령대']}, 코호트={worst_t1['FP위촉코호트']} "
      f"→ 고위험비중 {worst_t1['고위험비중']*100:.1f}% (n={int(worst_t1['계약수'])})")
print(f"   최선: 경력={best_t1['FP위촉전경력']}, 연령={best_t1['FP연령대']}, 코호트={best_t1['FP위촉코호트']} "
      f"→ 고위험비중 {best_t1['고위험비중']*100:.1f}% (n={int(best_t1['계약수'])})")

# T2
print(f"\n[T2] 채널×급부통제그룹 손익:")
for _, r in t2_sum.sort_values("평균_위험률차손익률").iterrows():
    print(f"   {r['모집채널']:<5} × {r['급부통제그룹']:<10} → "
          f"손익률 {r['평균_위험률차손익률']:+.3f}, 고위험 {r['고위험비중']*100:.1f}%, n={int(r['계약수'])}")

# T3
outliers = t3[t3["outlier_flag"]!=""]
print(f"\n[T3] 영업소 outlier 검출: {len(outliers)}/{len(t3)} 영업소")
for _, r in outliers.iterrows():
    direction = "고위험과다" if r["표준화_잔차_고위험"]>0 else "고위험과소"
    print(f"   {r['영업소ID']:<8} ({r['모집채널']:<5}) → 잔차 {r['표준화_잔차_고위험']:+.2f}  "
          f"{direction}  {r['outlier_flag']}  n={int(r['계약수'])}")
