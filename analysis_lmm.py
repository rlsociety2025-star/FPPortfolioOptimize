import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
import warnings
warnings.filterwarnings("ignore")

# === 1. 데이터 ===
df = pd.read_excel(
    "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_Input.xlsx",
    sheet_name="mart_raw(Input)", header=[0,1])
df.columns = [c[0] for c in df.columns]

data = df[["위험률차손익률","모집채널","급부","갱신여부","경과연차","가입금액",
    "FP위촉전경력","FP연령대","FP위촉코호트","고객연령대","고객라이프스테이지","고객소득",
    "영업소ID","FP_ID","계약ID","위험보험료"]].copy()
data.columns = ["y","channel","benefit","renewal","yr","amount",
    "fp_career","fp_age","fp_cohort","cust_age","cust_life","cust_income",
    "branch","fp_id","contract_id","prm"]

ctrl_map = {"사망":"uncontrol","진단":"uncontrol","입원":"control","수술":"control","실손":"control"}
data["benefit_ctrl"] = data["benefit"].map(ctrl_map)
data["log_amount"] = np.log(data["amount"])

# FP-level 변수가 진짜 FP단위인지 확인
fp_attr_check = data.groupby("fp_id").agg(
    channel_n=("channel","nunique"),
    branch_n=("branch","nunique"),
    career_n=("fp_career","nunique"),
    age_n=("fp_age","nunique"),
    cohort_n=("fp_cohort","nunique"))
print("="*78)
print("⚠️  FP단위 속성 검증 (FP당 unique 수가 1이면 FP-level 변수)")
print("="*78)
print(f"{fp_attr_check.describe().loc[['min','max']].T.to_string()}")

# 결과: max=1이면 완전 FP-level → FP_ID random과 confounding
fp_level_vars = []
row_level_vars = []
for col, label in [("channel","모집채널"),("branch","영업소ID"),
                   ("fp_career","FP위촉전경력"),("fp_age","FP연령대"),
                   ("fp_cohort","FP위촉코호트")]:
    if fp_attr_check[col.split("_")[0]+"_n" if col!="branch" else "branch_n"].max() == 1 if False else True:
        # actually compute properly
        pass

# 정확한 판정
for col in ["channel","branch","fp_career","fp_age","fp_cohort"]:
    max_uniq = data.groupby("fp_id")[col].nunique().max()
    if max_uniq == 1:
        fp_level_vars.append(col)
    else:
        row_level_vars.append(col)

print(f"\n  FP-level 변수 (FP당 1값): {fp_level_vars}")
print(f"  Row-level 변수 (FP내 변동): {row_level_vars}")

for c in ["channel","benefit","renewal","yr","fp_career","fp_age","fp_cohort",
          "cust_age","cust_life","cust_income","branch","benefit_ctrl"]:
    data[c] = data[c].astype("category")

# ===========================================================================
# Model A — Row-level LMM  (FP-level 변수 제외, FP_ID는 random)
# ===========================================================================
print("\n" + "="*78)
print("🅰️  Model A: Row-level LMM  (FP_ID random, FP-level 변수는 모두 random에 흡수)")
print("="*78)

formula_A = ("y ~ C(benefit) + C(renewal) + C(yr) + log_amount + "
             "C(cust_age) + C(cust_life) + C(cust_income)")
mdA = smf.mixedlm(formula_A, data=data, groups=data["fp_id"], re_formula="1"
                 ).fit(reml=True, method="lbfgs", maxiter=2000)
print(f"수렴: {mdA.converged}  /  -2LL: {-2*mdA.llf:.2f}  /  fixed params: {len(mdA.fe_params)}")

beta = mdA.fe_params.values; n_fe = len(beta)
cov_fe = mdA.cov_params().values[:n_fe, :n_fe]
fe_names = list(mdA.fe_params.index)

def wald_omnibus(model_results, term_cols):
    fe = list(model_results.fe_params.index)
    n = len(fe)
    cov = model_results.cov_params().values[:n,:n]
    b = model_results.fe_params.values
    idx = [fe.index(c) for c in term_cols]
    R = np.zeros((len(idx), n))
    for i,j in enumerate(idx): R[i,j]=1.0
    Rb = R @ b
    chi2 = float(Rb @ np.linalg.pinv(R @ cov @ R.T) @ Rb)
    p = float(1 - stats.chi2.cdf(chi2, df=len(idx)))
    return chi2, len(idx), p

terms_A = {
    "급부 (5)":             [n for n in fe_names if n.startswith("C(benefit)")],
    "갱신여부 (2)":         [n for n in fe_names if n.startswith("C(renewal)")],
    "경과연차 (3)":         [n for n in fe_names if n.startswith("C(yr)")],
    "가입금액 (연속,log)":  ["log_amount"],
    "고객연령대 (5)":       [n for n in fe_names if n.startswith("C(cust_age)")],
    "고객라이프스테이지(5)":[n for n in fe_names if n.startswith("C(cust_life)")],
    "고객소득 (5)":         [n for n in fe_names if n.startswith("C(cust_income)")],
}
results_A = []
for term, cols in terms_A.items():
    if cols:
        chi2, dft, pv = wald_omnibus(mdA, cols)
        results_A.append((term, dft, chi2, pv))

# 급부통제그룹 단변량 LMM (with cust controls)
md_bc = smf.mixedlm("y ~ C(benefit_ctrl)", data=data,
                    groups=data["fp_id"], re_formula="1"
                    ).fit(reml=True, method="lbfgs", maxiter=2000)
chi2_bc, _, p_bc = wald_omnibus(md_bc, [n for n in md_bc.fe_params.index if "benefit_ctrl" in n])
results_A.append(("급부통제그룹(2) ※단변량", 1, chi2_bc, p_bc))

print(f"\n[Model A 결과 — 8개 row-level 변수]")
print(f"{'변수':<24} {'df':>4} {'Wald χ²':>11} {'p-value':>13} {'유의':>5}")
print("─"*60)
for term, dft, chi2, pv in sorted(results_A, key=lambda x: x[3]):
    sig = "***" if pv<0.001 else ("**" if pv<0.01 else ("*" if pv<0.05 else "n.s."))
    pv_s = f"{pv:.2e}" if pv<0.001 else f"{pv:.4f}"
    print(f"{term:<24} {dft:>4} {chi2:>11.3f} {pv_s:>13} {sig:>5}")

# 분산성분
v_fp = float(mdA.cov_re.iloc[0,0])
v_re = float(mdA.scale)
tot = v_fp + v_re
print(f"\n[Model A 분산성분]")
print(f"  FP_ID  분산: {v_fp:.5f} ({v_fp/tot*100:.2f}%)")
print(f"  잔차   분산: {v_re:.5f} ({v_re/tot*100:.2f}%)")
print(f"  ICC(FP) = {v_fp/tot:.4f}")

# ===========================================================================
# Model B — FP-level OLS (FP당 1행으로 집계)
# ===========================================================================
print("\n" + "="*78)
print("🅱️  Model B: FP-level OLS  (위험보험료 가중평균으로 FP당 1행 집계)")
print("="*78)

# 가중평균 손익률
def wmean(g):
    w = g["prm"].values
    return np.average(g["y"].values, weights=w) if w.sum()>0 else g["y"].mean()

fp_df = data.groupby("fp_id").apply(
    lambda g: pd.Series({
        "y": wmean(g),
        "n_obs": len(g),
        "channel": g["channel"].iloc[0],
        "branch": g["branch"].iloc[0],
        "fp_career": g["fp_career"].iloc[0],
        "fp_age": g["fp_age"].iloc[0],
        "fp_cohort": g["fp_cohort"].iloc[0],
    })
).reset_index()

print(f"FP-level 데이터: {len(fp_df)}행 (FP 1인 = 1행)")

# 모든 5개 변수가 29 FP에 들어가면 자유도 부족 → 단변량으로 각각 검정
print(f"\n[Model B 결과 — 5개 FP-level 변수 (단변량 OLS, 가중치=관측치 수)]")
print(f"{'변수':<20} {'df':>4} {'F':>10} {'p-value':>13} {'유의':>5}")
print("─"*55)
results_B = []
for var, label, n_lvl in [
    ("channel","모집채널 (4)",4), ("branch","영업소ID (8)",8),
    ("fp_career","FP위촉전경력 (3)",3), ("fp_age","FP연령대 (5)",5),
    ("fp_cohort","FP위촉코호트 (5)",5)]:
    fp_df[var] = fp_df[var].astype("category")
    fml = f"y ~ C({var})"
    m = smf.wls(fml, data=fp_df, weights=fp_df["n_obs"]).fit()
    at = anova_lm(m, typ=2)
    f = at.loc[f"C({var})","F"]
    pv = at.loc[f"C({var})","PR(>F)"]
    df_t = at.loc[f"C({var})","df"]
    sig = "***" if pv<0.001 else ("**" if pv<0.01 else ("*" if pv<0.05 else "n.s."))
    pv_s = f"{pv:.2e}" if pv<0.001 else f"{pv:.4f}"
    print(f"{label:<20} {int(df_t):>4} {f:>10.3f} {pv_s:>13} {sig:>5}")
    results_B.append((label, int(df_t), f, pv))

# ===========================================================================
# 최종 통합표
# ===========================================================================
print("\n" + "="*78)
print("🏁 통합 13개 변수 omnibus 결과")
print("="*78)

all_results = []
# Model A에서 7개 + 급부통제그룹
for term, dft, stat, pv in results_A:
    all_results.append((term, "LMM(Row)", dft, stat, pv))
# Model B에서 5개
for term, dft, stat, pv in results_B:
    all_results.append((term, "WLS(FP)", dft, stat, pv))

print(f"\n{'#':>3} {'변수':<24} {'분석':>10} {'df':>4} {'통계량':>10} {'p-value':>13} {'유의':>5} Bonf")
print("─"*78)
alpha_b = 0.05/13
sig_n = bonf_n = 0
for i,(term, model, dft, stat, pv) in enumerate(sorted(all_results, key=lambda x: x[4]), 1):
    sig = "***" if pv<0.001 else ("**" if pv<0.01 else ("*" if pv<0.05 else "n.s."))
    bonf = "✅" if pv<alpha_b else "❌"
    pv_s = f"{pv:.2e}" if pv<0.001 else f"{pv:.4f}"
    if pv<0.05: sig_n+=1
    if pv<alpha_b: bonf_n+=1
    print(f"{i:>3} {term:<24} {model:>10} {dft:>4} {stat:>10.3f} {pv_s:>13} {sig:>5}  {bonf}")
print("─"*78)
print(f"α=0.05 유의: {sig_n}/13   |   Bonferroni 보정 후: {bonf_n}/13")

# ANOVA 비교
print("\n" + "="*78)
print("🅾️  대조: 동일 변수를 일반 ANOVA(독립성 가정)로 검정한 결과")
print("="*78)

# 13개 변수를 모두 row-level OLS로 한 번에
formula_full = ("y ~ C(channel) + C(benefit) + C(renewal) + C(yr) + log_amount + "
                "C(fp_career) + C(fp_age) + C(fp_cohort) + "
                "C(cust_age) + C(cust_life) + C(cust_income) + C(branch)")
ols = smf.ols(formula_full, data=data).fit()
at_full = anova_lm(ols, typ=2)

name_map = [
    ("C(channel)","모집채널 (4)"),("C(benefit)","급부 (5)"),
    ("C(renewal)","갱신여부 (2)"),("C(yr)","경과연차 (3)"),
    ("log_amount","가입금액 (연속,log)"),
    ("C(fp_career)","FP위촉전경력 (3)"),("C(fp_age)","FP연령대 (5)"),
    ("C(fp_cohort)","FP위촉코호트 (5)"),
    ("C(cust_age)","고객연령대 (5)"),("C(cust_life)","고객라이프스테이지(5)"),
    ("C(cust_income)","고객소득 (5)"),("C(branch)","영업소ID (8)"),
]

# 통합 결과 dict
final_p = {}
for term, _, _, _, pv in all_results:
    # normalize term name for matching
    final_p[term.split(" ")[0].split("(")[0].strip()] = pv

print(f"\n{'변수':<24} {'ANOVA p (Naive)':>18} {'올바른 p':>18}   결론변화")
print("─"*78)
for src, kr in name_map:
    p_naive = at_full.loc[src,"PR(>F)"] if src in at_full.index else np.nan
    # 올바른 p 매핑
    key = kr.split(" ")[0]
    p_correct = next((pv for t,_,_,_,pv in all_results if t.startswith(key)), np.nan)
    if np.isnan(p_correct): change = "-"
    elif (p_naive<0.05) and (p_correct>=0.05): change = "⚠️  유의→비유의 (가짜)"
    elif (p_naive>=0.05) and (p_correct<0.05): change = "🆙 비유의→유의"
    elif (p_naive<0.05): change = "동일(유의)"
    else: change = "동일(비유의)"
    pn_s = f"{p_naive:.2e}" if p_naive<0.001 else f"{p_naive:.4f}"
    pc_s = f"{p_correct:.2e}" if p_correct<0.001 else f"{p_correct:.4f}"
    print(f"{kr:<24} {pn_s:>18} {pc_s:>18}   {change}")
