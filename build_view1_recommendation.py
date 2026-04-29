import sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

# ====================================================================
# 1. 데이터 로드 (RL state 마트 + IQL 학습 결과)
# ====================================================================
sm = pd.read_excel("c:/Users/CHECK/Documents/손해율예측모델/개발단계/RL_State_Mart.xlsx",
                    sheet_name="01_RL_state_mart")
iql_res = pd.read_excel("c:/Users/CHECK/Documents/손해율예측모델/개발단계/IQL_offline_RL_results.xlsx",
                         sheet_name="03_전체_정책비교")

# Merge
merged = sm.merge(
    iql_res[["평가기준월","fp_group_v2","IQL_action","behavior_action","IQL_minus_behavior"]],
    on=["평가기준월","fp_group_v2"], how="left")

print("="*82)
print(f"📂 통합 데이터: {len(merged):,}행 / FP군 {merged['fp_group_v2'].nunique()}개 / 평가기준월 {merged['평가기준월'].nunique()}개")
print("="*82)

# ====================================================================
# 2. Bootstrap CI 함수
# ====================================================================
def bootstrap_ci(values, n=2000, ci=0.95, seed=42):
    """평균에 대한 bootstrap 신뢰구간"""
    rng = np.random.RandomState(seed)
    values = np.asarray(values)
    values = values[~np.isnan(values)]
    if len(values) < 3: return np.nan, np.nan, np.nan
    boots = np.array([values[rng.randint(0, len(values), len(values))].mean() for _ in range(n)])
    lo, hi = np.quantile(boots, [(1-ci)/2, 1-(1-ci)/2])
    return values.mean(), lo, hi

# ====================================================================
# 3. FP군별 통합 집계
# ====================================================================
print("\n[Stage 1] FP군별 시계열 통합 집계 + Bootstrap CI 계산")

rows = []
total_profit_all = merged["fp_group_profit_amount"].sum()

for fpg, g in merged.groupby("fp_group_v2"):
    # 메타
    parts = fpg.split("_")
    채널 = parts[0]; 경력 = parts[1]; 연령 = parts[2]; 코호트 = parts[3]

    n_obs = len(g)
    n_transitions = g["IQL_minus_behavior"].notna().sum()

    # 비중 / 손익
    avg_weight = g["fp_group_weight_premium"].mean()
    cum_profit = g["fp_group_profit_amount"].sum()
    cum_profit_share = cum_profit / total_profit_all if total_profit_all>0 else 0
    avg_profit_rate = g["fp_group_profit_rate"].mean()
    avg_loss_ratio = g["fp_group_loss_ratio"].mean()
    avg_high_risk = g["fp_group_high_risk_ratio"].mean()

    # 행동 비교 (Bootstrap)
    behavior_arr = g["behavior_action"].dropna().values
    iql_arr = g["IQL_action"].dropna().values
    delta_arr = g["IQL_minus_behavior"].dropna().values

    b_mean, b_lo, b_hi = bootstrap_ci(behavior_arr)
    i_mean, i_lo, i_hi = bootstrap_ci(iql_arr)
    d_mean, d_lo, d_hi = bootstrap_ci(delta_arr)

    rows.append({
        "FP군": fpg,
        "채널": 채널, "경력": 경력, "연령대": 연령, "코호트": 코호트,
        # 표본 크기
        "관측월수": n_obs,
        "유효_transition": int(n_transitions),
        # 비중·손익
        "평균_비중": avg_weight,
        "누적_손익_원": int(cum_profit),
        "누적_손익_비중": cum_profit_share,
        "평균_손익률": avg_profit_rate,
        "평균_손해율": avg_loss_ratio,
        "평균_고위험비중": avg_high_risk,
        # Behavior action
        "Behavior_avg": b_mean,
        "Behavior_CI_lo": b_lo,
        "Behavior_CI_hi": b_hi,
        # IQL action
        "IQL_avg": i_mean,
        "IQL_CI_lo": i_lo,
        "IQL_CI_hi": i_hi,
        # Δ (IQL - Behavior) — 핵심
        "Δ_avg": d_mean,
        "Δ_CI_lo": d_lo,
        "Δ_CI_hi": d_hi,
        "Δ_signif": "✅" if (not np.isnan(d_lo) and (d_lo > 0 or d_hi < 0)) else "—",
    })

view = pd.DataFrame(rows)
print(f"   FP군 {len(view)}개 집계 완료")

# ====================================================================
# 4. 권고 분류
# ====================================================================
def classify(row):
    if pd.isna(row["Δ_CI_lo"]):
        return "❓ 표본부족"
    if row["Δ_CI_lo"] > 0.05:
        return "🔼🔼 적극 확대"
    if row["Δ_CI_lo"] > 0.01:
        return "🔼 점진 확대"
    if row["Δ_CI_hi"] < -0.05:
        return "🔽🔽 적극 축소"
    if row["Δ_CI_hi"] < -0.01:
        return "🔽 점진 축소"
    return "➡️ 유지"

view["권고"] = view.apply(classify, axis=1)

# ====================================================================
# 5. 우선순위 점수
# ====================================================================
# Score = |Δ_avg| × 누적_손익_비중 × signif_factor
# 직관: 정책 차이가 크고, 회사 손익에 영향 크고, 통계 유의한 그룹 우선
view["정책차이_절대값"] = view["Δ_avg"].abs()
view["우선순위_score"] = (view["정책차이_절대값"].fillna(0) *
                          view["누적_손익_비중"].fillna(0) *
                          (view["Δ_signif"]=="✅").astype(float).replace(0, 0.3))
view = view.sort_values("우선순위_score", ascending=False).reset_index(drop=True)
view["우선순위"] = view.index + 1

# ====================================================================
# 6. 출력 — 최종 표
# ====================================================================
print("\n" + "="*82)
print("🎯 View 1 — FP군 통합 권고 표 (우선순위순)")
print("="*82)

display_cols = ["우선순위","FP군","평균_비중","누적_손익_비중",
                "평균_손익률","평균_고위험비중",
                "Behavior_avg","IQL_avg","Δ_avg","Δ_CI_lo","Δ_CI_hi","Δ_signif",
                "권고"]

# 포맷팅 출력
view_disp = view[display_cols].copy()
print(view_disp.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# ====================================================================
# 7. 권고별 요약
# ====================================================================
print("\n" + "="*82)
print("📊 권고 분포")
print("="*82)
recommend_summary = view.groupby("권고").agg(
    그룹수=("FP군","count"),
    평균_누적손익비중=("누적_손익_비중","mean"),
    평균_Δ=("Δ_avg","mean"),
    평균_손익률=("평균_손익률","mean")).round(4)
print(recommend_summary.to_string())

# ====================================================================
# 8. Top 5 — 적극 액션 권장
# ====================================================================
print("\n" + "="*82)
print("⭐ Top 5 우선 의사결정 대상")
print("="*82)
top5 = view.head(5)
for i, r in top5.iterrows():
    direction = "확대" if r["Δ_avg"]>0 else "축소"
    print(f"\n   [{r['우선순위']}] {r['FP군']}  →  {r['권고']}")
    print(f"       비중 {r['평균_비중']*100:.1f}% / 누적손익비중 {r['누적_손익_비중']*100:+.2f}% / "
          f"손익률 {r['평균_손익률']:+.3f} / 고위험 {r['평균_고위험비중']*100:.1f}%")
    print(f"       Behavior: {r['Behavior_avg']:+.4f}  vs  IQL: {r['IQL_avg']:+.4f}  →  Δ {r['Δ_avg']:+.4f} "
          f"[CI {r['Δ_CI_lo']:+.4f}, {r['Δ_CI_hi']:+.4f}] {r['Δ_signif']}")
    print(f"       해석: 회사가 평균 {r['Behavior_avg']*100:+.1f}%p 변경 vs IQL 권장 {r['IQL_avg']*100:+.1f}%p "
          f"→ {direction} 방향으로 {abs(r['Δ_avg'])*100:.1f}%p 조정 시 가치 증가 예상")

# ====================================================================
# 9. 회사 차원 의사결정 시뮬레이션
# ====================================================================
print("\n" + "="*82)
print("💼 회사 차원 의사결정 시뮬레이션")
print("="*82)

# 권고 그룹별 비중 합 (현재)
view["confident_action"] = np.where(
    (view["Δ_avg"]>0) & (view["Δ_signif"]=="✅"), "확대대상",
    np.where((view["Δ_avg"]<0) & (view["Δ_signif"]=="✅"), "축소대상","유지/불확실"))

scenario = view.groupby("confident_action").agg(
    그룹수=("FP군","count"),
    현재_비중합=("평균_비중","sum"),
    누적손익_비중합=("누적_손익_비중","sum"),
    평균_손익률=("평균_손익률","mean")).round(4)
print(scenario.to_string())

# 가상 채용 100명 배분
print("\n   [가상 시나리오] 다음 분기 신규 위촉 100명을 IQL 권고 기반 배분")
expand = view[view["confident_action"]=="확대대상"].copy()
if len(expand) > 0:
    expand["배분_가중치"] = expand["Δ_avg"] * expand["누적_손익_비중"]
    if expand["배분_가중치"].sum() > 0:
        expand["배분_가중치"] /= expand["배분_가중치"].sum()
    expand["배분_인원"] = (expand["배분_가중치"] * 100).round().astype(int)
    print(expand[["FP군","Δ_avg","누적_손익_비중","배분_인원"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
else:
    print("   ⚠️ 확대 대상 그룹 없음 (모든 그룹이 축소 신호)")

# ====================================================================
# 10. 저장
# ====================================================================
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/View1_FP군_통합권고.xlsx"

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    view.to_excel(w, sheet_name="01_FP군_통합권고", index=False)
    recommend_summary.to_excel(w, sheet_name="02_권고분포")
    scenario.to_excel(w, sheet_name="03_액션그룹_요약")

    # 컬럼 사전
    col_dict = pd.DataFrame([
        {"컬럼": "우선순위", "의미": "정책차이 × 손익기여도 × 유의성 결합 순위 (1=최우선)"},
        {"컬럼": "FP군", "의미": "4축 (모집채널×FP경력×연령대×위촉코호트)"},
        {"컬럼": "관측월수", "의미": "이 FP군이 데이터에 등장한 평가기준월 수"},
        {"컬럼": "유효_transition", "의미": "(s,a,r,s') 학습 표본 수"},
        {"컬럼": "평균_비중", "의미": "전 시점 평균 위험보험료 기준 portfolio weight"},
        {"컬럼": "누적_손익_원", "의미": "전 기간 위험보험료 - 지급보험금"},
        {"컬럼": "누적_손익_비중", "의미": "전사 누적 손익에서 이 FP군이 차지하는 비율"},
        {"컬럼": "평균_손익률", "의미": "= 1 - 평균손해율"},
        {"컬럼": "평균_고위험비중", "의미": "GMM 고위험군 비중"},
        {"컬럼": "Behavior_avg", "의미": "회사가 historical로 취한 평균 Δweight"},
        {"컬럼": "IQL_avg", "의미": "IQL이 학습한 최적 평균 Δweight"},
        {"컬럼": "Δ_avg", "의미": "IQL - Behavior. 양수=IQL이 더 늘리라 권장"},
        {"컬럼": "Δ_CI_lo / hi", "의미": "Bootstrap 95% 신뢰구간 (n=2000)"},
        {"컬럼": "Δ_signif", "의미": "✅ = CI가 0을 포함하지 않음 (통계 유의)"},
        {"컬럼": "권고", "의미": "🔼적극확대 / 🔼점진확대 / ➡️유지 / 🔽점진축소 / 🔽적극축소 / ❓표본부족"},
        {"컬럼": "우선순위_score", "의미": "|Δ_avg| × 누적손익비중 × 유의성"},
    ])
    col_dict.to_excel(w, sheet_name="04_컬럼사전", index=False)

print(f"\n💾 저장: {out_path}")
print(f"   시트: 01_FP군_통합권고, 02_권고분포, 03_액션그룹_요약, 04_컬럼사전")
