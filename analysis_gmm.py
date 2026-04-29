import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# === 1. 데이터 로드 ===
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_Input.xlsx"
df = pd.read_excel(PATH, sheet_name="mart_raw(Input)", header=[0,1])
df.columns = [c[0] for c in df.columns]

print("="*78)
print("📂 데이터 로드")
print(f"   N = {len(df):,}  /  손해율 평균 = {df['손해율'].mean():.4f}  /  분산 = {df['손해율'].var():.4f}")
print("="*78)

# === 2. Zero-inflation 분리 ===
mask_nc = (df["미청구여부"] == 1)
n_nc, n_pos = mask_nc.sum(), (~mask_nc).sum()
print(f"\n[Stage 1] Zero-inflation 분리")
print(f"   미청구군 (손해율=0): {n_nc:>5,}건 ({n_nc/len(df)*100:.2f}%)  → 자동 라벨링")
print(f"   청구군   (손해율>0): {n_pos:>5,}건 ({n_pos/len(df)*100:.2f}%)  → GMM 입력")

# 청구군 검증
loss_pos = df.loc[~mask_nc, "손해율"].values
print(f"\n   청구군 손해율 통계: min={loss_pos.min():.4f}  median={np.median(loss_pos):.4f}  "
      f"mean={loss_pos.mean():.4f}  max={loss_pos.max():.4f}  std={loss_pos.std():.4f}")

# === 3. BIC로 컴포넌트 수 선택 ===
print(f"\n[Stage 2] GMM 컴포넌트 수 선택 (BIC)")
print(f"   {'K':>3} {'BIC':>12} {'AIC':>12} {'LogLik':>12}  {'평균 손해율':>30}")
print("   " + "─"*75)

X = loss_pos.reshape(-1, 1)
bic_results = []
for k in range(1, 6):
    gmm_k = GaussianMixture(n_components=k, random_state=42, n_init=20,
                            covariance_type="full", reg_covar=1e-6).fit(X)
    bic = gmm_k.bic(X); aic = gmm_k.aic(X); ll = gmm_k.score(X)*len(X)
    means_str = ", ".join([f"{m:.3f}" for m in sorted(gmm_k.means_.flatten())])
    print(f"   {k:>3} {bic:>12.2f} {aic:>12.2f} {ll:>12.2f}  [{means_str}]")
    bic_results.append((k, bic, aic, gmm_k))

best_k = min(bic_results, key=lambda x: x[1])[0]
print(f"\n   ⭐ BIC 최저 K = {best_k}")

# 설계서는 정상군/고위험군 2-component (무청구는 별도) 가정 → K=2 강제
K_FINAL = 2
print(f"   → 설계서 §4.2 정합성: K={K_FINAL} 채택 (정상군 / 고위험군)")

# === 4. 최종 GMM 학습 ===
print(f"\n[Stage 3] 청구군에 GMM(K={K_FINAL}) 학습")
gmm = GaussianMixture(n_components=K_FINAL, random_state=42, n_init=50,
                       covariance_type="full", reg_covar=1e-6).fit(X)

means = gmm.means_.flatten()
stds = np.sqrt(gmm.covariances_.flatten())
weights = gmm.weights_
order = np.argsort(means)  # 낮은 mean이 정상군
print(f"   {'컴포넌트':<12} {'평균':>10} {'표준편차':>10} {'비중':>10}  {'라벨':>10}")
print("   " + "─"*60)
labels = ["정상군", "고위험군"]
for new_idx, orig_idx in enumerate(order):
    print(f"   원래 {orig_idx:>2}     {means[orig_idx]:>10.4f} {stds[orig_idx]:>10.4f} "
          f"{weights[orig_idx]:>10.4f}  {labels[new_idx]:>10}")

# 라벨 재정렬: 0=정상군 (낮은 mean), 1=고위험군
label_map = {orig: new for new, orig in enumerate(order)}
raw_labels = gmm.predict(X)
raw_probs = gmm.predict_proba(X)
mapped_labels = np.array([label_map[l] for l in raw_labels])
mapped_probs = raw_probs[:, order]  # column 0=정상, column 1=고위험

# === 5. 파생 컬럼 6개 생성 ===
print(f"\n[Stage 4] 파생 컬럼 6개 생성 (설계서 §4.3)")

# 인덱스 정렬 (원본 df 순서 보존)
idx_pos = df.index[~mask_nc]

df["risk_cluster"] = 0  # 0=무청구, 1=정상, 2=고위험
df.loc[idx_pos, "risk_cluster"] = mapped_labels + 1

df["risk_cluster_name"] = df["risk_cluster"].map({0:"무청구군", 1:"정상군", 2:"고위험군"})

df["prob_low_risk"] = 0.0
df["prob_normal"] = 0.0
df["prob_high_risk"] = 0.0
df.loc[mask_nc, "prob_low_risk"] = 1.0
df.loc[idx_pos, "prob_normal"] = mapped_probs[:, 0]
df.loc[idx_pos, "prob_high_risk"] = mapped_probs[:, 1]

df["high_risk"] = (df["risk_cluster"] == 2).astype(int)

# 검증
total_prob = df[["prob_low_risk","prob_normal","prob_high_risk"]].sum(axis=1)
print(f"   ✅ 확률 합계 검증: 평균={total_prob.mean():.4f}  (1.0이어야 정상)")

# 군집 요약
print(f"\n   {'군집':<12} {'N':>8} {'비중':>8} {'손해율 평균':>14} {'손해율 std':>14} {'위험률차손익률 평균':>22}")
print("   " + "─"*78)
for cl, name in [(0,"무청구군"),(1,"정상군"),(2,"고위험군")]:
    sub = df[df["risk_cluster"]==cl]
    print(f"   {name:<12} {len(sub):>8,} {len(sub)/len(df)*100:>7.2f}%"
          f" {sub['손해율'].mean():>14.4f} {sub['손해율'].std():>14.4f}"
          f" {sub['위험률차손익률'].mean():>22.4f}")

# === 6. 7개 핵심 변수 × 고위험군 비중 비교 ===
print(f"\n" + "="*78)
print(f"📐 [Stage 5] 7개 핵심 변수 × 군집 비중 분석 (Post-GMM, 설계서 §5)")
print(f"="*78)

key_vars = [
    ("경과연차",           "row"),
    ("고객연령대",         "row"),
    ("고객소득",           "row"),
    ("고객라이프스테이지", "row"),
    ("영업소ID",           "fp"),
    ("모집채널",           "fp"),
    ("FP위촉전경력",       "fp"),
]

# 각 변수별 cross-tab + chi-square
chi2_results = []
for var, level in key_vars:
    ct_count = pd.crosstab(df[var], df["risk_cluster_name"])
    # 컬럼 순서 강제 (무청구→정상→고위험)
    for col in ["무청구군","정상군","고위험군"]:
        if col not in ct_count.columns:
            ct_count[col] = 0
    ct_count = ct_count[["무청구군","정상군","고위험군"]]
    ct_pct = ct_count.div(ct_count.sum(axis=1), axis=0)

    chi2, p, dof, _ = stats.chi2_contingency(ct_count)
    chi2_results.append((var, level, chi2, dof, p, ct_count, ct_pct))

# Chi-square 요약 표
print(f"\n📊 변수별 군집 분포 차이 검정 (Chi-square)")
print(f"   {'변수':<22} {'타입':>6} {'df':>4} {'χ²':>10} {'p-value':>13} {'유의':>5}")
print("   " + "─"*68)
for var, level, chi2, dof, p, _, _ in sorted(chi2_results, key=lambda x: x[4]):
    sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "n.s."))
    p_s = f"{p:.2e}" if p<0.001 else f"{p:.4f}"
    print(f"   {var:<22} {level:>6} {dof:>4} {chi2:>10.2f} {p_s:>13} {sig:>5}")

# === 7. 변수별 상세 분포표 ===
print(f"\n" + "="*78)
print(f"📊 변수별 군집 비중 (행 정규화 %)")
print(f"="*78)

for var, level, chi2, dof, p, ct_count, ct_pct in chi2_results:
    print(f"\n──── {var}  (χ²={chi2:.2f}, p={p:.2e}) ────")
    out = pd.DataFrame({
        "N": ct_count.sum(axis=1),
        "무청구%": (ct_pct["무청구군"]*100).round(1),
        "정상%":   (ct_pct["정상군"]*100).round(1),
        "고위험%": (ct_pct["고위험군"]*100).round(1),
    })
    out = out.sort_values("고위험%", ascending=False)
    print(out.to_string())

# === 8. 결과 저장 ===
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_GMM.xlsx"
print(f"\n" + "="*78)
print(f"💾 결과 저장")
print(f"="*78)

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    # 원본 + 파생 6컬럼
    df.to_excel(w, sheet_name="mart_with_gmm", index=False)
    # 군집 요약
    summary = pd.DataFrame([
        {"cluster":0, "name":"무청구군", "N":int((df["risk_cluster"]==0).sum()),
         "loss_ratio_mean":0.0, "loss_ratio_std":0.0,
         "profit_rate_mean":1.0,
         "method":"deterministic (미청구여부=1)"},
        {"cluster":1, "name":"정상군", "N":int((df["risk_cluster"]==1).sum()),
         "loss_ratio_mean":float(df.loc[df["risk_cluster"]==1,"손해율"].mean()),
         "loss_ratio_std":float(df.loc[df["risk_cluster"]==1,"손해율"].std()),
         "profit_rate_mean":float(df.loc[df["risk_cluster"]==1,"위험률차손익률"].mean()),
         "method":f"GMM K=2, mean={means[order[0]]:.4f}"},
        {"cluster":2, "name":"고위험군", "N":int((df["risk_cluster"]==2).sum()),
         "loss_ratio_mean":float(df.loc[df["risk_cluster"]==2,"손해율"].mean()),
         "loss_ratio_std":float(df.loc[df["risk_cluster"]==2,"손해율"].std()),
         "profit_rate_mean":float(df.loc[df["risk_cluster"]==2,"위험률차손익률"].mean()),
         "method":f"GMM K=2, mean={means[order[1]]:.4f}"},
    ])
    summary.to_excel(w, sheet_name="cluster_summary", index=False)
    # Chi-square 결과
    chi_df = pd.DataFrame([
        {"variable":v, "level":l, "chi2":c, "df":d, "p_value":p}
        for v,l,c,d,p,_,_ in chi2_results
    ])
    chi_df.to_excel(w, sheet_name="chi2_test", index=False)
    # 변수별 cross-tab
    for var, _, _, _, _, ct_count, ct_pct in chi2_results:
        sheet_name = f"xtab_{var[:20]}"
        combined = pd.concat([ct_count.add_suffix("_N"), (ct_pct*100).round(2).add_suffix("_%")], axis=1)
        combined.to_excel(w, sheet_name=sheet_name)

print(f"   ✅ {out_path}")
print(f"   시트: mart_with_gmm, cluster_summary, chi2_test, xtab_각변수(7)")

# === 9. 최종 인사이트 요약 ===
print(f"\n" + "="*78)
print(f"💡 핵심 인사이트")
print(f"="*78)

high_risk_pct = (df["high_risk"]==1).mean()*100
print(f"\n   1) 전체 고위험군 비중 = {high_risk_pct:.1f}%  ({(df['high_risk']==1).sum():,}건)")
print(f"   2) GMM 컴포넌트 평균 격차 = {means[order[1]]-means[order[0]]:.4f}  "
      f"(정상군 {means[order[0]]:.3f} vs 고위험군 {means[order[1]]:.3f})")

# 변수별 고위험비중 max-min 격차
print(f"\n   3) 변수별 고위험군 비중 격차 (max - min):")
for var, level, chi2, dof, p, ct_count, ct_pct in sorted(chi2_results,
        key=lambda x: -(x[6]["고위험군"].max() - x[6]["고위험군"].min())):
    spread = (ct_pct["고위험군"].max() - ct_pct["고위험군"].min()) * 100
    max_lvl = ct_pct["고위험군"].idxmax()
    min_lvl = ct_pct["고위험군"].idxmin()
    print(f"      {var:<22} 격차={spread:>5.1f}%p   "
          f"최고: {str(max_lvl):<12}({ct_pct['고위험군'][max_lvl]*100:.1f}%)   "
          f"최저: {str(min_lvl):<12}({ct_pct['고위험군'][min_lvl]*100:.1f}%)")
