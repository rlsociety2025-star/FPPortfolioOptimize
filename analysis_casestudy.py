import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# === 데이터 로드 ===
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_GMM.xlsx"
df = pd.read_excel(PATH, sheet_name="mart_with_gmm")

ctrl_map = {"사망":"uncontrol","진단":"uncontrol","입원":"control","수술":"control","실손":"control"}
df["급부통제그룹"] = df["급부"].map(ctrl_map)

# === Focus group 정의 ===
G = {}
G["전체(베이스)"]        = df.copy()
G["AM채널"]             = df[df["모집채널"]=="AM"]
G["우수직장출신_전체"]    = df[df["FP위촉전경력"]=="우수직장"]
G["우수직장_40대"]       = df[(df["FP위촉전경력"]=="우수직장") & (df["FP연령대"]=="40대")]
G["BR_007"]            = df[df["영업소ID"]=="BR_007"]
G["FP_0024"]           = df[df["FP_ID"]=="FP_0024"]
G["FP_0025"]           = df[df["FP_ID"]=="FP_0025"]

# === 1. 그룹 헤드라인 비교 ===
print("="*86)
print("📌 1. 그룹별 헤드라인 — 손익 지표")
print("="*86)
hdr = []
for name, g in G.items():
    hdr.append({
        "그룹": name,
        "N": len(g),
        "평균_손해율": g["손해율"].mean(),
        "평균_손익률": g["위험률차손익률"].mean(),
        "고위험%": (g["risk_cluster"]==2).mean()*100,
        "정상%": (g["risk_cluster"]==1).mean()*100,
        "무청구%": (g["risk_cluster"]==0).mean()*100,
        "위험보험료_합": int(g["위험보험료"].sum()),
        "지급보험금_합": int(g["지급보험금"].sum()),
    })
hdr_df = pd.DataFrame(hdr)
hdr_df["순손익"] = hdr_df["위험보험료_합"] - hdr_df["지급보험금_합"]
print(hdr_df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# === 2. FP_ID 구성 (BR_007 / 우수직장 40대 분해) ===
print("\n" + "="*86)
print("📌 2. BR_007 영업소 / 우수직장 40대 — FP 구성")
print("="*86)
print("\n[BR_007 영업소의 FP 구성]")
br7 = G["BR_007"].groupby("FP_ID").agg(
    N=("손해율","count"),
    경력=("FP위촉전경력","first"),
    연령=("FP연령대","first"),
    코호트=("FP위촉코호트","first"),
    고위험비중=("high_risk","mean"),
    평균손해율=("손해율","mean"),
    평균손익률=("위험률차손익률","mean"),
).reset_index()
print(br7.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x,float) and abs(x)<10 else str(x)))

print("\n[우수직장 40대 FP 구성]")
ess40 = G["우수직장_40대"].groupby("FP_ID").agg(
    N=("손해율","count"),
    채널=("모집채널","first"),
    영업소=("영업소ID","first"),
    코호트=("FP위촉코호트","first"),
    고위험비중=("high_risk","mean"),
    평균손해율=("손해율","mean"),
).reset_index().sort_values("N", ascending=False)
print(ess40.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x,float) and abs(x)<10 else str(x)))

# === 3. 분포 비교 함수 ===
def cat_dist(groups, var, labels):
    rows = []
    for name in labels:
        g = groups[name]
        vc = g[var].value_counts(normalize=True).sort_index() * 100
        rows.append(vc.rename(name))
    return pd.DataFrame(rows).fillna(0).round(1)

def num_summary(groups, var, labels):
    rows = []
    for name in labels:
        g = groups[name]
        rows.append({
            "그룹": name,
            "N": len(g),
            "평균": g[var].mean(),
            "중앙값": g[var].median(),
            "Q25": g[var].quantile(0.25),
            "Q75": g[var].quantile(0.75),
            "최대": g[var].max(),
        })
    return pd.DataFrame(rows)

focus = ["전체(베이스)", "AM채널", "우수직장_40대", "BR_007", "FP_0024", "FP_0025"]

# === 4. 가입금액 비교 ===
print("\n" + "="*86)
print("📌 3. 가입금액 분포 (단위: 원)")
print("="*86)
amt = num_summary(G, "가입금액", focus)
print(amt.to_string(index=False, float_format=lambda x: f"{int(x):,}" if x==x and abs(x)>=1000 else str(x)))

# === 5. 고객 mix ===
print("\n" + "="*86)
print("📌 4. 고객 연령대 분포 (%)")
print("="*86)
print(cat_dist(G, "고객연령대", focus).to_string())

print("\n" + "="*86)
print("📌 5. 고객 라이프스테이지 분포 (%)")
print("="*86)
print(cat_dist(G, "고객라이프스테이지", focus).to_string())

print("\n" + "="*86)
print("📌 6. 고객 소득분위 분포 (%)")
print("="*86)
print(cat_dist(G, "고객소득", focus).to_string())

# === 6. 계약 속성 ===
print("\n" + "="*86)
print("📌 7. 급부 분포 (%)")
print("="*86)
print(cat_dist(G, "급부", focus).to_string())

print("\n" + "="*86)
print("📌 8. 급부통제그룹 분포 (%)")
print("="*86)
print(cat_dist(G, "급부통제그룹", focus).to_string())

print("\n" + "="*86)
print("📌 9. 경과연차 분포 (%)")
print("="*86)
print(cat_dist(G, "경과연차", focus).to_string())

print("\n" + "="*86)
print("📌 10. 갱신여부 분포 (%)")
print("="*86)
print(cat_dist(G, "갱신여부", focus).to_string())

# === 7. 영업환경 (심사강도, FP활동) ===
print("\n" + "="*86)
print("📌 11. 심사강도 분포 (%)")
print("="*86)
print(cat_dist(G, "심사강도", focus).to_string())

print("\n" + "="*86)
print("📌 12. FP 활동 지수 (월리드·월신계약·월활동지수)")
print("="*86)
for v in ["월리드배분건수","월신계약건수","월활동지수"]:
    print(f"\n[{v}]")
    print(num_summary(G, v, focus).to_string(index=False,
          float_format=lambda x: f"{x:.3f}" if x==x and abs(x)<100 else f"{int(x):,}"))

# === 8. 손해율 percentile 비교 ===
print("\n" + "="*86)
print("📌 13. 손해율 percentile 비교")
print("="*86)
qs = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
rows = []
for name in focus:
    g = G[name]
    row = {"그룹": name, "N": len(g)}
    for q in qs:
        row[f"P{int(q*100)}"] = g["손해율"].quantile(q)
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# === 9. 모집시점(가입월) 분포 ===
print("\n" + "="*86)
print("📌 14. 가입연도 분포 (%)")
print("="*86)
df["가입연도"] = df["가입월"].astype(str).str[:4]
for name in focus:
    G[name] = G[name].assign(가입연도=G[name]["가입월"].astype(str).str[:4])
print(cat_dist(G, "가입연도", focus).to_string())

# === 10. 첫청구까지 평균 일수 ===
print("\n" + "="*86)
print("📌 15. 청구 발생 패턴")
print("="*86)
rows = []
for name in focus:
    g = G[name]
    has_claim = g["첫청구일자"].notna()
    if has_claim.sum() > 0:
        days = (pd.to_datetime(g.loc[has_claim,"첫청구일자"]) -
                pd.to_datetime(g.loc[has_claim,"최초계약일자"])).dt.days
        rows.append({
            "그룹": name, "N": len(g), "청구건수": has_claim.sum(),
            "청구비율%": has_claim.mean()*100,
            "첫청구_평균일수": days.mean(),
            "첫청구_중앙값": days.median(),
            "90일내청구%": (days<=90).mean()*100,
            "180일내청구%": (days<=180).mean()*100,
        })
    else:
        rows.append({"그룹": name, "N": len(g), "청구건수": 0,
            "청구비율%": 0, "첫청구_평균일수": np.nan, "첫청구_중앙값": np.nan,
            "90일내청구%": 0, "180일내청구%": 0})
print(pd.DataFrame(rows).to_string(index=False,
       float_format=lambda x: f"{x:.1f}" if x==x else "n/a"))

# === 11. 차이 요약: 베이스 vs BR_007 ===
print("\n" + "="*86)
print("📌 16. 베이스라인 대비 BR_007 — 차이 큰 차원 Top")
print("="*86)
base = G["전체(베이스)"]
br = G["BR_007"]
diffs = []

# Categorical
for var in ["고객연령대","고객라이프스테이지","고객소득","급부","급부통제그룹",
            "경과연차","심사강도","가입연도"]:
    base_pct = base[var].value_counts(normalize=True)*100
    br_pct = br[var].value_counts(normalize=True)*100
    for lvl in base_pct.index.union(br_pct.index):
        b = base_pct.get(lvl, 0); r = br_pct.get(lvl, 0)
        diffs.append({"차원": var, "수준": str(lvl),
                      "베이스%": b, "BR_007%": r, "격차(p)": r-b})

# Numerical (z-score 계산)
for var in ["가입금액","위험보험료","월리드배분건수","월신계약건수","월활동지수"]:
    b_mean = base[var].mean(); b_std = base[var].std()
    r_mean = br[var].mean()
    z = (r_mean - b_mean) / b_std if b_std>0 else 0
    diffs.append({"차원": var+"(평균)", "수준": "z-score",
                  "베이스%": b_mean, "BR_007%": r_mean, "격차(p)": z})

dd = pd.DataFrame(diffs)
dd["abs"] = dd["격차(p)"].abs()
print("\n[격차 |Δ| 절대값 Top 15]")
print(dd.sort_values("abs", ascending=False).head(15).drop("abs", axis=1)
      .to_string(index=False, float_format=lambda x: f"{x:.2f}" if x==x else "n/a"))

# === 12. 결론 narrative ===
print("\n" + "="*86)
print("💡 17. 결론 narrative")
print("="*86)

br_amt = G["BR_007"]["가입금액"].mean()
base_amt = base["가입금액"].mean()
br_60p = (G["BR_007"]["고객연령대"]=="60대+").mean()*100
base_60p = (base["고객연령대"]=="60대+").mean()*100
br_yr3 = (G["BR_007"]["경과연차"]==3).mean()*100
base_yr3 = (base["경과연차"]==3).mean()*100
br_strict = (G["BR_007"]["심사강도"]=="strict").mean()*100
base_strict = (base["심사강도"]=="strict").mean()*100

print(f"""
   1) 가입금액: BR_007 평균 {br_amt:,.0f}원  vs 전체 {base_amt:,.0f}원  ({br_amt/base_amt-1:+.1%})
   2) 고객 60대+ 비중: BR_007 {br_60p:.1f}%  vs 전체 {base_60p:.1f}%  (Δ={br_60p-base_60p:+.1f}p)
   3) 경과연차 3년차 비중: BR_007 {br_yr3:.1f}%  vs 전체 {base_yr3:.1f}%  (Δ={br_yr3-base_yr3:+.1f}p)
   4) 심사강도 strict 비중: BR_007 {br_strict:.1f}%  vs 전체 {base_strict:.1f}%  (Δ={br_strict-base_strict:+.1f}p)
""")

# 저장
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/CaseStudy_BR007.xlsx"
with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    hdr_df.to_excel(w, sheet_name="01_헤드라인", index=False)
    br7.to_excel(w, sheet_name="02_BR007_FP구성", index=False)
    ess40.to_excel(w, sheet_name="03_우수직장40대_FP", index=False)
    amt.to_excel(w, sheet_name="04_가입금액", index=False)
    cat_dist(G, "고객연령대", focus).to_excel(w, sheet_name="05_고객연령대")
    cat_dist(G, "고객라이프스테이지", focus).to_excel(w, sheet_name="06_라이프스테이지")
    cat_dist(G, "고객소득", focus).to_excel(w, sheet_name="07_고객소득")
    cat_dist(G, "급부", focus).to_excel(w, sheet_name="08_급부")
    cat_dist(G, "급부통제그룹", focus).to_excel(w, sheet_name="09_통제그룹")
    cat_dist(G, "경과연차", focus).to_excel(w, sheet_name="10_경과연차")
    cat_dist(G, "심사강도", focus).to_excel(w, sheet_name="11_심사강도")
    cat_dist(G, "가입연도", focus).to_excel(w, sheet_name="12_가입연도")
    dd.sort_values("abs", ascending=False).drop("abs",axis=1).to_excel(w, sheet_name="13_격차Top", index=False)
print(f"\n💾 저장: {out_path}")
