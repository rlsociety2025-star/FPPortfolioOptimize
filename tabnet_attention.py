import sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager, rc

# 한글 폰트 처리 (Windows)
for f in ["Malgun Gothic","NanumGothic","AppleGothic","Arial Unicode MS"]:
    if any(f.lower() in name.lower() for name in (fnt.name for fnt in font_manager.fontManager.ttflist)):
        rc("font", family=f); break
plt.rcParams["axes.unicode_minus"] = False

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupShuffleSplit
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.pretraining import TabNetPretrainer

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

# ====================================================================
# 1. 데이터 로드 + 인코딩
# ====================================================================
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_GMM.xlsx"
df = pd.read_excel(PATH, sheet_name="mart_with_gmm")
ctrl_map = {"사망":"uncontrol","진단":"uncontrol","입원":"control","수술":"control","실손":"control"}
df["급부통제그룹"] = df["급부"].map(ctrl_map)
df["log_가입금액"] = np.log(df["가입금액"])

cat_features = ["모집채널","급부","급부통제그룹","FP위촉전경력","FP연령대","영업소ID",
                "고객연령대","고객라이프스테이지","고객소득","갱신여부","심사강도"]
num_features = ["경과연차","log_가입금액","월리드배분건수","월신계약건수","월활동지수","FP위촉코호트"]
features = cat_features + num_features
feat_display = cat_features + num_features

encoders = {}
for c in cat_features:
    le = LabelEncoder()
    df[c+"_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

X = df[[c+"_enc" for c in cat_features] + num_features].values.astype(np.float32)
y = df["high_risk"].values.astype(np.int64)
cat_idxs = list(range(len(cat_features)))
cat_dims = [len(encoders[c].classes_) for c in cat_features]

# 계약 분할
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_idx, te_idx = next(gss.split(X, y, groups=df["계약ID"].values))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
inner_tr, inner_vl = next(gss2.split(X[tr_idx], y[tr_idx], groups=df.iloc[tr_idx]["계약ID"].values))
X_tr, y_tr = X[tr_idx][inner_tr], y[tr_idx][inner_tr]
X_vl, y_vl = X[tr_idx][inner_vl], y[tr_idx][inner_vl]
X_te, y_te = X[te_idx], y[te_idx]

print("="*82)
print(f"📂 N_train={len(X_tr)}, N_valid={len(X_vl)}, N_test={len(X_te)}, "
      f"high_risk={y.mean()*100:.1f}%")
print("="*82)

# ====================================================================
# 2. TabNet 학습 (n_steps=3, attention 추출)
# ====================================================================
N_STEPS = 3
print(f"\n🤖 TabNet 학습 (n_steps={N_STEPS}, pretraining)")

pretrainer = TabNetPretrainer(
    cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
    n_d=8, n_a=8, n_steps=N_STEPS, gamma=1.5,
    optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=1e-2),
    mask_type="entmax", seed=SEED, verbose=0)
pretrainer.fit(X_train=X_tr, eval_set=[X_vl],
                max_epochs=80, patience=15,
                batch_size=128, virtual_batch_size=32,
                pretraining_ratio=0.5)

tabnet = TabNetClassifier(
    cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
    n_d=8, n_a=8, n_steps=N_STEPS, gamma=1.5, lambda_sparse=1e-3,
    optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=5e-3),
    scheduler_params={"step_size":30,"gamma":0.9},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    mask_type="entmax", seed=SEED, verbose=20)
tabnet.fit(X_train=X_tr, y_train=y_tr,
           eval_set=[(X_vl, y_vl)], eval_name=["valid"], eval_metric=["auc"],
           max_epochs=300, patience=40,
           batch_size=128, virtual_batch_size=32,
           weights=1, from_unsupervised=pretrainer)

print("\n   ✅ 학습 완료")

# ====================================================================
# 3. Attention Mask 추출
# ====================================================================
print("\n" + "="*82)
print("🔬 TabNet Attention Mask 추출 — explain()")
print("="*82)

# explain returns: explain_matrix (aggregated), masks (dict per step)
explain_matrix, masks = tabnet.explain(X_te)
# explain_matrix: (n_test, n_raw_features)
# masks[k]: (n_test, n_raw_features) — step k의 attention

print(f"   explain_matrix shape: {explain_matrix.shape}")
print(f"   masks keys (steps): {list(masks.keys())}")

# 컬럼 매핑: TabNet은 categorical을 임베딩하므로 raw input dim과 다를 수 있음
# explain은 raw input dim(17) 기준으로 반환
n_raw = len(feat_display)
print(f"   raw feature 수: {n_raw}")

# Step별 평균 attention (test set 전체 평균)
step_avg = {step: m.mean(axis=0) for step, m in masks.items()}
step_df = pd.DataFrame({f"step_{k}": v for k,v in step_avg.items()}, index=feat_display)
step_df["aggregate"] = explain_matrix.mean(axis=0)

print(f"\n[Step별 평균 attention — TabNet의 단계별 시선]")
print(step_df.round(4).to_string())

# ====================================================================
# 4. Heatmap — Step × Feature
# ====================================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw={"width_ratios":[3,1]})

# Heatmap: step × feature
heat_data = step_df.iloc[:, :-1].T  # rows=steps, cols=features
sns.heatmap(heat_data, annot=True, fmt=".3f", cmap="YlOrRd",
             xticklabels=feat_display, yticklabels=[f"Step {i+1}" for i in range(N_STEPS)],
             ax=axes[0], cbar_kws={"label":"평균 attention 강도"})
axes[0].set_title("TabNet Step별 Attention Mask (Test set 평균)\n각 단계가 어느 feature를 보는지", fontsize=12)
axes[0].set_xlabel(""); axes[0].set_ylabel("Decision Step")
axes[0].tick_params(axis="x", rotation=45)
for tl in axes[0].get_xticklabels(): tl.set_ha("right")

# Aggregate importance
agg = step_df["aggregate"].sort_values(ascending=True)
axes[1].barh(range(len(agg)), agg.values, color="steelblue")
axes[1].set_yticks(range(len(agg)))
axes[1].set_yticklabels(agg.index, fontsize=9)
axes[1].set_xlabel("누적 attention")
axes[1].set_title("전체 누적 importance", fontsize=12)
axes[1].grid(axis="x", alpha=0.3)

plt.tight_layout()
out_heatmap = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/tabnet_attention_heatmap.png"
plt.savefig(out_heatmap, dpi=120, bbox_inches="tight")
plt.close()
print(f"\n💾 Heatmap 저장: {out_heatmap}")

# ====================================================================
# 5. 클래스별 비교 (high_risk=1 vs high_risk=0)
# ====================================================================
print("\n" + "="*82)
print("📐 클래스별 Attention 차이 (고위험군 vs 정상군)")
print("="*82)

mask_pos = {k: m[y_te==1].mean(axis=0) for k,m in masks.items()}
mask_neg = {k: m[y_te==0].mean(axis=0) for k,m in masks.items()}

class_df_rows = []
for k in masks.keys():
    for fi, f in enumerate(feat_display):
        class_df_rows.append({
            "step": f"Step_{k+1}", "feature": f,
            "고위험": mask_pos[k][fi],
            "정상": mask_neg[k][fi],
            "차이(고위험-정상)": mask_pos[k][fi] - mask_neg[k][fi],
        })
class_df = pd.DataFrame(class_df_rows)

# 차이 큰 feature Top 10
diff_summary = class_df.groupby("feature").agg(
    high_risk_avg=("고위험","mean"),
    normal_avg=("정상","mean"),
    diff_max_abs=("차이(고위험-정상)", lambda x: x.abs().max())).sort_values("diff_max_abs", ascending=False)
diff_summary["격차_고-정"] = diff_summary["high_risk_avg"] - diff_summary["normal_avg"]
print(f"\n[Feature별 클래스 attention 격차 — 고위험 예측 시 더 보는 feature]")
print(diff_summary.round(4).to_string())

# 클래스별 heatmap
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
heat_pos = pd.DataFrame({f"Step {k+1}":v for k,v in mask_pos.items()}, index=feat_display).T
heat_neg = pd.DataFrame({f"Step {k+1}":v for k,v in mask_neg.items()}, index=feat_display).T

vmax = max(heat_pos.values.max(), heat_neg.values.max())
sns.heatmap(heat_pos, annot=True, fmt=".3f", cmap="Reds", vmin=0, vmax=vmax,
             ax=axes[0], cbar_kws={"label":"attention"})
axes[0].set_title("고위험군 (high_risk=1) Attention", fontsize=12)
axes[0].tick_params(axis="x", rotation=45)
for tl in axes[0].get_xticklabels(): tl.set_ha("right")

sns.heatmap(heat_neg, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=vmax,
             ax=axes[1], cbar_kws={"label":"attention"})
axes[1].set_title("정상군 (high_risk=0) Attention", fontsize=12)
axes[1].tick_params(axis="x", rotation=45)
for tl in axes[1].get_xticklabels(): tl.set_ha("right")

plt.tight_layout()
out_class = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/tabnet_attention_byclass.png"
plt.savefig(out_class, dpi=120, bbox_inches="tight")
plt.close()
print(f"\n💾 클래스별 heatmap 저장: {out_class}")

# ====================================================================
# 6. Sample-level inspection (BR_007 사례)
# ====================================================================
print("\n" + "="*82)
print("🔍 Sample-level — BR_007 영업소 케이스 attention")
print("="*82)

test_df_full = df.iloc[te_idx].reset_index(drop=True).copy()
test_df_full["high_risk_pred"] = tabnet.predict(X_te)
test_df_full["proba"] = tabnet.predict_proba(X_te)[:,1]

br7_idx_in_test = test_df_full[test_df_full["영업소ID"]=="BR_007"].index.tolist()
print(f"\n   BR_007 test 표본: {len(br7_idx_in_test)}건")

if len(br7_idx_in_test) > 0:
    # 평균 mask
    br7_pos_idx = [i for i in br7_idx_in_test if y_te[i]==1]
    if br7_pos_idx:
        br7_masks = {k: m[br7_pos_idx].mean(axis=0) for k,m in masks.items()}
        br7_agg = explain_matrix[br7_pos_idx].mean(axis=0)
        print(f"\n   BR_007 고위험 케이스 (n={len(br7_pos_idx)}) — 단계별 attention")
        br7_df = pd.DataFrame({f"step_{k+1}":v for k,v in br7_masks.items()}, index=feat_display)
        br7_df["agg"] = br7_agg
        print(br7_df.round(4).to_string())

# 일반 고위험 vs BR_007 고위험 비교
all_pos_idx = [i for i in range(len(y_te)) if y_te[i]==1 and i not in br7_idx_in_test]
if all_pos_idx and br7_idx_in_test:
    br7_pos_idx_only = [i for i in br7_idx_in_test if y_te[i]==1]
    if br7_pos_idx_only and all_pos_idx:
        all_agg = explain_matrix[all_pos_idx].mean(axis=0)
        br7_agg2 = explain_matrix[br7_pos_idx_only].mean(axis=0)
        comp = pd.DataFrame({
            "feature": feat_display,
            "BR_007_고위험": br7_agg2,
            "일반_고위험": all_agg,
            "차이": br7_agg2 - all_agg,
        }).sort_values("차이", ascending=False, key=lambda x: x.abs())
        print(f"\n[BR_007 vs 일반 고위험 — attention 차이 큰 feature Top 10]")
        print(comp.head(10).round(4).to_string(index=False))

# ====================================================================
# 7. Step별 attention 진화 시각화
# ====================================================================
fig, ax = plt.subplots(figsize=(13, 6))
for k in range(N_STEPS):
    ax.plot(range(len(feat_display)), step_df[f"step_{k}"].values,
            marker="o", label=f"Step {k+1}", linewidth=2, markersize=7)

ax.set_xticks(range(len(feat_display)))
ax.set_xticklabels(feat_display, rotation=45, ha="right")
ax.set_ylabel("평균 attention 강도")
ax.set_title("TabNet 단계별 Attention 진화 — 어느 단계에서 어느 feature를 강조하는가", fontsize=12)
ax.legend(loc="upper right")
ax.grid(alpha=0.3)
plt.tight_layout()
out_evol = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/tabnet_step_evolution.png"
plt.savefig(out_evol, dpi=120, bbox_inches="tight")
plt.close()
print(f"\n💾 Step 진화 그래프 저장: {out_evol}")

# ====================================================================
# 8. 결과 저장 (Excel)
# ====================================================================
out_xlsx = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/TabNet_Attention.xlsx"
with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
    step_df.to_excel(w, sheet_name="01_Step_평균attention")
    diff_summary.to_excel(w, sheet_name="02_클래스별_차이")
    if len(br7_idx_in_test) > 0 and br7_pos_idx_only:
        comp.to_excel(w, sheet_name="03_BR007_vs_일반", index=False)
        br7_df.to_excel(w, sheet_name="04_BR007_step별")
print(f"💾 Excel: {out_xlsx}")

# ====================================================================
# 9. 인사이트 해석
# ====================================================================
print("\n" + "="*82)
print("💡 TabNet Attention 해석")
print("="*82)

step_focus = {}
for k in range(N_STEPS):
    top3 = step_df[f"step_{k}"].nlargest(3)
    step_focus[k+1] = top3.index.tolist()

print(f"""
   [단계별 시선 분석]
   ─────────────────────────────────────────""")
for k, top in step_focus.items():
    print(f"   Step {k}: {' → '.join(top)}")

print(f"""
   [최종 누적 importance Top 5]""")
for f, v in step_df["aggregate"].nlargest(5).items():
    print(f"   {f:<22} {v:.4f}")

print(f"""
   [고위험 예측 시 추가로 보는 feature Top 3]""")
top_diff = diff_summary[diff_summary["격차_고-정"]>0].head(3)
for f, r in top_diff.iterrows():
    print(f"   {f:<22} 격차 {r['격차_고-정']:+.4f}  (고위험 {r['high_risk_avg']:.3f} vs 정상 {r['normal_avg']:.3f})")

print(f"""
   [TabNet의 sequential reasoning 의미]
   ─────────────────────────────────────────
   • Step 1 = 거시 시그널 포착 (가장 일반적인 분류 변수)
   • Step 2 = 1차 분류 후 세부 조건 추가 검사
   • Step 3 = edge case에 대한 미세 조정
   • 이 단계적 reasoning은 트리 모델의 split path와 유사하지만 end-to-end 학습됨
""")
