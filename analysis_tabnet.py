import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix,
                              classification_report)
from pytorch_tabnet.tab_model import TabNetClassifier
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

# === 1. 데이터 로드 ===
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_GMM.xlsx"
df = pd.read_excel(PATH, sheet_name="mart_with_gmm")
ctrl_map = {"사망":"uncontrol","진단":"uncontrol","입원":"control","수술":"control","실손":"control"}
df["급부통제그룹"] = df["급부"].map(ctrl_map)
df["log_가입금액"] = np.log(df["가입금액"])

print("="*80)
print(f"📂 데이터: N={len(df):,}  /  계약={df['계약ID'].nunique():,}  /  high_risk={df['high_risk'].mean()*100:.1f}%")
print("="*80)

# === 2. Feature 정의 (누수 방지) ===
# 설계서 §6.4 금지: 첫청구일수, 90일/180일내청구, 지급보험금, 손해율, 위험률차손익률, 무청구여부
cat_features = [
    "모집채널","급부","급부통제그룹","FP위촉전경력","FP연령대","영업소ID",
    "고객연령대","고객라이프스테이지","고객소득","갱신여부","심사강도"
]
num_features = [
    "경과연차","log_가입금액","월리드배분건수","월신계약건수","월활동지수","FP위촉코호트"
]
features = cat_features + num_features
target = "high_risk"

print(f"\n🎯 Target: {target}  (positive ratio = {df[target].mean()*100:.2f}%)")
print(f"📐 Features ({len(features)}): cat={len(cat_features)}, num={len(num_features)}")

# === 3. Categorical encoding ===
encoders = {}
for c in cat_features:
    le = LabelEncoder()
    df[c+"_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

X_full = df[[c+"_enc" for c in cat_features] + num_features].values.astype(np.float32)
y_full = df[target].values.astype(np.int64)

cat_idxs = list(range(len(cat_features)))
cat_dims = [len(encoders[c].classes_) for c in cat_features]

print(f"\n[Categorical encoding 결과]")
for c, d in zip(cat_features, cat_dims):
    print(f"   {c:<22} → {d} classes")

# === 4. 계약ID 단위 train/test split (80/20) ===
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
groups = df["계약ID"].values
train_idx, test_idx = next(gss.split(X_full, y_full, groups=groups))

X_train, X_test = X_full[train_idx], X_full[test_idx]
y_train, y_test = y_full[train_idx], y_full[test_idx]

print(f"\n📊 분할 (계약ID 기반)")
print(f"   Train: {len(X_train):,} 행 ({df.iloc[train_idx]['계약ID'].nunique()}개 계약)  /  positive {y_train.mean()*100:.1f}%")
print(f"   Test:  {len(X_test):,} 행 ({df.iloc[test_idx]['계약ID'].nunique()}개 계약)  /  positive {y_test.mean()*100:.1f}%")

# Train 내 valid split (TabNet early stopping용)
gss_v = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_idx, vl_idx = next(gss_v.split(X_train, y_train, groups=df.iloc[train_idx]["계약ID"].values))
X_tr, X_vl = X_train[tr_idx], X_train[vl_idx]
y_tr, y_vl = y_train[tr_idx], y_train[vl_idx]

# === 5. TabNet 학습 ===
print("\n" + "="*80)
print("🤖 Model 1 — TabNet")
print("="*80)

# 클래스 가중치 (불균형 보정)
pos_weight = (y_tr==0).sum() / (y_tr==1).sum()
print(f"   class imbalance → positive weight = {pos_weight:.2f}")

tabnet = TabNetClassifier(
    cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=4,
    n_d=16, n_a=16, n_steps=4, gamma=1.3,
    lambda_sparse=1e-4,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    scheduler_params={"step_size":20, "gamma":0.9},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    mask_type="entmax",
    seed=SEED,
    verbose=10,
)

print("\n🏋️  TabNet 학습 시작...")
tabnet.fit(
    X_train=X_tr, y_train=y_tr,
    eval_set=[(X_vl, y_vl)],
    eval_name=["valid"],
    eval_metric=["auc"],
    max_epochs=200, patience=30,
    batch_size=256, virtual_batch_size=64,
    weights=1,  # auto class weighting
)

y_pred_proba_tn = tabnet.predict_proba(X_test)[:,1]
y_pred_tn = (y_pred_proba_tn >= 0.5).astype(int)

# === 6. Logistic Regression baseline ===
print("\n" + "="*80)
print("🤖 Model 2 — Logistic Regression (baseline)")
print("="*80)

# One-hot for LR
df_lr = pd.get_dummies(df[features].copy(), columns=cat_features, drop_first=True)
X_lr = df_lr.values.astype(np.float32)
X_lr_tr, X_lr_te = X_lr[train_idx], X_lr[test_idx]

lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)
lr.fit(X_lr_tr, y_train)
y_pred_proba_lr = lr.predict_proba(X_lr_te)[:,1]
y_pred_lr = (y_pred_proba_lr >= 0.5).astype(int)

# === 7. Gradient Boosting baseline ===
print("\n" + "="*80)
print("🤖 Model 3 — GradientBoosting (baseline)")
print("="*80)

gb = GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED)
gb.fit(X_train, y_train)
y_pred_proba_gb = gb.predict_proba(X_test)[:,1]
y_pred_gb = (y_pred_proba_gb >= 0.5).astype(int)

# === 8. 평가 ===
def eval_block(name, y_true, y_pred, y_proba):
    return {
        "Model": name,
        "AUC": roc_auc_score(y_true, y_proba),
        "Acc": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "TP": int(((y_pred==1)&(y_true==1)).sum()),
        "FP": int(((y_pred==1)&(y_true==0)).sum()),
        "FN": int(((y_pred==0)&(y_true==1)).sum()),
        "TN": int(((y_pred==0)&(y_true==0)).sum()),
    }

results = pd.DataFrame([
    eval_block("TabNet", y_test, y_pred_tn, y_pred_proba_tn),
    eval_block("LogisticRegression", y_test, y_pred_lr, y_pred_proba_lr),
    eval_block("GradientBoosting", y_test, y_pred_gb, y_pred_proba_gb),
])

print("\n" + "="*80)
print("🏁 모델 성능 비교 (테스트셋)")
print("="*80)
print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# === 9. TabNet feature importance ===
print("\n" + "="*80)
print("📐 Feature Importance")
print("="*80)

# TabNet
fi_tn = tabnet.feature_importances_
feat_names = [c+"_enc" for c in cat_features] + num_features
feat_display = cat_features + num_features
fi_df_tn = pd.DataFrame({"feature": feat_display, "TabNet": fi_tn})

# GB
fi_gb = gb.feature_importances_
fi_df_gb = pd.DataFrame({"feature": feat_display, "GradBoost": fi_gb})

# LR (절대값 계수, 표준화 안 했으므로 참고용)
lr_coef = pd.DataFrame({"feature": df_lr.columns, "LR_coef_abs": np.abs(lr.coef_[0])})
lr_top = lr_coef.sort_values("LR_coef_abs", ascending=False).head(15)

merged = fi_df_tn.merge(fi_df_gb, on="feature").sort_values("TabNet", ascending=False)
print(f"\n[TabNet vs GradientBoosting Importance]")
print(merged.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print(f"\n[Logistic Regression — |coef| Top 15]")
print(lr_top.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# === 10. Confusion matrix 자세히 ===
print("\n" + "="*80)
print("📊 Confusion Matrix (테스트셋)")
print("="*80)
for name, y_pred in [("TabNet", y_pred_tn), ("LR", y_pred_lr), ("GB", y_pred_gb)]:
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n[{name}]")
    print(f"             pred=0  pred=1")
    print(f"  true=0     {cm[0,0]:>5}   {cm[0,1]:>5}")
    print(f"  true=1     {cm[1,0]:>5}   {cm[1,1]:>5}")

# === 11. Threshold tuning (TabNet) ===
print("\n" + "="*80)
print("📐 TabNet — Threshold 별 성능 (Recall 우선 시 선택)")
print("="*80)
print(f"{'thr':>6} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'TP':>5} {'FP':>5}")
for thr in [0.2, 0.3, 0.4, 0.5, 0.6]:
    yp = (y_pred_proba_tn >= thr).astype(int)
    print(f"{thr:>6.2f} {accuracy_score(y_test,yp):>8.4f} "
          f"{precision_score(y_test,yp,zero_division=0):>8.4f} "
          f"{recall_score(y_test,yp,zero_division=0):>8.4f} "
          f"{f1_score(y_test,yp,zero_division=0):>8.4f} "
          f"{((yp==1)&(y_test==1)).sum():>5} {((yp==1)&(y_test==0)).sum():>5}")

# === 12. 결과 저장 ===
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/PredictionModel_HighRisk.xlsx"
test_df = df.iloc[test_idx].copy()
test_df["pred_TabNet"] = y_pred_tn
test_df["proba_TabNet"] = y_pred_proba_tn
test_df["pred_LR"] = y_pred_lr
test_df["proba_LR"] = y_pred_proba_lr
test_df["pred_GB"] = y_pred_gb
test_df["proba_GB"] = y_pred_proba_gb

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    results.to_excel(w, sheet_name="01_모델성능", index=False)
    merged.to_excel(w, sheet_name="02_FeatImportance", index=False)
    lr_top.to_excel(w, sheet_name="03_LR_TopCoef", index=False)
    test_df[["계약ID","주피보험자ID","급부","경과연차","high_risk",
             "pred_TabNet","proba_TabNet","pred_LR","proba_LR",
             "pred_GB","proba_GB"]].to_excel(w, sheet_name="04_test_predictions", index=False)

print(f"\n💾 저장: {out_path}")

# === 13. 핵심 인사이트 ===
print("\n" + "="*80)
print("💡 핵심 인사이트")
print("="*80)
best_model = results.loc[results["AUC"].idxmax(),"Model"]
best_auc = results["AUC"].max()
print(f"\n   1) 최고 AUC: {best_model} = {best_auc:.4f}")
print(f"   2) TabNet 상위 3개 feature: {merged.head(3)['feature'].tolist()}")
print(f"   3) GradientBoosting 상위 3개: {fi_df_gb.sort_values('GradBoost', ascending=False).head(3)['feature'].tolist()}")
print(f"   4) Test셋 high_risk 비중 = {y_test.mean()*100:.1f}% (positive baseline)")
