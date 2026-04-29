import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.pretraining import TabNetPretrainer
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

cat_features = ["모집채널","급부","급부통제그룹","FP위촉전경력","FP연령대","영업소ID",
                "고객연령대","고객라이프스테이지","고객소득","갱신여부","심사강도"]
num_features = ["경과연차","log_가입금액","월리드배분건수","월신계약건수","월활동지수","FP위촉코호트"]
features = cat_features + num_features
target = "high_risk"

# Encoding
encoders = {}
for c in cat_features:
    le = LabelEncoder()
    df[c+"_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

X_full = df[[c+"_enc" for c in cat_features] + num_features].values.astype(np.float32)
y_full = df[target].values.astype(np.int64)

cat_idxs = list(range(len(cat_features)))
cat_dims = [len(encoders[c].classes_) for c in cat_features]

# 계약 단위 split
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
groups = df["계약ID"].values
train_idx, test_idx = next(gss.split(X_full, y_full, groups=groups))
X_train, X_test = X_full[train_idx], X_full[test_idx]
y_train, y_test = y_full[train_idx], y_full[test_idx]

gss_v = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_idx, vl_idx = next(gss_v.split(X_train, y_train, groups=df.iloc[train_idx]["계약ID"].values))
X_tr, X_vl = X_train[tr_idx], X_train[vl_idx]
y_tr, y_vl = y_train[tr_idx], y_train[vl_idx]

print("="*80)
print(f"📊 N_train={len(X_train)}  /  N_test={len(X_test)}  /  test positive={y_test.mean()*100:.1f}%")
print("="*80)

# === 2. TabNet Pretraining (자기지도 학습) ===
print("\n🧪 TabNet Pre-training (자기지도 reconstruction)")
pretrainer = TabNetPretrainer(
    cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
    n_d=8, n_a=8, n_steps=3, gamma=1.5,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=1e-2),
    mask_type="entmax",
    seed=SEED, verbose=20,
)
pretrainer.fit(
    X_train=X_tr, eval_set=[X_vl],
    max_epochs=100, patience=20,
    batch_size=128, virtual_batch_size=32,
    pretraining_ratio=0.5,
)

# === 3. TabNet Classifier (pretrained 가중치 활용) ===
print("\n🤖 TabNet Classifier 학습 (smaller network + pretrained init)")
tabnet = TabNetClassifier(
    cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
    n_d=8, n_a=8, n_steps=3, gamma=1.5,
    lambda_sparse=1e-3,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=5e-3),
    scheduler_params={"step_size":30, "gamma":0.9},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    mask_type="entmax",
    seed=SEED, verbose=20,
)
tabnet.fit(
    X_train=X_tr, y_train=y_tr,
    eval_set=[(X_vl, y_vl)],
    eval_name=["valid"], eval_metric=["auc"],
    max_epochs=300, patience=50,
    batch_size=128, virtual_batch_size=32,
    weights=1,
    from_unsupervised=pretrainer,
)

y_proba_tn = tabnet.predict_proba(X_test)[:,1]
y_pred_tn = (y_proba_tn >= 0.5).astype(int)

# === 4. Baselines ===
print("\n🤖 Baselines (LR, GB)")
df_lr = pd.get_dummies(df[features].copy(), columns=cat_features, drop_first=True)
X_lr = df_lr.values.astype(np.float32)
X_lr_tr, X_lr_te = X_lr[train_idx], X_lr[test_idx]

lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)
lr.fit(X_lr_tr, y_train)
y_proba_lr = lr.predict_proba(X_lr_te)[:,1]
y_pred_lr = (y_proba_lr >= 0.5).astype(int)

gb = GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED)
gb.fit(X_train, y_train)
y_proba_gb = gb.predict_proba(X_test)[:,1]
y_pred_gb = (y_proba_gb >= 0.5).astype(int)

# === 5. 평가 ===
def eval_block(name, y_true, y_pred, y_proba):
    return {
        "Model": name,
        "AUC": roc_auc_score(y_true, y_proba),
        "Acc": accuracy_score(y_true, y_pred),
        "Prec": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "TP": int(((y_pred==1)&(y_true==1)).sum()),
        "FP": int(((y_pred==1)&(y_true==0)).sum()),
        "FN": int(((y_pred==0)&(y_true==1)).sum()),
        "TN": int(((y_pred==0)&(y_true==0)).sum()),
    }

results = pd.DataFrame([
    eval_block("TabNet+Pretrain", y_test, y_pred_tn, y_proba_tn),
    eval_block("LogisticRegression", y_test, y_pred_lr, y_proba_lr),
    eval_block("GradientBoosting", y_test, y_pred_gb, y_proba_gb),
])

print("\n" + "="*80)
print("🏁 모델 성능 비교 (Test set)")
print("="*80)
print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# === 6. Threshold 별 ===
print("\n" + "="*80)
print("📐 모델별 Threshold 0.3 / 0.5 / 0.7 비교")
print("="*80)
print(f"{'Model':<22} {'thr':>5} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'TP':>4} {'FP':>4}")
for name, p in [("TabNet+Pretrain", y_proba_tn),("LR",y_proba_lr),("GB",y_proba_gb)]:
    for thr in [0.3, 0.5, 0.7]:
        yp = (p>=thr).astype(int)
        print(f"{name:<22} {thr:>5.2f} {accuracy_score(y_test,yp):>7.4f} "
              f"{precision_score(y_test,yp,zero_division=0):>7.4f} "
              f"{recall_score(y_test,yp,zero_division=0):>7.4f} "
              f"{f1_score(y_test,yp,zero_division=0):>7.4f} "
              f"{((yp==1)&(y_test==1)).sum():>4} {((yp==1)&(y_test==0)).sum():>4}")

# === 7. Feature Importance ===
print("\n" + "="*80)
print("📐 Feature Importance — 모델별 Top 8")
print("="*80)
feat_names = cat_features + num_features
fi_tn = pd.DataFrame({"feature":feat_names, "importance":tabnet.feature_importances_})
fi_gb = pd.DataFrame({"feature":feat_names, "importance":gb.feature_importances_})

print("\n[TabNet]")
print(fi_tn.sort_values("importance", ascending=False).head(8).to_string(index=False, float_format=lambda x:f"{x:.4f}"))
print("\n[GradientBoosting]")
print(fi_gb.sort_values("importance", ascending=False).head(8).to_string(index=False, float_format=lambda x:f"{x:.4f}"))

lr_coef = pd.DataFrame({"feature":df_lr.columns,"abs_coef":np.abs(lr.coef_[0]),"coef":lr.coef_[0]})
print("\n[LR — |coef| Top 10]")
print(lr_coef.sort_values("abs_coef", ascending=False).head(10).to_string(index=False, float_format=lambda x:f"{x:.4f}"))

# === 8. Confusion matrix ===
print("\n" + "="*80)
print("📊 Confusion Matrix (thr=0.5)")
print("="*80)
for name, yp in [("TabNet+Pretrain",y_pred_tn),("LR",y_pred_lr),("GB",y_pred_gb)]:
    cm = confusion_matrix(y_test, yp)
    print(f"\n[{name}]  pred=0 pred=1")
    print(f"  true=0   {cm[0,0]:>4}   {cm[0,1]:>4}")
    print(f"  true=1   {cm[1,0]:>4}   {cm[1,1]:>4}")

# === 9. 저장 ===
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/PredictionModel_HighRisk_v2.xlsx"
test_df = df.iloc[test_idx].copy()
test_df["pred_TabNet"] = y_pred_tn; test_df["proba_TabNet"] = y_proba_tn
test_df["pred_LR"] = y_pred_lr; test_df["proba_LR"] = y_proba_lr
test_df["pred_GB"] = y_pred_gb; test_df["proba_GB"] = y_proba_gb

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    results.to_excel(w, sheet_name="01_성능비교", index=False)
    fi_tn.merge(fi_gb, on="feature", suffixes=("_TabNet","_GB")).sort_values("importance_TabNet", ascending=False).to_excel(w, sheet_name="02_FeatImportance", index=False)
    lr_coef.sort_values("abs_coef", ascending=False).to_excel(w, sheet_name="03_LR_coef", index=False)
    test_df[["계약ID","주피보험자ID","급부","경과연차","high_risk",
             "pred_TabNet","proba_TabNet","pred_LR","proba_LR",
             "pred_GB","proba_GB"]].to_excel(w, sheet_name="04_predictions", index=False)
print(f"\n💾 저장: {out_path}")

# === 10. 요약 ===
print("\n" + "="*80)
print("💡 결론")
print("="*80)
best = results.loc[results["AUC"].idxmax()]
print(f"\n   🏆 최고 AUC: {best['Model']} = {best['AUC']:.4f}")
print(f"   📊 모델별 AUC: TabNet={results.iloc[0]['AUC']:.3f}, LR={results.iloc[1]['AUC']:.3f}, GB={results.iloc[2]['AUC']:.3f}")
top_tn = fi_tn.sort_values("importance", ascending=False).head(3)["feature"].tolist()
top_gb = fi_gb.sort_values("importance", ascending=False).head(3)["feature"].tolist()
print(f"   📐 TabNet top3: {top_tn}")
print(f"   📐 GB top3:     {top_gb}")
