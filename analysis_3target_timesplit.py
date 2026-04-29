import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix,
                              mean_absolute_error, mean_squared_error, r2_score)
from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
from pytorch_tabnet.pretraining import TabNetPretrainer
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

# ====================================================================
# 1. 데이터 + Target 파생
# ====================================================================
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/손해율분석_mock데이터셋_v4_GMM.xlsx"
df = pd.read_excel(PATH, sheet_name="mart_with_gmm")

ctrl_map = {"사망":"uncontrol","진단":"uncontrol","입원":"control","수술":"control","실손":"control"}
df["급부통제그룹"] = df["급부"].map(ctrl_map)
df["log_가입금액"] = np.log(df["가입금액"])

# Target 1: high_risk (이미 존재)
# Target 2: risk_profit_rate (위험률차손익률, 연속)
df["risk_profit_rate"] = df["위험률차손익률"]

# Target 3: claim_within_90d (90일내청구, 이진)
df["최초계약일자"] = pd.to_datetime(df["최초계약일자"])
df["첫청구일자_dt"] = pd.to_datetime(df["첫청구일자"], errors="coerce")
df["days_to_first_claim"] = (df["첫청구일자_dt"] - df["최초계약일자"]).dt.days
df["claim_within_90d"] = ((df["days_to_first_claim"] <= 90) & df["days_to_first_claim"].notna()).astype(int)

# 시간 분할 키
df["마감연월_dt"] = pd.to_datetime(df["마감연월"].astype(str) + "-01")

print("="*84)
print("📂 3-Target 데이터 준비")
print("="*84)
print(f"   Target 1 (high_risk):       positive {df['high_risk'].mean()*100:.2f}%  ({df['high_risk'].sum()}/{len(df)})")
print(f"   Target 2 (risk_profit_rate): mean={df['risk_profit_rate'].mean():.4f}, std={df['risk_profit_rate'].std():.4f}, "
      f"range=[{df['risk_profit_rate'].min():.2f}, {df['risk_profit_rate'].max():.2f}]")
print(f"   Target 3 (claim_within_90d): positive {df['claim_within_90d'].mean()*100:.2f}%  "
      f"({df['claim_within_90d'].sum()}/{len(df)})  ⚠️ 매우 불균형")

# ====================================================================
# 2. Feature 정의 (누수 방지)
# ====================================================================
cat_features = ["모집채널","급부","급부통제그룹","FP위촉전경력","FP연령대","영업소ID",
                "고객연령대","고객라이프스테이지","고객소득","갱신여부","심사강도"]
num_features = ["경과연차","log_가입금액","월리드배분건수","월신계약건수","월활동지수","FP위촉코호트"]
features = cat_features + num_features
feat_display = cat_features + num_features

# Encoding (전체에서 fit, test도 동일 mapping)
encoders = {}
for c in cat_features:
    le = LabelEncoder()
    df[c+"_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

X_full = df[[c+"_enc" for c in cat_features] + num_features].values.astype(np.float32)
cat_idxs = list(range(len(cat_features)))
cat_dims = [len(encoders[c].classes_) for c in cat_features]

# ====================================================================
# 3. 시간 분할 (마감연월 < 2025-01 = train, ≥ 2025-01 = test)
# ====================================================================
SPLIT_DATE = pd.Timestamp("2025-01-01")
train_mask = df["마감연월_dt"] < SPLIT_DATE
test_mask  = df["마감연월_dt"] >= SPLIT_DATE
train_idx = np.where(train_mask)[0]
test_idx  = np.where(test_mask)[0]

# Train 내 valid (마감연월 2024 후반을 valid로)
train_dates = df.loc[train_mask, "마감연월_dt"]
VALID_CUTOFF = pd.Timestamp("2024-07-01")
valid_mask_inner = train_dates >= VALID_CUTOFF
tr_idx = train_idx[~valid_mask_inner.values]
vl_idx = train_idx[valid_mask_inner.values]

print(f"\n[시간 분할: 마감연월 < 2025-01 → train, ≥ 2025-01 → test]")
print(f"   Train: {len(tr_idx):>5}행  ({df.iloc[tr_idx]['마감연월_dt'].min().strftime('%Y-%m')} ~ "
      f"{df.iloc[tr_idx]['마감연월_dt'].max().strftime('%Y-%m')})")
print(f"   Valid: {len(vl_idx):>5}행  ({df.iloc[vl_idx]['마감연월_dt'].min().strftime('%Y-%m')} ~ "
      f"{df.iloc[vl_idx]['마감연월_dt'].max().strftime('%Y-%m')})")
print(f"   Test:  {len(test_idx):>5}행  ({df.iloc[test_idx]['마감연월_dt'].min().strftime('%Y-%m')} ~ "
      f"{df.iloc[test_idx]['마감연월_dt'].max().strftime('%Y-%m')})")

# Test set의 target distribution
print(f"\n[Test set target 분포]")
print(f"   high_risk:        {df.iloc[test_idx]['high_risk'].mean()*100:.2f}%")
print(f"   risk_profit_rate: mean={df.iloc[test_idx]['risk_profit_rate'].mean():.4f}")
print(f"   claim_within_90d: {df.iloc[test_idx]['claim_within_90d'].mean()*100:.2f}%")

X_tr = X_full[tr_idx]; X_vl = X_full[vl_idx]; X_te = X_full[test_idx]

# LR용 one-hot (전체 fit)
df_lr = pd.get_dummies(df[features].copy(), columns=cat_features, drop_first=True)
X_lr_full = df_lr.values.astype(np.float32)
X_lr_tr = X_lr_full[tr_idx]; X_lr_te = X_lr_full[test_idx]

# ====================================================================
# 4. 학습 함수
# ====================================================================
def train_classifier(target_name, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
                      X_lr_tr, X_lr_te, do_pretrain=True):
    print(f"\n{'─'*84}")
    print(f"🎯 Target: {target_name} (분류)")
    print(f"{'─'*84}")
    print(f"   Train positive: {y_tr.mean()*100:.2f}%  /  Test positive: {y_te.mean()*100:.2f}%")

    res = []
    fi = {}

    # Pretraining
    pretrainer = None
    if do_pretrain:
        pretrainer = TabNetPretrainer(
            cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
            n_d=8, n_a=8, n_steps=3, gamma=1.5,
            optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=1e-2),
            mask_type="entmax", seed=SEED, verbose=0)
        pretrainer.fit(X_train=X_tr, eval_set=[X_vl],
                        max_epochs=80, patience=15,
                        batch_size=128, virtual_batch_size=32,
                        pretraining_ratio=0.5)

    # TabNet
    tabnet = TabNetClassifier(
        cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
        n_d=8, n_a=8, n_steps=3, gamma=1.5, lambda_sparse=1e-3,
        optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=5e-3),
        scheduler_params={"step_size":30,"gamma":0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type="entmax", seed=SEED, verbose=0)
    tabnet.fit(X_train=X_tr, y_train=y_tr,
               eval_set=[(X_vl, y_vl)], eval_name=["valid"], eval_metric=["auc"],
               max_epochs=300, patience=40,
               batch_size=128, virtual_batch_size=32,
               weights=1, from_unsupervised=pretrainer)
    p_tn = tabnet.predict_proba(X_te)[:,1]
    pred_tn = (p_tn>=0.5).astype(int)
    fi["TabNet"] = tabnet.feature_importances_

    # GB
    gb = GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED)
    gb.fit(X_tr, y_tr)
    p_gb = gb.predict_proba(X_te)[:,1]
    pred_gb = (p_gb>=0.5).astype(int)
    fi["GB"] = gb.feature_importances_

    # LR
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)
    lr.fit(X_lr_tr, y_tr)
    p_lr = lr.predict_proba(X_lr_te)[:,1]
    pred_lr = (p_lr>=0.5).astype(int)
    fi["LR"] = (lr.coef_[0], list(df_lr.columns))

    for name, p, pred in [("TabNet+Pretrain",p_tn,pred_tn),("GradientBoosting",p_gb,pred_gb),("LogisticRegression",p_lr,pred_lr)]:
        try: auc = roc_auc_score(y_te, p)
        except: auc = np.nan
        res.append({
            "Target": target_name, "Model": name,
            "AUC": auc, "Acc": accuracy_score(y_te, pred),
            "Prec": precision_score(y_te, pred, zero_division=0),
            "Recall": recall_score(y_te, pred, zero_division=0),
            "F1": f1_score(y_te, pred, zero_division=0),
            "TP": int(((pred==1)&(y_te==1)).sum()),
            "FP": int(((pred==1)&(y_te==0)).sum()),
            "FN": int(((pred==0)&(y_te==1)).sum()),
            "TN": int(((pred==0)&(y_te==0)).sum()),
        })
    return pd.DataFrame(res), fi, {"TabNet":p_tn,"GB":p_gb,"LR":p_lr}

def train_regressor(target_name, X_tr, y_tr, X_vl, y_vl, X_te, y_te,
                     X_lr_tr, X_lr_te, do_pretrain=True):
    print(f"\n{'─'*84}")
    print(f"🎯 Target: {target_name} (회귀)")
    print(f"{'─'*84}")
    print(f"   Train mean={y_tr.mean():.4f}, std={y_tr.std():.4f}  /  Test mean={y_te.mean():.4f}")

    res = []
    fi = {}

    # Pretraining
    pretrainer = None
    if do_pretrain:
        pretrainer = TabNetPretrainer(
            cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
            n_d=8, n_a=8, n_steps=3, gamma=1.5,
            optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=1e-2),
            mask_type="entmax", seed=SEED, verbose=0)
        pretrainer.fit(X_train=X_tr, eval_set=[X_vl],
                        max_epochs=80, patience=15,
                        batch_size=128, virtual_batch_size=32,
                        pretraining_ratio=0.5)

    # TabNet Regressor
    y_tr_r = y_tr.reshape(-1,1).astype(np.float32)
    y_vl_r = y_vl.reshape(-1,1).astype(np.float32)
    tabnet = TabNetRegressor(
        cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=2,
        n_d=8, n_a=8, n_steps=3, gamma=1.5, lambda_sparse=1e-3,
        optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=5e-3),
        scheduler_params={"step_size":30,"gamma":0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type="entmax", seed=SEED, verbose=0)
    tabnet.fit(X_train=X_tr, y_train=y_tr_r,
               eval_set=[(X_vl, y_vl_r)], eval_name=["valid"], eval_metric=["rmse"],
               max_epochs=300, patience=40,
               batch_size=128, virtual_batch_size=32,
               from_unsupervised=pretrainer)
    pred_tn = tabnet.predict(X_te).flatten()
    fi["TabNet"] = tabnet.feature_importances_

    # GB
    gb = GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED)
    gb.fit(X_tr, y_tr)
    pred_gb = gb.predict(X_te)
    fi["GB"] = gb.feature_importances_

    # Ridge
    ridge = Ridge(alpha=1.0, random_state=SEED)
    ridge.fit(X_lr_tr, y_tr)
    pred_lr = ridge.predict(X_lr_te)
    fi["LR"] = (ridge.coef_, list(df_lr.columns))

    for name, pred in [("TabNet+Pretrain",pred_tn),("GradientBoosting",pred_gb),("Ridge",pred_lr)]:
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        mae = mean_absolute_error(y_te, pred)
        r2 = r2_score(y_te, pred)
        res.append({"Target":target_name, "Model":name, "RMSE":rmse, "MAE":mae, "R2":r2,
                    "pred_mean":pred.mean(), "pred_std":pred.std()})
    # Naive baseline (예측=train 평균)
    naive = np.full(len(y_te), y_tr.mean())
    res.append({"Target":target_name, "Model":"Naive(mean)",
                "RMSE":np.sqrt(mean_squared_error(y_te, naive)),
                "MAE":mean_absolute_error(y_te, naive),
                "R2":r2_score(y_te, naive),
                "pred_mean":naive.mean(),"pred_std":0})
    return pd.DataFrame(res), fi, {"TabNet":pred_tn,"GB":pred_gb,"Ridge":pred_lr}

# ====================================================================
# 5. 3 Target 학습
# ====================================================================
print("\n" + "="*84)
print("🚀 3-Target 시간분할 학습 시작")
print("="*84)

# Target 1: high_risk
y1_tr = df.iloc[tr_idx]["high_risk"].values.astype(np.int64)
y1_vl = df.iloc[vl_idx]["high_risk"].values.astype(np.int64)
y1_te = df.iloc[test_idx]["high_risk"].values.astype(np.int64)
res1, fi1, pred1 = train_classifier("high_risk", X_tr, y1_tr, X_vl, y1_vl, X_te, y1_te, X_lr_tr, X_lr_te)

# Target 2: risk_profit_rate (회귀)
y2_tr = df.iloc[tr_idx]["risk_profit_rate"].values.astype(np.float32)
y2_vl = df.iloc[vl_idx]["risk_profit_rate"].values.astype(np.float32)
y2_te = df.iloc[test_idx]["risk_profit_rate"].values.astype(np.float32)
res2, fi2, pred2 = train_regressor("risk_profit_rate", X_tr, y2_tr, X_vl, y2_vl, X_te, y2_te, X_lr_tr, X_lr_te)

# Target 3: claim_within_90d
y3_tr = df.iloc[tr_idx]["claim_within_90d"].values.astype(np.int64)
y3_vl = df.iloc[vl_idx]["claim_within_90d"].values.astype(np.int64)
y3_te = df.iloc[test_idx]["claim_within_90d"].values.astype(np.int64)
res3, fi3, pred3 = train_classifier("claim_within_90d", X_tr, y3_tr, X_vl, y3_vl, X_te, y3_te, X_lr_tr, X_lr_te)

# ====================================================================
# 6. 통합 결과 출력
# ====================================================================
print("\n" + "="*84)
print("🏁 Target 1 — high_risk (분류)")
print("="*84)
print(res1.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n" + "="*84)
print("🏁 Target 2 — risk_profit_rate (회귀)")
print("="*84)
print(res2.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n" + "="*84)
print("🏁 Target 3 — claim_within_90d (분류)")
print("="*84)
print(res3.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ====================================================================
# 7. Feature Importance — 모든 타겟 통합
# ====================================================================
print("\n" + "="*84)
print("📐 Feature Importance — TabNet 비교 (3 Target)")
print("="*84)
fi_combined = pd.DataFrame({"feature": feat_display})
fi_combined["T1_high_risk"] = fi1["TabNet"]
fi_combined["T2_profit_rate"] = fi2["TabNet"]
fi_combined["T3_claim_90d"] = fi3["TabNet"]
fi_combined["mean_imp"] = fi_combined[["T1_high_risk","T2_profit_rate","T3_claim_90d"]].mean(axis=1)
fi_combined = fi_combined.sort_values("mean_imp", ascending=False)
print(fi_combined.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ====================================================================
# 8. 시간분할 vs 무작위분할 비교 (재현)
# ====================================================================
print("\n" + "="*84)
print("📊 시간분할 vs 무작위분할 — high_risk AUC 격차 (일반화 진단)")
print("="*84)
print("   ※ 무작위분할(F-1 결과): TabNet=0.727, LR=0.856, GB=0.792 (test n=508)")
print(f"   ※ 시간분할(현재):       "
      f"TabNet={res1.loc[0,'AUC']:.3f}, "
      f"GB={res1.loc[1,'AUC']:.3f}, "
      f"LR={res1.loc[2,'AUC']:.3f}  (test n={len(test_idx)})")

# ====================================================================
# 9. 저장
# ====================================================================
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/PredictionModel_3Target_TimeSplit.xlsx"
test_df = df.iloc[test_idx].copy()
for t, p in [("T1",pred1),("T2",pred2),("T3",pred3)]:
    for k, v in p.items():
        test_df[f"{t}_{k}"] = v

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    pd.concat([res1, res2, res3]).to_excel(w, sheet_name="01_성능통합", index=False)
    res1.to_excel(w, sheet_name="02_T1_high_risk", index=False)
    res2.to_excel(w, sheet_name="03_T2_profit_rate", index=False)
    res3.to_excel(w, sheet_name="04_T3_claim_90d", index=False)
    fi_combined.to_excel(w, sheet_name="05_TabNet_FI", index=False)
    test_df.to_excel(w, sheet_name="06_test_predictions", index=False)
print(f"\n💾 저장: {out_path}")

# ====================================================================
# 10. 핵심 인사이트
# ====================================================================
print("\n" + "="*84)
print("💡 핵심 인사이트")
print("="*84)
print(f"""
   [Target 1] high_risk 최고 모델: {res1.loc[res1['AUC'].idxmax(),'Model']} (AUC={res1['AUC'].max():.4f})
   [Target 2] risk_profit_rate 최저 RMSE: {res2.loc[res2['RMSE'].idxmin(),'Model']} (RMSE={res2['RMSE'].min():.4f})
   [Target 3] claim_90d 최고 모델: {res3.loc[res3['AUC'].idxmax(),'Model']} (AUC={res3['AUC'].max():.4f})

   [TabNet 공통 Top 3 feature]: {fi_combined.head(3)['feature'].tolist()}
""")
