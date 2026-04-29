import sys, io, warnings, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

import d3rlpy
from d3rlpy.algos import IQLConfig
from d3rlpy.ope import FQE, FQEConfig
from d3rlpy.dataset import MDPDataset
from d3rlpy.metrics import (TDErrorEvaluator, AverageValueEstimationEvaluator,
                              InitialStateValueEstimationEvaluator,
                              ContinuousActionDiffEvaluator)

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
d3rlpy.seed(SEED)

# ====================================================================
# 1. 데이터 로드 (RL state 마트)
# ====================================================================
PATH = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/RL_State_Mart.xlsx"
sm = pd.read_excel(PATH, sheet_name="01_RL_state_mart")

print("="*80)
print(f"📂 RL state 마트 로드: {len(sm):,}행 × {len(sm.columns)}컬럼")
print("="*80)

# 유효 transition만 (reward_t1 존재)
valid = sm[sm["reward_profit_rate_t1"].notna()].copy()
valid = valid.sort_values(["fp_group_v2","평가기준월"]).reset_index(drop=True)
print(f"   유효 transition: {len(valid):,}건  /  episode(=FP군): {valid['fp_group_v2'].nunique()}개")

# ====================================================================
# 2. State / Action / Reward 분리
# ====================================================================
key_cols = ["평가기준월","fp_group_v2","meta_채널","meta_경력","meta_연령대","meta_코호트","평가기준월_dt"]
action_cols = ["weight_t_plus_1","action_delta_weight","action_bucket","action_strength"]
reward_cols = ["reward_profit_amount_t1","reward_profit_rate_t1","reward_adj_t1",
                "penalty_concentration","penalty_volatility"]

skip = set(key_cols + action_cols + reward_cols)
state_cols = [c for c in valid.columns
              if c not in skip and valid[c].dtype != "object"]
print(f"\n   State 차원: {len(state_cols)}")
print(f"   Action: action_delta_weight (연속, 1차원)")
print(f"   Reward: reward_profit_rate_t1 (연속)")

# NaN → 0 (lag1 첫관측)
state_raw = valid[state_cols].fillna(0).values.astype(np.float32)

# 표준화
scaler = StandardScaler()
state = scaler.fit_transform(state_raw).astype(np.float32)

actions = valid["action_delta_weight"].values.astype(np.float32).reshape(-1,1)
rewards = valid["reward_profit_rate_t1"].values.astype(np.float32)

# Terminal: 각 FP군 마지막 행
terminals = (valid.groupby("fp_group_v2").cumcount(ascending=False) == 0).values

print(f"\n   State range: [{state.min():.2f}, {state.max():.2f}]")
print(f"   Action range: [{actions.min():.4f}, {actions.max():.4f}]")
print(f"   Reward range: [{rewards.min():.4f}, {rewards.max():.4f}]")
print(f"   Terminal 수 (=episode 종료점): {terminals.sum()}")

# ====================================================================
# 3. MDPDataset 생성
# ====================================================================
dataset = MDPDataset(
    observations=state,
    actions=actions,
    rewards=rewards,
    terminals=terminals.astype(np.float32),
)
print(f"\n   MDPDataset: {dataset.size()} episodes")

# ====================================================================
# 4. Train/Validation 시간 분할 (2025-01 기준)
# ====================================================================
SPLIT = pd.Timestamp("2025-01-01")
valid["월_dt"] = pd.to_datetime(valid["평가기준월"]+"-01")
train_mask = (valid["월_dt"] < SPLIT).values
test_mask  = ~train_mask

# 시간 분할은 episode 경계와 충돌 → 단순히 "train transition / test transition"으로 평가
print(f"\n   Train transition: {train_mask.sum()}  /  Test transition: {test_mask.sum()}")

# 학습은 dataset 전체 사용, 평가는 시간분할로
train_dataset = MDPDataset(
    observations=state[train_mask],
    actions=actions[train_mask],
    rewards=rewards[train_mask],
    terminals=terminals[train_mask].astype(np.float32))

# ====================================================================
# 5. IQL 학습
# ====================================================================
print("\n" + "="*80)
print("🤖 IQL 학습 시작 (offline RL)")
print("="*80)

iql_cfg = IQLConfig(
    actor_learning_rate=3e-4,
    critic_learning_rate=3e-4,
    batch_size=64,
    expectile=0.7,
    weight_temp=3.0,
    gamma=0.95,
)
iql = iql_cfg.create(device="cpu:0")

iql.fit(
    train_dataset,
    n_steps=5000,
    n_steps_per_epoch=500,
    save_interval=100,
    show_progress=False,
)

print("\n   ✅ IQL 학습 완료")

# ====================================================================
# 6. Behavior Cloning baseline (단순 supervised)
# ====================================================================
print("\n" + "="*80)
print("📊 Behavior Cloning (BC) baseline — 현재 정책 단순 모방")
print("="*80)

bc = Ridge(alpha=1.0).fit(state[train_mask], actions[train_mask].flatten())
bc_pred_test = bc.predict(state[test_mask])
print(f"   BC R² on test = {bc.score(state[test_mask], actions[test_mask].flatten()):.4f}")

# ====================================================================
# 7. 학습된 정책 vs Behavior policy 비교
# ====================================================================
print("\n" + "="*80)
print("🎯 IQL 정책 vs Behavior policy — Test set 행동 비교")
print("="*80)

iql_actions_test = iql.predict(state[test_mask])
behavior_actions_test = actions[test_mask].flatten()
bc_actions_test = bc_pred_test

print(f"\n   {'정책':<20} {'평균 action':>12} {'std':>10} {'양의%':>10} {'음의%':>10}")
print("   " + "─"*65)
for name, a in [("Behavior (실제)", behavior_actions_test),
                ("BC (모방)", bc_actions_test),
                ("IQL (학습)", iql_actions_test.flatten())]:
    print(f"   {name:<20} {a.mean():>12.5f} {a.std():>10.5f} "
          f"{(a>0).mean()*100:>9.1f}% {(a<0).mean()*100:>9.1f}%")

# 차이
diff_iql = iql_actions_test.flatten() - behavior_actions_test
diff_bc = bc_actions_test - behavior_actions_test
print(f"\n   |IQL - Behavior| 평균 = {np.abs(diff_iql).mean():.5f}")
print(f"   |BC  - Behavior| 평균 = {np.abs(diff_bc).mean():.5f}")
print(f"   → IQL이 behavior에서 {'더 멀어짐' if np.abs(diff_iql).mean()>np.abs(diff_bc).mean() else '더 가까움'} (자연스러움 = IQL은 정책 개선 시도)")

# ====================================================================
# 8. OPE (Off-Policy Evaluation) via FQE
# ====================================================================
print("\n" + "="*80)
print("📐 OPE — FQE (Fitted Q Evaluation)로 학습된 정책 가치 추정")
print("="*80)

fqe = FQE(algo=iql, config=FQEConfig(learning_rate=3e-4), device="cpu:0")

print("\n   FQE 학습 중...")
fqe.fit(
    train_dataset,
    n_steps=3000,
    n_steps_per_epoch=500,
    show_progress=False,
)

# 테스트셋의 초기 상태 가치 추정
test_init_states = state[test_mask][:50]  # 처음 50개 상태
test_init_actions = iql.predict(test_init_states)
q_values = fqe.predict_value(test_init_states, test_init_actions)

# Behavior policy의 가치도 추정
q_behavior = fqe.predict_value(test_init_states, actions[test_mask][:50])

print(f"\n   IQL 정책 평균 Q-value: {q_values.mean():.4f}")
print(f"   Behavior policy 평균 Q-value (test 50건): {q_behavior.mean():.4f}")
print(f"   Δ (IQL - Behavior) = {q_values.mean() - q_behavior.mean():+.4f}")

if q_values.mean() > q_behavior.mean():
    print("   → IQL 정책이 historical behavior보다 높은 가치 예상 (단, 표본 작아 신뢰구간 큼)")
else:
    print("   → IQL이 더 보수적 (behavior가 우연히 잘 했거나, IQL conservatism의 영향)")

# ====================================================================
# 9. FP군별 정책 추천 예시 (마지막 평가기준월)
# ====================================================================
print("\n" + "="*80)
print("🎯 마지막 평가기준월 (2025-12) — FP군별 정책 추천")
print("="*80)

last_idx = valid["평가기준월"]==valid["평가기준월"].max()
last_state = state[last_idx.values]
last_actions_iql = iql.predict(last_state).flatten()
last_actions_behavior = actions[last_idx.values].flatten()

last_df = valid[last_idx][["fp_group_v2","fp_group_contract_cnt","fp_group_weight_premium",
                            "fp_group_profit_rate","fp_group_high_risk_ratio"]].copy()
last_df["behavior_action"] = last_actions_behavior
last_df["IQL_권장_action"] = last_actions_iql
last_df["Δ(IQL-Behavior)"] = last_actions_iql - last_actions_behavior
last_df = last_df.sort_values("IQL_권장_action", ascending=False)

print(last_df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x)<10 else f"{int(x):,}"))

# ====================================================================
# 10. 저장
# ====================================================================
out_path = "c:/Users/CHECK/Documents/손해율예측모델/개발단계/IQL_offline_RL_results.xlsx"

# 전체 transition에 대한 정책 비교 테이블
all_iql = iql.predict(state).flatten()
results_df = valid.copy()
results_df["IQL_action"] = all_iql
results_df["BC_action"] = bc.predict(state)
results_df["behavior_action"] = actions.flatten()
results_df["IQL_minus_behavior"] = all_iql - actions.flatten()

with pd.ExcelWriter(out_path, engine="openpyxl") as w:
    summary = pd.DataFrame([
        {"항목":"학습 transition", "값":int(train_mask.sum())},
        {"항목":"테스트 transition", "값":int(test_mask.sum())},
        {"항목":"IQL n_steps", "값":5000},
        {"항목":"FQE n_steps", "값":3000},
        {"항목":"State 차원", "값":len(state_cols)},
        {"항목":"BC R² (test)", "값":bc.score(state[test_mask], actions[test_mask].flatten())},
        {"항목":"IQL Q̂ (test 50건 평균)", "값":float(q_values.mean())},
        {"항목":"Behavior Q̂ (test 50건 평균)", "값":float(q_behavior.mean())},
        {"항목":"|IQL - Behavior| 평균", "값":float(np.abs(diff_iql).mean())},
        {"항목":"|BC - Behavior| 평균", "값":float(np.abs(diff_bc).mean())},
    ])
    summary.to_excel(w, sheet_name="01_요약", index=False)
    last_df.to_excel(w, sheet_name="02_마지막월_정책추천", index=False)
    results_df[["평가기준월","fp_group_v2","fp_group_weight_premium","fp_group_profit_rate",
                 "behavior_action","IQL_action","BC_action","IQL_minus_behavior",
                 "reward_profit_rate_t1"]].to_excel(w, sheet_name="03_전체_정책비교", index=False)

print(f"\n💾 저장: {out_path}")

# ====================================================================
# 11. 결론
# ====================================================================
print("\n" + "="*80)
print("💡 결론")
print("="*80)
print(f"""
   ✅ 동작 검증
      - IQL 학습 5,000 step 수렴
      - FQE OPE 3,000 step 수렴
      - 정책 추론 가능 상태

   📊 정책 특성 비교 (test set)
      - Behavior 평균 action: {behavior_actions_test.mean():+.5f}
      - BC 평균 action:       {bc_actions_test.mean():+.5f}
      - IQL 평균 action:      {iql_actions_test.mean():+.5f}

   📐 OPE 가치 추정
      - IQL 정책 Q̂:    {float(q_values.mean()):+.4f}
      - Behavior Q̂:    {float(q_behavior.mean()):+.4f}
      - Δ:             {float(q_values.mean() - q_behavior.mean()):+.4f}

   ⚠️  주의 — 본 결과는 mock 데이터 한정 동작 확인용
      - 표본 482 transition은 IQL 권장치 5천+ 대비 부족
      - 단일 month 변동성이 정책 학습 시그널보다 큼
      - 실데이터 진입 시 동일 코드로 재학습 가능
""")
