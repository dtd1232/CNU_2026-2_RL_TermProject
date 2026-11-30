# 07_rl

강화학습 개발 폴더. 교전 환경, PN 베이스라인, Q-learning, PPO 코드와 실험 결과를 둔다.

## 환경 설정

```bash
bash setup_conda.sh
```

```bash
conda activate rl-guidance
```

자세한 내용은 `02_spec/01_dev_environment.md` 참고.

## 실행

모든 명령은 이 폴더(`07_rl/`)에서 실행한다.

| 명령 | 내용 |
|---|---|
| `python -m pytest -q` | 환경 검증 (E0) |
| `python scripts/calibrate_pn.py` | PN 난이도 보정 (E1) |
| `python scripts/plot_pn_trajectories.py` | PN 궤적 그림 |
| `python scripts/sweep_pn_gain.py` | PN 항법 상수 비교 |
| `python scripts/train_q.py` | Q-learning 학습 전체. 그룹 이름을 주면 그 그룹만 돌린다 |
| `python scripts/train_ppo.py` | PPO 학습 전체. 그룹 이름을 주면 그 그룹만 돌린다 |
| `python scripts/train_dqn.py` | DQN 학습 전체 |
| `python scripts/plot_algos.py` | DQN·이산 행동 PPO 정책 그림, 알고리즘 비교. 세 학습 기록 파일이 모두 필요하다 |
| `python scripts/plot_ppo.py` | PPO 그림과 요약 표. `results/models/ppo_runs.pkl`과 모델 파일이 필요하다 |
| `python scripts/evaluate_all.py` | 모든 정책의 종합 비교 (E6) |
| `python scripts/evaluate_3d.py` | 2D에서 학습한 정책의 3D 평가 |
| `python scripts/export_trajectory.py --lp X Y Z` | 언리얼용 궤적 내보내기. 옵션은 `--help` 참고 |
| `python scripts/plot_q.py` | Q-learning 그림과 요약 표. `results/models/q_runs.pkl`이 필요하다 |

## 구조

| 경로 | 내용 |
|---|---|
| `guidance/dynamics.py` | 교전 시뮬레이터, 설정 프리셋 |
| `guidance/scenarios.py` | 초기 조건, 표적 기동 |
| `guidance/pn.py` | PN, APN |
| `guidance/env.py` | Gymnasium 환경 |
| `guidance/rewards.py` | 보상 6가지 |
| `guidance/vec_env.py` | PPO·DQN용 병렬 환경 |
| `guidance/sb3_train.py` | PPO·DQN 공용 학습 루프 |
| `guidance/discretize.py` | Q-learning용 상태·행동 이산화 |
| `guidance/qlearning.py` | 표 형태 Q-learning |
| `guidance/evaluate.py` | 몬테카를로 평가 |
| `guidance/policies.py` | 정책을 이름으로 불러오기 |
| `guidance/export.py` | 궤적 내보내기 |
| `guidance/sim3d.py` | 3D 시뮬레이터. 2D 정책을 두 채널에 적용 |
| `scripts/` | 실험 스크립트 |
| `tests/` | 검증 테스트 |
| `results/` | 그림, 표, 모델 |
