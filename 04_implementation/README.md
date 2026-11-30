# 04_implementation

3단계. 구현 내용 기록.

| 문서 | 내용 | 계획의 실험 |
|---|---|---|
| [01_environment_and_pn.md](01_environment_and_pn.md) | 교전 환경, PN 베이스라인, 난이도 보정 | E0, E1 |
| [02_q_learning.md](02_q_learning.md) | Q-learning 학습 과정, 하이퍼파라미터, 보상 비교, 정책 구조, PN 항법 상수 재검토 | E2, E3, E5 일부 |
| [03_ppo.md](03_ppo.md) | PPO 병렬 환경, 학습 결과, 학습률과 보상 비교, 정책 구조 | E4, E5 일부 |
| [05_dqn_and_comparison.md](05_dqn_and_comparison.md) | DQN, 이산 행동 PPO, 알고리즘 비교(Q-learning, DQN, PPO) | 추가 실험 |
| [06_trajectory_export.md](06_trajectory_export.md) | 언리얼용 궤적 내보내기. LP와 GIP를 입력으로 받는다 | E7 |
| [07_final_comparison.md](07_final_comparison.md) | 모든 정책을 같은 교전으로 평가한 종합 비교 | E6 |
| [08_3d_extension.md](08_3d_extension.md) | 2D에서 학습한 정책을 3D 교전에 적용 | 추가 실험 |

## 진행 상황

| 실험 | 상태 |
|---|---|
| E0 환경 검증 | 완료 |
| E1 PN 난이도 보정 | 완료 |
| E2 Q-learning 학습 과정 | 완료 |
| E3 Q-learning 정책 구조 | 완료 |
| E4 PPO 학습 | 완료 |
| E5 보상 ablation | 완료 |
| 추가: DQN, 이산 행동 PPO, 알고리즘 비교 | 완료 |
| E6 PN 대 RL 비교 | 완료 |
| 추가: 3D 확장 | 완료 |
| E7 궤적 내보내기 | 완료 (언리얼에서 불러오는 것은 미확인) |
