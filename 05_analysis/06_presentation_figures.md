# 06. 발표용 그림

지금 있는 그림 18장 중 발표에 쓸 것을 고르고, 각 그림이 뒷받침하는 주장을 적는다. 그림은 `07_rl/results/figures/`에 있다.

## 1. 발표의 흐름과 그림

| 순서 | 말할 것 | 그림 | 그림에서 볼 곳 |
|---|---|---|---|
| 1 | 문제. 기동하는 표적을 요격탄이 맞힌다 | `pn_trajectories.png` | 기동 네 가지의 궤적 모양 |
| 2 | 기준선. PN은 이 설정에서 얼마나 맞히나 | `pn_gain_sweep.png` (왼쪽) | 항법 상수 3~5(회색 띠)에서는 bang-bang을 놓치고, 20에서 0.97 |
| 3 | Q-learning이 학습한다 | `q_learning_curve.png` (위 두 칸), `q_training_stages.png` | 명중률 0 → 0.97. 같은 교전의 궤적이 학습에 따라 바뀜 |
| 4 | 학습률에 따라 달라진다 | `q_hyperparameters.png` (왼쪽), `ppo_learning_rate.png` | Q-learning은 클수록 나쁘고 PPO는 작으면 못 배움 |
| 5 | 보상에 따라 달라진다 | `algo_comparison.png` | 종단 보상(가운데 칸)에서 PPO만 오름 |
| 6 | PPO가 학습한다 | `ppo_learning_curve.png` | S자 곡선, 누적 보상 |
| 7 | 학습된 정책이 PN 모양이다 | `ppo_policy.png` | `terminal` 칸의 직선과 포화. 보상마다 기울기가 다름 |
| 8 | 종합 | `e6_comparison.png` (위) | PPO와 PN $N' = 20$의 막대 높이가 같음 |

여덟 장면에 그림 10장이다. 시간이 모자라면 4번의 그림 하나와 6번을 줄인다.

## 2. 쓰지 않는 그림과 이유

| 그림 | 이유 |
|---|---|
| `pn_calibration.png` | 설정을 고른 과정이다. 질문을 받으면 보여준다 |
| `q_reward_ablation.png`, `ppo_reward_ablation.png` | `algo_comparison.png`가 같은 내용을 알고리즘별로 함께 보여준다 |
| `q_policy.png` | Q-learning의 정책은 말로 설명할 수 있다("부호대로 최대 가속"). 시간이 남으면 넣는다 |
| `q_policy_q2.png`, `q_variants.png` | 세부 변형이다 |
| `dqn_policy.png`, `ppo_discrete_policy.png` | 구조가 없다는 것을 보여주는 그림이라 한 문장으로 대신한다 |

## 3. 발표용으로 다시 만들면 좋은 것

지금 그림은 분석용으로 그린 것이라 발표 화면에는 맞지 않는 점이 있다. report 단계에서 다룬다.

| 문제 | 해당 그림 | 고칠 방향 |
|---|---|---|
| 칸이 많아 글자가 작다 | `ppo_policy.png` (6칸), `e6_comparison.png` (정책 10개) | 핵심만 남긴다. 정책 그림은 `terminal`, `los_rate`, `effort` 세 칸. 종합 비교는 PN 2개, Q-learning, PPO만 |
| 축 이름과 범례가 영어다 | 전부 | 한국어 발표면 한국어로 바꾼다 |
| 색이 그림마다 다른 뜻이다 | 전부 | 알고리즘마다 색을 하나로 고정한다 |
| Q-learning의 초반이 한 점으로 건너뛴다 | `q_learning_curve.png` | 초반을 촘촘히 평가한 실행을 돌린다 (아래) |
| PN, Q-learning, PPO의 정책을 한 그림에서 볼 수 없다 | `q_policy.png`, `ppo_policy.png` | 같은 축에 세 정책을 겹친 그림을 새로 만든다 |

## 4. 돌리지 않은 실행

Q-learning의 첫 2048 에피소드를 64 에피소드마다 평가하는 실행이다. 스크립트에 들어 있고 2분쯤 걸린다. 발표의 중심인 학습 곡선에 쓰이므로 돌리는 것을 권한다.

```bash
python scripts/train_q.py early
```

```bash
python scripts/plot_q.py
```

## 5. 영상

`07_rl/results/trajectories/`의 예시 궤적 7개가 같은 교전을 서로 다른 정책으로 치른 것이다.

| 장면 | 파일 | 보여줄 것 |
|---|---|---|
| 유도 없음 | `none_bangbang_seed0` | 731 m 빗나감. 유도가 왜 필요한지 |
| 학습된 정책 | `ppo_bangbang_seed0` | 0.25 m. 표적의 방향 전환을 따라가는 모습 |

- 통상적인 PN의 예시(`pn3`, `pn5`)는 9 m 안팎으로 빗나가는데, 화면에서는 명중과 거의 구분되지 않는다. 영상으로 비교하기에는 맞지 않는다.
- 이 교전은 골라낸 것이다. 영상은 "이런 식으로 움직인다"를 보여주는 용도이고, 성능의 근거는 표와 그림이다.
- 학습 초기, 중간, 완료 시점의 정책으로 같은 교전을 치르는 영상이 "학습 과정"이라는 주제에 가장 잘 맞는다. 지금 내보내기 도구는 학습이 끝난 정책만 지원한다. 필요하면 학습 중간의 Q-table을 쓰도록 고칠 수 있다.
