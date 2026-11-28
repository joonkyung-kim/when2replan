# 설명 영상

| 영상 | 내용 | 다시 만들기 | 장면별 그림 |
|---|---|---|---|
| `committed_vs_shared_explained.mp4` (약 3분) | committed와 shared의 차이 (이 README의 ①-⑩) | `scripts/make_explanation_video.sh --stills` | `stills/` |
| `red_discs_explained.mp4` (약 3분) | 공유 데이터(PlanBoard), 예측 방법, TimedDijkstra가 빨간 원을 넣고 다시 계획하는 과정, 최대 8번 반복과 실패 처리 | `scripts/make_explanation_video.sh red_discs --stills` | `stills_red_discs/` |
| `repair_replay_merit_shared_seed0_tiedistance.mp4` (약 4.7분) | 실제 실행 리플레이(pygame 스타일). 로봇이 재계획할 때마다 멈추고 공유 경로 받기 → rollout 겹침 검사 → 빨간 원 추가 → 재계획 → 채택을 보여줌. 같은 시각 겹침 동률은 가장 가까운 로봇(`--tie_break distance`) | `scripts/make_explanation_video.sh repair_replay --tie_break distance` | `--stills <dir>` (첫 재계획만) |
| `dwa_explained.mp4` (약 2.5분) | DWA가 0.1초마다 하는 일, 비용, 1초를 내다보는 이유, committed의 충돌, shared의 penalty와 그 부작용 | `scripts/make_explanation_video.sh dwa --stills` | `stills_dwa/` |

`red_discs`는 `experiments/explanation/record.py`의 기록을, `dwa`는 `experiments/explanation/record_dwa.py`의 기록을 씁니다.
`record_dwa.py`는 DWA가 매 스텝 평가한 후보 120개, 각 후보의 비용(penalty 전후), 다른 로봇의 예측 위치, 충돌 검사 지도를 기록합니다.
4대 `merit_committed`, `merit_shared`와 8대 `merit_shared`, `merit_measured`를 다시 돌리고, 결과가 `outputs/token_replan/`과 같은지 확인합니다(모두 같음).

---

# committed vs shared: 단계별 설명

영상의 모든 그림은 **실제 실행 기록**으로 그렸습니다. 사용한 실행은 `experiments/token_replan.py`의
4대, seed 0, `merit_committed`와 `merit_shared`입니다.

- `outputs/token_replan/4robot/replay/`: 로봇의 위치와 경로
- `outputs/token_replan/4robot/results/`: 토큰, bid, 재계획
- `experiments/explanation/record.py`: 일반 영상에는 나오지 않는 정보
  - p(t), committed 구간, p̂
  - 공유된 경로와 예측한 충돌 지점
  - Dijkstra가 넣은 원

`record.py`는 두 변형을 같은 seed로 다시 돌려서 이 정보를 기록합니다. 다시 돌린 결과가 `results/`의 기존
결과와 똑같은지도 확인합니다.

---

## ① 상황
- 로봇 0 ↔ 1, 로봇 2 ↔ 3이 16 pillar 맵에서 대각선 반대편으로 자리를 바꿉니다.
- 각 로봇은 when2replan의 내비게이션 스택을 그대로 씁니다. 전역은 Dijkstra, 지역은 DWA입니다.
- 처음 계획한 최단 경로는 **모두 맵 중앙을 지납니다.** 그대로 가면 약 8초 뒤 중앙에서 만납니다.
- 로봇끼리는 lidar로만 서로를 봅니다. 다른 로봇은 lidar 지도에 찍힌 움직이는 장애물일 뿐입니다.

## ② 공통 규칙 1: 토큰. 1초에 한 대만 경로를 바꿉니다
1. 1초마다 모든 로봇이 **bid**를 계산합니다. 1초는 전역 계획에 걸리는 시간입니다.
   `bid = 지금 경로 비용 − 새로 계획한 경로 비용`이고, 경로를 바꾸면 얼마나 짧아지는지를 m로 나타냅니다.
   - 0.5 m보다 작으면 0으로 봅니다. 격자 경로의 잡음이기 때문입니다.
   - 지금 경로가 장애물이나 로봇에 막혀 있으면 지금 경로의 비용에 +100을 더합니다.
2. **토큰을 가진 로봇만**, bid가 0보다 클 때 경로를 바꿉니다. 나머지는 지금 경로를 그대로 씁니다.
3. 다음 토큰은 **bid가 가장 큰 로봇**에게 갑니다. DMA-RRT의 merit 방식입니다(`ma_replan/merit_token.py`).

## ③ 공통 규칙 2: committed start. 새 경로를 받을 때의 위치에서 계획합니다
- when2replan은 전역 계획에 1초가 걸린다고 가정합니다.
  t에 요청하면 0.9초 동안 옛 경로로 계속 달린 뒤 새 경로로 바꿉니다.
- 현재 위치 p(t)에서 계획하면, 새 경로는 로봇이 **이미 지나온 곳**에서 시작합니다.
- 그래서 DWA가 예측한 0.9초 뒤 위치 **p̂**에서 계획합니다. DMA-RRT Algorithm 2와 같은 방식입니다.
  새 경로는 p(t) → DWA 예측 구간(committed) → p̂ → 새 경로 순서로 이어집니다(`ma_replan/committed_start.py`).
- 실제 실행에서 robot 3이 t = 2 s에 요청했을 때, p̂와 새 경로를 받은 시점의 실제 위치는 0.24 m 차이였습니다.
- **committed와 shared는 모두 ②와 ③을 씁니다.** 둘의 차이는 ④ 하나뿐입니다.

## ④ 유일한 차이: 다른 로봇에 대해 무엇을 아는가
| | committed | shared |
|---|---|---|
| 다른 로봇에 대해 아는 것 | lidar로 보이는 **지금 위치**만 | 경로를 바꾼 로봇이 **경로와 시작 시각**을 방송합니다. 받은 로봇은 그 경로를 1.6 m/s로 따라간다고 보고 **미래 위치**를 예측합니다 |
| (a) bid | 경로가 실제로 막혀야 +100 | 지금 경로가 예측 위치와 **같은 시각에 2.3 m 안**이면 +50 (충돌 예측) |
| (b) Dijkstra | 그대로 | 겹치는 시각 ±1초의 예측 위치에 **반경 1.3 m 원**을 넣고 다시 계획합니다. 최대 8번까지 반복합니다 |
| (c) DWA | 그대로 | 1초 예측 궤적이 예측 위치에서 **2.2 m 안**으로 들어가면 그 속도에 큰 penalty를 줍니다 |

shared 쪽 코드는 `ma_replan/shared_plans.py`에 있습니다.

## ⑤ committed 실행: 너무 늦게 압니다
- **t = 0–6 s:** bid가 거의 0(0–3 m)입니다. 지금 경로가 이미 최단이라 거의 아무도 경로를 바꾸지 않고 중앙으로 갑니다.
  멀리 있는 로봇은 지금 있는 곳만 보이므로, 앞으로 중앙에서 만난다는 것을 알 수 없습니다.
- **t ≈ 7 s:** 서로 lidar에 보이기 시작합니다. 경로가 막혀 bid가 약 100으로 뜁니다.
  하지만 토큰은 1초에 한 대만 받으므로 이번 사이클에는 robot 3만 경로를 바꿉니다.
- **t ≈ 8.2 s:** **robot 1과 3이 충돌합니다.** 두 로봇 중심 사이의 거리는 1.51 m였습니다.
  lidar에 보였을 때는 이미 피할 거리와 시간이 부족했습니다.
- **결과:** 2/4 도착, 2대 충돌, 로봇 간 최소 거리 1.51 m.

## ⑥ shared: 1초 만에 중앙에서 만난다는 것을 압니다
- 각 로봇은 시작할 때 계획한 경로를 공유합니다. 메시지는 시작 시각과 경로 점들로 이루어집니다.
- 공유 경로를 1.6 m/s로 따라간다고 보면 t = 1 s에 이미 **약 11–14초 뒤 중앙에서 겹친다**는 것이 보입니다.
  예를 들어 robot 1 ↔ 3은 t ≈ 11.3 s, robot 0 ↔ 3은 t ≈ 11.7 s에 겹칩니다.
- 그래서 지금 경로 비용에 +50이 붙고 **bid는 약 47–50**이 됩니다. 같은 시점에 committed의 bid는 0입니다.

## ⑦ shared: Dijkstra가 예측 위치를 피해서 다시 계획합니다 (robot 0, t = 1 s에 요청)
1. 1번째 경로는 robot 1의 예측 위치와 t ≈ 12.2 s에 겹칩니다. 그 시각 ±1초의 robot 1 예측 위치에 원 9개를 넣고 다시 계획합니다.
2. 2번째 경로는 robot 2의 예측 위치와 t ≈ 13.2 s에 겹칩니다. 원 9개를 더 넣고 다시 계획합니다.
3. 3번째 경로는 겹치지 않아서 이 경로로 정합니다. 처음부터 중앙을 비켜 가는 경로입니다.
- 원은 이번 계획에만 쓰는 임시 장애물이고, 지도는 바뀌지 않습니다.

## ⑧ shared 실행
- 토큰을 받는 순서대로 한 대씩 경로를 바꿉니다(robot 0 → 2 → 1 → 3 → 1).
  바꾼 경로는 다시 방송되므로 다른 로봇의 예측도 함께 바뀝니다.
- 충돌 예측이 사라지면 bid가 0이 되고, 더 이상 경로를 바꾸지 않습니다.
- DWA의 예측 위치 penalty(2.2 m)는 이 실행에서 **한 번도 쓰이지 않았습니다.** 후보 궤적이 예측 위치에 가장 가까이 간 거리가 3.26 m였습니다.
  Dijkstra가 경로부터 떨어뜨려 놓았기 때문입니다(`dwa_explained.mp4` ⑤).
- **결과:** 4/4 도착(20.2–27.7 s), 충돌 없음, 로봇 간 최소 거리 3.93 m.

## ⑨ 같은 시각(t = 8.1 s) 비교
| | 도착 | 충돌 | 로봇 간 최소 거리 | 재계획 (4대 합) |
|---|---|---|---|---|
| merit_committed | 2 / 4 | 2 | 1.51 m | 20 |
| merit_shared | 4 / 4 | 0 | 3.93 m | 19 |

재계획 횟수는 거의 같습니다. 차이는 **언제, 무엇을 알고** 바꾸느냐입니다.

## ⑩ 정리와 한계
- **committed:** 다른 로봇을 지금 보이는 위치로만 압니다. 그래서 bid는 경로가 실제로 막혔을 때야 커지고, 그때는 이미 늦습니다.
- **shared:** 바꾼 경로를 시각과 함께 공유해서 미래 위치를 예측합니다. 충돌을 미리 알고, 다음 세 가지로 피합니다.
  - bid에 +50이 붙어 먼저 경로를 바꿉니다.
  - Dijkstra가 예측 위치를 피합니다.
  - DWA도 예측 위치에서 2.2 m 안으로 가는 속도에 penalty를 줍니다. 단, 이 4대 실행에서는 한 번도 쓰이지 않았습니다.
- **한계:** DMA-RRT와 달리 충돌이 없다는 보장은 없습니다.
  - 속도 1.6 m/s라는 가정이 틀리면 예측도 틀립니다. 8대 `merit_shared`에서는 멈춘 로봇도 1.6 m/s로 움직인다고 예측해서,
    로봇 0, 3, 6이 서로의 DWA penalty에 막혀 멈췄고 timeout이 났습니다(`dwa_explained.mp4` ⑦).
    속도를 측정하는 `*_measured` 변형으로 해결했습니다.
  - Dijkstra는 기다리는 경로를 만들 수 없습니다.
  - DWA는 매 스텝 혼자 판단합니다.
