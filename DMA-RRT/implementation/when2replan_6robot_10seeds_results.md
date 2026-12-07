# 6대 로봇 재계획 방법 비교 결과 (seed 10개)

when2replan의 다중 로봇 환경에서 재계획 방법 4가지를 비교했다. 비교 대상은 규칙 기반, RL 기반, DMA-RRT식 토큰 2가지(merit, round-robin)이다. 토큰 방법의 자세한 설명은 [when2replan_rr_merit_shared.md](when2replan_rr_merit_shared.md)에 있다.

## 1. 실험 설정

| 항목 | 값 |
|---|---|
| 맵 | sixteen pillar (25 × 25 m, 기둥 16개) |
| 로봇 | 6대. 모서리 4곳과 아래·위 변의 중앙 2곳에서 출발해, 맵 중심에 대해 점대칭인 위치로 이동한다. 모든 최단 경로가 맵 중심에서 교차한다 |
| 동적 장애물 | 없음. 다른 로봇은 lidar로만 관측된다 |
| 로봇 | 반지름 1.0 m, inflation 0.1 m, 최대 속도 2.0 m/s |
| 계획기 | 전역: Dijkstra (계산 지연 1 s로 모사), 지역: DWA (예측 구간 1 s) |
| 제어 주기 / 에피소드 길이 | 0.1 s / 최대 500 step (50 s) |
| 반복 | seed 0–9 (방법마다 10번, 로봇 60대) |

출발점과 목표점은 모든 seed에서 같다. seed는 Dijkstra의 동점 처리와 토큰 동점 처리에만 영향을 준다. 따라서 10번의 실행은 서로 다른 시나리오가 아니라, 같은 시나리오를 10번 반복한 것에 가깝다.

**비교한 방법**

| 방법 | 재계획 결정 | 다른 로봇과의 조정 |
|---|---|---|
| `time_current` | when2replan의 `time_based_replan`. 모든 로봇이 매 1 s 현재 위치에서 재계획한다 | 없음 |
| `rl_based_replan` | when2replan의 DQN (`trained_model/DijkstraxDWA/16pillar.zip`)이 매 step 재계획 여부를 정한다. 단일 로봇 환경에서 학습된 모델이다 | 없음 |
| `merit_shared` | 1 s 사이클마다 하나의 토큰이 재계획할 로봇을 정한다. 토큰은 입찰값(경로 개선량)이 가장 큰 로봇에게 간다 | 경로 공유 (Dijkstra 우회 + DWA 근접 패널티) |
| `rr_shared` | 같은 토큰을 고정 순서로 돌린다 (round-robin) | 경로 공유 (동일) |

## 2. 측정 항목

| 지표 | 정의 |
|---|---|
| 목표 도달 | 50 s 안에 목표에 도착한 로봇 수 |
| 기존 기준 충돌 | env가 판정한 충돌. 격자 지도 기반이며, 로봇 중심 거리가 약 1.7 m(1.60–1.87 m) 미만일 때 충돌로 잡힌다. 충돌한 로봇은 그 자리에서 멈춘다 |
| 엄격 기준 충돌 | 시뮬레이터 step마다 로봇 중심 거리 < 2.0 m(= 반지름 × 2, 몸체가 겹침)인지 판정한다. 실행이 끝난 뒤 위치 기록으로 판정하므로 실행 자체에는 영향을 주지 않는다 |
| 충돌 (로봇 / 실행 / 쌍) | 충돌한 로봇 수 / 충돌이 1번 이상 있었던 실행 수 / 엄격 기준으로 충돌한 로봇 쌍의 수 |
| 평균 도달 시간 | 목표에 도달한 로봇들의 평균 도착 시간 |
| 완료 시간 | 실행마다 마지막 로봇이 끝난 시간(도달, 충돌, 시간초과 포함)의 평균 |
| 재계획 | 실행 하나에서 모든 로봇이 재계획한 횟수의 합 |
| 최소거리 | 시뮬레이터 step마다 잰 로봇 간 중심 거리의 최솟값 (실행별 최솟값의 평균 / 전체 최솟값) |

## 3. 결과

**전체 (6대 × 10 seed = 로봇 60대)**

| 지표 | time_current | rl_based_replan | merit_shared | rr_shared |
|---|---|---|---|---|
| 목표 도달 | 34/60 | 50/60 | **59/60** | 57/60 |
| 기존 기준 충돌 (로봇 / 실행) | 24 / 10 | 8 / 5 | **0 / 0** | **0 / 0** |
| 엄격 기준 충돌 (로봇 / 실행) | 47 / 10 | 52 / 10 | **0 / 0** | **0 / 0** |
| 엄격 기준 충돌 쌍 | 28 | 52 | **0** | **0** |
| 시간초과 (로봇) | 2 | 2 | 1 | 3 |
| 평균 도달 시간 [s] | 31.2 | 33.2 | **23.9** | 29.7 |
| 완료 시간 [s] | 38.9 | 42.6 | **32.7** | 40.2 |
| 재계획 / 실행 | 142.5 | 164.4 | 26.1 | 26.2 |
| 최소거리 평균 / 최소 [m] | 1.46 / 1.45 | 1.78 / 1.63 | **3.23** / 2.28 | 2.62 / 2.33 |

**seed별 (도달 / 기존 기준 충돌 / 엄격 기준 충돌, 로봇 6대 중)**

| seed | time_current | rl_based_replan | merit_shared | rr_shared |
|---|---|---|---|---|
| 0 | 4 / 2 / 2 | 6 / 0 / 5 | 6 / 0 / 0 | 6 / 0 / 0 |
| 1 | 4 / 2 / 4 | 5 / 1 / 6 | 5 / 0 / 0 | 4 / 0 / 0 |
| 2 | 3 / 2 / 5 | 5 / 1 / 5 | 6 / 0 / 0 | 6 / 0 / 0 |
| 3 | 4 / 2 / 5 | 3 / 2 / 5 | 6 / 0 / 0 | 6 / 0 / 0 |
| 4 | 4 / 2 / 4 | 6 / 0 / 5 | 6 / 0 / 0 | 6 / 0 / 0 |
| 5 | 2 / 4 / 6 | 6 / 0 / 5 | 6 / 0 / 0 | 6 / 0 / 0 |
| 6 | 2 / 4 / 4 | 4 / 2 / 4 | 6 / 0 / 0 | 6 / 0 / 0 |
| 7 | 4 / 2 / 6 | 4 / 2 / 6 | 6 / 0 / 0 | 6 / 0 / 0 |
| 8 | 4 / 2 / 5 | 5 / 0 / 5 | 6 / 0 / 0 | 6 / 0 / 0 |
| 9 | 3 / 2 / 6 | 6 / 0 / 6 | 6 / 0 / 0 | 5 / 0 / 0 |

## 4. 요약

- **경로를 공유한 토큰 방법(merit, rr)만 두 기준 모두에서 충돌이 0이다.** 최소거리도 항상 2.28 m 이상이었다. 재계획 횟수는 time_current와 RL의 약 1/6이다.
- **merit이 rr보다 낫다.** 도달 59 vs 57, 평균 도달 시간 23.9 vs 29.7 s, 완료 시간 32.7 vs 40.2 s, 평균 최소거리 3.23 vs 2.62 m이다.
- **RL은 기존 기준으로는 time_current보다 충돌이 적다(24 → 8).** 그러나 엄격 기준으로는 10번 모두에서 몸체가 겹치는 접근(1.63–1.87 m)이 있었다(로봇 52대). 대부분 기존 기준의 판정 거리 바로 바깥을 지나간 경우이다.
- **time_current는 모든 seed에서 맵 중앙의 같은 지점에서 로봇 2대 이상이 충돌한다.**

## 5. 주의사항

- **엄격 기준은 사후 판정이다.** 실행 중에 엄격 기준을 적용해 로봇을 멈췄다면 그 이후의 진행은 달라졌을 것이다. 다만 처음 충돌이 일어났는지 여부는 같다.
- **충돌 판정 시점은 결과에 영향이 없었다.** env는 재계획 중 내부에서 굴리는 9 step 동안 충돌을 확인하지 않는다. 그래서 시뮬레이터 step마다 격자 판정을 다시 했으나, 결과는 기존 기준과 같았다.
- **평균 도달 시간은 방법마다 도달한 로봇이 다르다.** 단독으로 비교하지 말고 완료 시간과 함께 봐야 한다. time_current는 충돌한 로봇이 일찍 멈추므로 완료 시간이 짧게 나올 수 있다.
- **10번의 반복은 서로 독립적인 시나리오가 아니다.** 하나의 시나리오에 대한 결과로 보는 것이 맞다. 일반화하려면 출발점과 목표점을 무작위로 바꾸거나 다른 맵에서 실험해야 한다.
- **RL은 다른 실행 스크립트로 돌렸다.** RL은 `scripts/run_multi_robot.py`, 나머지는 `experiments/when2replan_merit_multi_robot.py`로 실행했다. 다만 env, 설정(`config/run/multi_robot.yaml`), 시나리오, 로봇별 난수 상태 처리는 같다.

## 6. 재현 및 파일

결과: [outputs/when2replan_merit_multi_robot/6robot_10seeds/](outputs/when2replan_merit_multi_robot/6robot_10seeds/)

| 파일 | 내용 |
|---|---|
| `summary.csv` | 3절의 전체 결과 표 |
| `per_robot.csv` | 로봇별 지표 |
| `results/` | time_current, merit, rr의 실행별 yaml |
| `replay/` | 프레임 pkl (git 제외) |
| `logs/` | 실행 로그 |

RL 원본 로그는 `log/run_multi_robot/DijkstraxDWA/16pillar/6robot_10seeds/`에 있다.

```bash
# time_current, merit_shared, rr_shared (DMA-RRT/implementation에서, seed마다)
python3 -m experiments.when2replan_merit_multi_robot --robots 6 --seed <s> \
    --variants time_current merit_shared rr_shared --out_dir outputs/when2replan_merit_multi_robot/6robot_10seeds
# rl_based_replan (scripts/에서)
python3 run_multi_robot.py run.num_robots=6 "run.seeds=[0,1,2,3,4,5,6,7,8,9]" "run.method_list=[rl_based_replan]" \
    run.save_animation=False run.log_save_dir=run_multi_robot/DijkstraxDWA/16pillar/6robot_10seeds
```

이번 실행에서는 엄격 기준 집계에 프레임 pkl이 필요했다. 그래서 토큰 방법은 영상 렌더링만 끄고 pkl은 저장하는 래퍼로 실행했다(`--no_video`는 pkl도 저장하지 않는다).
