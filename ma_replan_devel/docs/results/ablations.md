# 하나씩 빼 보기: DWA 규칙과 TimedDijkstra (8대, merit, seed 20개)

공유 계획 위에 우리가 더한 부분을 하나씩 끄고 다시 돌린 실험이다. 두 가지를 본다.

1. **DWA 규칙** ①과 ②: when2replan의 DWA에 더한 두 규칙(method.md §5.6, §6.2).
2. **TimedDijkstra**: when2replan의 Dijkstra(`navigation_stack_py/global_planner/djikstra_planner.py`, 고치지 않음)를
   감싸서 다른 로봇의 예측 위치를 피하게 한 것(method.md §5.5, `ma_replan/shared_plans.py`의 `TimedDijkstra`).

모든 설정은 16 pillar 맵, 로봇 8대, merit 토큰, 1.6 m/s, 정확한 위치, seed 0–19(설정마다 실행 20번, 로봇 160대)다.
점수, 짝 비교, 충돌 구분은 [planner_compare.md](planner_compare.md) 3절과 같다(8대라 시간은 로봇별 도착 시각의
평균, 못 가면 50 s).

## 1. 끄는 것

### ① DWA 벌점 (`patch_dwa`)

원래 DWA는 다른 로봇을 "지금 위치에 서 있는 장애물"로 본다. ①은 공유 경로로 예측한 다른 로봇의 1 s 뒤 위치를
DWA 후보 평가에 넣고, 1 s 안에 2.2 m보다 가까워지는 후보에 +1000 이상의 벌점을 준다.

마주 오는 두 로봇의 1 s 뒤 거리:

$$
d_\text{DWA가 보는} = d_0 - v_A, \qquad d_\text{실제} = d_0 - v_A - v_B
$$

예: 중심 거리 $d_0 = 5$ m에서 둘 다 2.0 m/s로 마주 오면, DWA는 1 s 뒤 3 m라고 보지만 실제로는 1 m다.

### ② space-time 계획의 대기 (`apply_waits`)

space-time A\*의 계획에는 "이 점에서 몇 s 기다린다"가 들어 있다. ②는 로봇이 그 점에 오면 DWA를 그 시간만큼 멈춘다.
Dijkstra 계획에는 대기가 없으므로 Dijkstra에서는 ②가 아무것도 바꾸지 않는다.

### TimedDijkstra의 다시 찾기

TimedDijkstra는 한 번 계획한 Dijkstra 경로를 다른 로봇의 예측과 비교해 충돌이 있으면 피해서 다시 찾는다.

1. 경로 위 거리 $s$에 시각을 붙인다: $t = t_0 + s / 1.6$.
2. 판정(`first_conflict`): 15 s 안에서 경로 점 3개마다, 시각을 $\delta \in \{-1, 0, +1\}$ s 옮겨 가며 다른 로봇의
   예측 위치와 2.3 m보다 가까운지 본다. 가장 이른 충돌을 돌려준다.
3. 다시 찾기: 충돌 시각 $t_c$의 앞뒤 1 s를 0.25 s 간격으로(원판 9개) 상대의 예측 위치에 반지름 1.3 m 원판을 놓고
   다시 푼다. Dijkstra가 1.1 m를 더 부풀리므로 내 중심은 상대 예측 위치에서 2.4 m 떨어진다. 출발점·목표 2.5 m 안의
   원판은 놓지 않는다. 최대 8번 하고, 그래도 남으면 `last_conflict`를 켠다.

입찰(길이 bid, 단위 m):

$$
\begin{aligned}
C_\text{now} &= L_\text{now} + 100\, b + 50\, c_\text{now} \\
C_\text{new} &= L_\text{new} + 50\, c_\text{new} \\
\text{bid} &= C_\text{now} - C_\text{new} \quad (\le 0.5 \text{이면 } 0)
\end{aligned}
$$

$b$는 지금 경로가 막혔는지, $c$는 conflict가 있는지(1 또는 0)다.
예: seed 8 robot 0 사이클 1에서 $85.88 - 42.01 = 43.87$.

"다시 찾기 없음"(`plain`)은 3단계를 빼고 Dijkstra 경로 하나를 낸다. 2단계 판정은 한 번 해서 `last_conflict`를
그대로 켜므로 입찰은 전과 같은 방식으로 conflict를 본다. 입찰도 매 사이클 `make_plan`을 부르므로 아래 다시 찾기
횟수에는 입찰 계산이 들어 있다.

## 2. 설정

| 설정 | 계획 | ① 벌점 | ② 대기 | 다시 찾기 | 같은 결과 |
|---|---|---|---|---|---|
| `dwa_ablation/st_orig` | ST + 판정 (기본) | 끔 | 끔 | – | |
| `dwa_ablation/st_pen` | ST + 판정 | 켬 | 끔 | – | |
| `dwa_ablation/st_full` | ST + 판정 | 켬 | 켬 | – | `planner_compare` merit/sj054_speed_n8 |
| `dwa_ablation/dj_orig` | Dijkstra | 끔 | (없음) | 켬 | `timed_dijkstra_ablation/timed_orig` |
| `dwa_ablation/dj_pen` | Dijkstra | 켬 | (없음) | 켬 | `planner_compare` merit/dj_speed_n8 |
| `timed_dijkstra_ablation/plain_orig` | Dijkstra | 끔 | (없음) | 끔 | |
| `timed_dijkstra_ablation/plain_pen` | Dijkstra | 켬 | (없음) | 끔 | |

"같은 결과"가 있는 설정은 다시 돌리지 않고 그 폴더의 runs를 읽는다(`ablation_sweep.py`의 `SAME_AS`).
`st_full`과 `dj_pen`은 지금 `token_replan.py`의 기본 동작이다.

## 3. 실행과 결과 파일

```bash
cd ma_replan_devel && source scripts/common.sh
$PYTHON -m experiments.ablation_sweep run --study dwa_ablation              # 60번
$PYTHON -m experiments.ablation_sweep run --study timed_dijkstra_ablation   # 40번
$PYTHON -m experiments.ablation_sweep summary --study dwa_ablation
$PYTHON -m experiments.ablation_sweep summary --study timed_dijkstra_ablation
# 영상을 함께 남기는 한 번 실행 (아래 5절)
$PYTHON -m experiments.ablation_sweep one --study timed_dijkstra_ablation --config plain_pen --seed 13 --video
```

- 끄는 방법: 실행 프로세스 안에서 모듈 함수를 바꾼다(`apply_switches`). ①을 끄면 `shared.patch_dwa`가 아무것도
  하지 않고, ②를 끄면 `spacetime.apply_waits`가 대기 0을 돌려준다. 다시 찾기를 끄면 `TimedDijkstra.make_plan`을
  위의 `plain`으로 바꾼다. `token_replan.py`의 코드는 바꾸지 않는다.
- 실행별 결과: `outputs/token_replan/{dwa_ablation,timed_dijkstra_ablation}/runs/<설정>/seed<S>.yaml`
- 요약: [dwa_ablation/summary.yaml](../../outputs/token_replan/dwa_ablation/summary.yaml),
  [timed_dijkstra_ablation/summary.yaml](../../outputs/token_replan/timed_dijkstra_ablation/summary.yaml)
- 영상용 실행: `dwa_ablation/seed8/<설정>/`, `timed_dijkstra_ablation/{seed8,seed13}/<설정>/`(summary.yaml, results,
  collisions). 영상(`videos/`)과 설명 페이지(`page/`)는 로컬에만 있다.

## 4. 결과

도착, timeout, 멈춤은 160대 중 로봇 수다. "가장 가까운 거리"는 접촉이 있던 실행에서 두 로봇 중심의 최소 거리다.

| 설정 | 도착 | timeout | 로봇–로봇 충돌로 멈춤 | 로봇–벽 충돌로 멈춤 | 접촉 있던 실행 | 가장 가까운 거리 | 시간 [s] | replan | 다시 찾기 |
|---|---|---|---|---|---|---|---|---|---|
| ST + 판정, ① ② 끔 (`st_orig`) | 72 | 0 | 88 | 0 | 20/20 | 1.60 m | 39.0 | 390 | 0 |
| ST + 판정, ①만 (`st_pen`) | 154 | 6 | 0 | 0 | 3/20 | 1.97 m | 28.2 | 631 | 0 |
| **ST + 판정, ① + ② (`st_full`, 기본)** | **158** | 2 | 0 | 0 | 0/20 | – | **27.1** | 594 | 0 |
| Dijkstra, 다시 찾기 X, ① 끔 (`plain_orig`) | 58 | 5 | 97 | 0 | 20/20 | 1.58 m | 42.6 | 535 | 0 |
| Dijkstra, 다시 찾기 O, ① 끔 (`dj_orig` = `timed_orig`) | 89 | 3 | 68 | 0 | 20/20 | 1.63 m | 37.6 | 510 | 8,941 |
| Dijkstra, 다시 찾기 X, ① 켬 (`plain_pen`) | 82 | 78 | 0 | 0 | 3/20 | 1.87 m | 42.3 | 810 | 0 |
| **Dijkstra, 다시 찾기 O, ① 켬 (`dj_pen` = `timed_pen`, 기본)** | **130** | 28 | 2 | 0 | 2/20 | 1.80 m | **36.5** | 804 | 28,726 |

짝 비교(같은 seed, 20쌍, a − b, 음수면 a가 빠름):

| a − b | 평균 차이 | a가 빠른 : 느린 seed | 부호 검정 |
|---|---|---|---|
| `st_pen` − `st_orig` (① 켜기) | −10.77 s | 20 : 0 | p < 0.001 |
| `st_full` − `st_pen` (② 더하기) | −1.10 s | 11 : 9 | p = 0.824 |
| `st_full` − `st_orig` (둘 다) | −11.87 s | 20 : 0 | p < 0.001 |
| `dj_pen` − `dj_orig` (Dijkstra에 ① 켜기) | −1.05 s | 11 : 9 | p = 0.824 |
| `timed_orig` − `plain_orig` (다시 찾기, ① 끔) | −5.05 s | 16 : 4 | p = 0.012 |
| `timed_pen` − `plain_pen` (다시 찾기, ① 켬) | −5.75 s | 16 : 4 | p = 0.012 |

### 4.1 ①을 빼면 가운데에서 부딪힌다

- ①을 끈 세 설정은 20번 모두 로봇–로봇 접촉이 있다. 로봇–벽 충돌은 없다.
- 충돌은 네 변 가운데에서 출발한 **robot 4–7**이 맵 한가운데에서 만나는 5.7–5.9 s에 난다.
  `st_orig`은 20번 모두 robot 4–7이 멈추고(80대) robot 0–3이 8대 더 멈춘다. `plain_orig`은 robot 4–7 80대에
  robot 0–3 17대, `dj_orig`은 robot 4–7만 68대(8번은 네 대 모두)다.
- 네 로봇의 경로가 모두 맵 가운데를 지나는데, 1 s 사이클마다 한 대씩만 경로를 바꿀 수 있어서 6 s 안에 모두
  피하지 못하는 것으로 보인다.
- ST + 판정에 ①을 켜면 도착 72 → 154대, 시간 −10.77 s(20 seed 모두 빠름)다.

### 4.2 ②를 더하면 조금 더 도착한다

- ① + ②와 ①만을 비교하면 도착 154 → 158대, timeout 6 → 2대, 접촉 있던 실행 3 → 0번이다.
- 시간은 구분되지 않는다(−1.10 s, 11:9, p = 0.824). 작은 차이로 본다.
- 계획대로 기다려야 상대가 계획대로 지나갈 자리가 생기고, 기다리지 않으면 계획보다 일찍 그 자리에 가서 상대와 다시
  엉키는 것으로 보인다.

### 4.3 Dijkstra에서 ①: 부딪히는 대신 멈춰 선다

- 로봇–로봇 충돌로 멈춘 로봇이 68 → 2대로 줄고 도착이 89 → 130대로 늘지만, timeout이 3 → 28대로 늘어난다.
- 그래서 시간은 구분되지 않는다(−1.05 s, 11:9, p = 0.824). Dijkstra 계획에는 "누가 먼저 지나갈지"가 없어서,
  서로 피하려고 선 로봇들이 50 s 안에 길을 찾지 못하는 것으로 보인다.

### 4.4 TimedDijkstra의 다시 찾기

- ①을 켠 상태에서 다시 찾기를 끄면 도착 130 → 82대, timeout 28 → 78대다. 다시 찾기가 있으면 5.75 s 빠르다
  (16:4, p = 0.012).
- ①을 끈 상태에서도 다시 찾기가 있으면 5.05 s 빠르고(16:4, p = 0.012), 로봇–로봇 충돌로 멈춘 로봇이 97 → 68대로
  줄어든다.
- 다시 찾기가 느린 seed는 두 경우 모두 9, 15, 16, 19다.
- 다시 찾기 횟수는 ①을 켜면 8,941 → 28,726번으로 늘어난다. 충돌로 일찍 멈추는 로봇이 적어 더 오래 계획하기 때문으로 보인다.
- replan 횟수는 다시 찾기가 있어도 거의 같다(535 vs 510, 810 vs 804).

## 5. 영상용 실행

영상을 남기며 다시 돌린 실행이다(`one --video`). 로봇별 결과(g = 도착, c = 충돌, t = timeout, 시각 [s]):

| 폴더 | 설정 | robot 0–7 |
|---|---|---|
| `dwa_ablation/seed8` | `st_orig` | g30.6 g21.2 g26.7 g29.4 **c5.8 c5.7 c5.9 c5.7** |
| | `st_pen` | t g40.6 g25.4 g32.8 g43.8 g44.5 g42.8 g20.4 |
| | `st_full` | g21.8 g25.4 g22.9 g25.2 g22.6 g31.5 g28.3 g33.9 |
| | `dj_orig` | g30.2 g37.4 g23.5 g34.4 **c5.8 c5.7 c5.9 c5.7** |
| | `dj_pen` | g26.3 g31.4 g49.7 g21.1 g42.4 g32.7 g38.8 g23.6 |
| `timed_dijkstra_ablation/seed8` | `plain_orig` | g21.5 g29.8 g31.5 g32.8 **c5.8 c5.7 c5.8 c5.7** |
| | `plain_pen` | g21.2 g34.7 g31.7 g30.4 g43.7 g43.3 g36.5 g37.2 |
| `timed_dijkstra_ablation/seed13` | `plain_pen` | t t t g20.1 g37.1 g41.9 g39.6 t |
| | `timed_pen` | g44.3 g48.8 t g30.6 g30.7 g24.4 g27.5 g25.3 |

- seed 8의 충돌은 모두 로봇–로봇이다.
- seed 13: 다시 찾기가 없으면 robot 0, 1, 2, 7이 timeout, 있으면 robot 2만 timeout이다.

## 6. 검증

- 다시 찾기를 끄는 `plain`을 쓰기 전에, 같은 스크립트로 `timed_pen` seed 10을 다시 돌려
  `planner_compare/runs/merit/dj_speed_n8/seed10.yaml`과 로봇별 결과가 같은지 확인했다
  (`timed_dijkstra_ablation/check_timed_pen_seed10/`).
- 저장된 실행을 다시 돌리면 결과가 같다: `dwa_ablation/st_orig` seed 3, `timed_dijkstra_ablation/plain_pen` seed 13.
- 영상용 실행(5절)의 결과는 runs의 같은 seed와 같다.
- 작은 확인 실험이다. 8대, merit, 1.6 m/s만 돌렸다.
