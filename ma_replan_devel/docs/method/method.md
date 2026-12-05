# Method: merit_shared와 그 확장

이 문서는 `ma_replan_devel`의 다중 로봇 재계획 방법을 논문의 Method 절 수준으로 정리한 것이다.
본문(§1–§15)에는 수식과 개념을 두고, 파일·함수 이름, 실행 구조, 실행 옵션 같은 구현 세부는 부록(A–H)에 둔다.

when2replan의 단일 로봇 내비게이션 스택(Dijkstra + DWA)은 그대로 두고, 그 위에 DMA-RRT [Desaraju & How, 2012]의
세 가지 요소를 얹은 것이 기본 방법 `merit_shared`다.

1. **누가 replan하는가: merit token (§3).** 한 사이클(1 s)에 토큰을 가진 한 로봇만 경로를 바꾼다.
   토큰은 경로 개선량(bid)이 가장 큰 로봇에게 넘어간다.
2. **어디서부터 replan하는가: committed start (§4).** 계획 지연(0.9 s) 동안 로봇이 갈 위치를 DWA 예측으로 정하고,
   그 위치에서 새 경로를 시작한다.
3. **다른 로봇의 계획을 어떻게 반영하는가: shared timed paths (§5).** 경로를 바꾼 로봇은 그 경로를 게시 시각과 함께
   방송한다. 나머지 로봇은 이 경로를 따라가는 위치를 시간별로 예측해서 global planner(TimedDijkstra), local
   planner(DWA), bid에서 피한다.

여기에 다음 확장을 하나씩 바꿔 끼울 수 있다. 모두 기본값에서는 꺼져 있다.

| 확장 | 바꾸는 것 | 절 |
|---|---|---|
| Space-time A\* | TimedDijkstra 대신 (위치, 시각)을 탐색해서 **기다리는** 계획도 만든다 | §6 |
| 시간 bid | bid를 남은 길이 [m] 대신 도착 시각 [s]의 개선으로 잰다 | §7 |
| horizon, progress, hold | 시각표의 conflict 범위, 진행률을 반영한 예측, 늦은 conflict 앞에서 멈추기 (실험 전) | §8 |
| Cell coordination | 시각을 공유하지 않고 기둥 사이의 칸을 예약한다 (PIBT 방식) | §9 |
| Hybrid A\*, DWA 옵션 | 단일 로봇 planner를 바꾼다 | §10 |

수식과 상수는 2026-12-04의 코드(§6.4의 ST + 판정 기본값까지)와 대조했다.
결과는 이 문서에 두지 않는다. [README](../../README.md) 5절과 [timing_sweep.md](../results/timing_sweep.md)를 보라.

---

## 1. 문제 설정 및 시스템 모델

### 1.1 로봇, 시간, 지도

- 로봇 집합 $\mathcal{I} = \{0, \dots, N-1\}$, $2 \le N \le 8$이다. 실험은 $N \in \{4, 6, 8\}$로 했다.
  모든 로봇은 같은 스택과 같은 방법을 쓴다.
- 제어 주기 $\Delta t = 0.1\,\mathrm{s}$. 시뮬레이터 step $k$의 시각은 $t_k = k\Delta t$이다.
- 로봇 $i$의 상태는 $x_i = (p_i, \theta_i, v_i, \omega_i)$이다. 위치는 $p_i \in \mathbb{R}^2$, 몸체 좌표계 속도는
  $v_i = (v_x, v_y)$, 각속도는 $\omega_i$이다.
- 로봇 반지름 $r = 1.0\,\mathrm{m}$, inflation $\delta = 0.1\,\mathrm{m}$, 둘의 합 $\bar r = r + \delta = 1.1\,\mathrm{m}$.
- 지도는 sixteen pillar(25 m × 25 m, 해상도 $\Delta x = 0.1\,\mathrm{m}$, 2.1 m 정사각형 기둥 16개, 바깥 벽 없음)이고,
  움직이는 장애물은 없다. 로봇 0–3은 꼭짓점, 4–7은 변의 중점에서 출발한다. 목표 $g_i$는 출발점의 점대칭 위치라서
  모든 경로가 중앙에서 교차한다.

### 1.2 동기화 실행과 관측

모든 로봇은 시뮬레이터 step마다 동기화된다(lock-step). 한 step은 다음 순서로 진행된다.

1. 모든 로봇이 한 step 이동한다.
2. 상태를 교환한다. 로봇 $i$의 시뮬레이터에서 다른 로봇 $j \neq i$는 반지름 $r$인 원형 장애물로 그려진다.
3. 관측을 만든다. lidar는 $360^\circ$, 200 ray, 사거리 10 m이다.

결과는 로봇들이 계산하는 순서와 무관하게 결정적이다(부록 B).

- $\mathcal{M}_i(k)$: 로봇 $i$가 step $k$에 보는 지도. 알려진 정적 지도에 lidar scan(다른 로봇 포함)을 합친 것이다.
- $d_{\mathcal{M}}(q)$: 점 $q$에서 $\mathcal{M}$의 가장 가까운 장애물 셀까지의 거리.
- $p_j(k)$: 다른 로봇 $j$의 실제 위치. 공유 변형(§5)이 이것을 얼마나 아는지는 세 단계로 나눈다.

| 위치 정보 | 로봇 $i$가 아는 것 |
|---|---|
| **위치 공유 O** (기본) | 모든 $j$의 $p_j(k)$를 매 step 정확히 안다. 사거리, 가림, 지연, 잡음이 없다 |
| **보일 때만** | 자기 lidar에 보이는 $j$의 $p_j(k)$와 그것이 어느 로봇인지만 안다 |
| **위치 공유 X** | 위치를 쓰지 않는다. 받은 경로와 시작 시각만 쓴다(DMA-RRT와 같다) |

- 위치 공유 O는 통신을 모델링한 것이 아니라, 2단계의 상태 교환 값을 그대로 읽는 것이다.
- 공유 없는 변형(§12)은 다른 로봇을 $\mathcal{M}_i(k)$의 lidar 점으로만 본다.
- lidar에 실제로 보인 경우는 4대에서 16%, 8대에서 35%다([timing_sweep.md](../results/timing_sweep.md) 5절).

### 1.3 충돌과 종료

충돌은 두 종류로 나눠서 센다.

- **로봇–벽 충돌**: 로봇의 몸체가 정적 지도의 장애물 셀에 닿아서 멈춘 것이다. 이 지도에는 바깥 벽이 없으므로
  모두 기둥과의 충돌이다.
- **로봇–로봇 충돌**: 두 로봇의 중심 거리가 $2r = 2.0\,\mathrm{m}$보다 작아 몸체가 겹친 것이다.
  - 시뮬레이터는 grid 충돌 검사만 하므로(`strict_robot_collision: False`), 중심 거리가 약 1.6–1.7 m보다 작아질 때에만
    로봇을 멈춘다. 그래서 1.7–2.0 m의 겹침은 로봇을 멈추지 않는다.
  - 멈추게 한 겹침과 멈추지 않은 겹침(접촉 구간)을 따로 기록한다(부록 G).

$\lVert p_i - g_i \rVert < 1.0\,\mathrm{m}$이면 도착이다. 도착한 로봇은 그 자리에 정지한 채 장애물로 남는다.
에피소드는 도착, 충돌로 멈춤, 또는 500 step(50 s) 초과(timeout)로 끝난다.

---

## 2. 기반: when2replan의 단일 로봇 스택

### 2.1 Global planner: Dijkstra

지도를 $\bar r$만큼 inflate한 뒤 8-connected grid에서 목표까지의 거리장을 만들고, 시작점에서 경로를 추출한다.

$$
P = \mathcal{G}(\mathcal{M}, s, g) = (P_0, \dots, P_n), \qquad
\ell(P) = \sum_{m=0}^{n-1} \lVert P_{m+1} - P_m \rVert, \qquad
\sigma_m = \sum_{m' < m} \lVert P_{m'+1} - P_{m'} \rVert .
$$

$\ell(P)$는 경로 길이, $\sigma_m$은 누적 호 길이이다. 경로가 없으면 $\mathcal{G} = \varnothing$으로 쓴다.
같은 비용의 셀이 여럿이면 난수로 고른다. 그래서 seed는 이 동점 처리만 바꾼다.

### 2.2 Local planner: DWA

**후보.** 현재 속도와 가속 한계 $a = (2.5, 2.5, 4.0)$로 dynamic window를 만든다.

$$
\mathcal{W} = \big([v_x \pm a_x\Delta t] \cap [0, 2.0]\big) \times \big([v_y \pm a_y\Delta t] \cap [-0.1, 0.1]\big)
\times \big([\omega \pm a_\omega\Delta t] \cap [-2.0, 2.0]\big)
$$

$\mathcal{W}$를 $5 \times 3 \times 8$ 격자로 나눠 목표 속도 후보 $u_m$($m = 1..120$)을 만든다.
각 후보는 가속 한계 안에서 $u_m$으로 다가가는 운동을 $H = 10$ step(1 s) 동안 시뮬레이션한다.
결과 궤적은 $\tau_m = (x_m^1, \dots, x_m^H)$이다.

**Sub goal.** 경로에서 로봇과 가장 가까운 점부터 호 길이를 누적한다. 누적값이 처음으로 $3v_x + 2\,\mathrm{m}$를
넘는 점이 sub goal $g^{\mathrm{sub}}$이다.

**비용.**

$$
J(\tau_m) = \lVert p_m^H - g^{\mathrm{sub}} \rVert
+ 10^{-4}\,\big|\angle(g^{\mathrm{sub}} - p_m^H) - \theta_m^H\big|
+ \min_n \lVert p_m^H - P_n \rVert
+ \sum_{h=1}^{H} \infty \cdot \mathbb{1}\!\left[d_{\mathcal{M}_i(k)}(p_m^h) < \bar r\right]
$$

마지막 항은 lidar 지도에 대한 충돌 검사이다. 다른 로봇은 지금 보이는 자리에 1 s 동안 그대로 있다고 본다.

**선택.** $m^\star = \arg\min_m J'(\tau_m)$을 고른다. $J'$은 §5.6에서 정의한다. 모든 후보가 $\infty$이면 index 0을
고른다. 고른 후보의 첫 step 속도를 명령으로 보낸다. 고른 궤적의 위치열 $\hat\tau_i(k) = (\hat p^1, \dots, \hat p^H)$는
committed start(§4)에서 쓴다.

### 2.3 계획 지연 모델

계획 주기는 $L = 10$ step($T_c = 1\,\mathrm{s}$)이다. 로봇이 step $k$에 replan을 요청하면 다음과 같이 진행된다.

1. step $k$의 지도 $\mathcal{M}_i(k)$로 새 경로를 계산한다.
2. 그동안 로봇은 기존 경로를 따라 $L-1 = 9$ step을 간다.
3. step $k+9$부터 새 경로를 쓰며 1 step을 더 간다.

요청부터 새 경로를 쓰기까지의 지연은 $T_{\mathrm{lat}} = (L-1)\Delta t = 0.9\,\mathrm{s}$이다.
새 경로를 찾지 못하면 기존 경로를 유지한다. replan하지 않는 step은 기존 경로로 1 step만 간다.

---

## 3. 누가 replan하는가: Merit Token

### 3.1 사이클

사이클 $c$는 step $k = cL$에서 시작한다. replan step은 $L$ step, 일반 step은 1 step이므로 사이클 경계는 항상
$L$의 배수에 맞는다. 모든 로봇은 사이클이 시작할 때마다 bid를 계산해서 게시한다.

### 3.2 Bid

DMA-RRT의 potential path improvement(식 5)를 따른다. bid는 지금 replan했을 때 남은 경로 비용이 줄어드는 양이고,
단위는 m이다(시간 단위 bid는 §7).

**현재 경로 비용.** 현재 경로 $P^{\mathrm{old}}$에서 로봇과 가장 가까운 점은
$n^\star = \arg\min_n \lVert P^{\mathrm{old}}_n - p_i \rVert$이고, 남은 경로는 $R = P^{\mathrm{old}}_{n^\star:}$이다.

$$
J^{\mathrm{cur}}_i = \lVert p_i - R_0 \rVert + \ell(R)
+ \beta_B\, \mathbb{1}\!\left[\min_{q \in R} d_{\mathcal{M}_i(k)}(q) < \bar r - \Delta x\right]
+ \beta_C\, \mathbb{1}\!\left[\mathrm{conflict}(R, t_k) \neq \varnothing\right]
$$

- $\beta_B = 100$: 남은 경로가 지금 장애물이나 보이는 로봇에 막혔을 때 더하는 비용.
- $\beta_C = 50$: 남은 경로가 다른 로봇의 공유 계획과 겹칠 때(§5.4) 더하는 비용.

**새 경로 비용.** 시작점 $s_i$는 직전 step의 DWA 예측 $\hat\tau_i(k-1)$의 끝점 $\hat p^{H}$이다. 이 점은 시각
$t_{k-1} + 1.0 = t_k + 0.9\,\mathrm{s}$, 즉 새 경로가 실제로 쓰이기 시작하는 시각의 예측 위치이다.
$\mathcal{T}$는 TimedDijkstra(§5.5)이다.

$$
P^{\mathrm{new}}_i = \mathcal{T}\big(\mathcal{M}_i(k), s_i, g_i;\; t_0 = t_{k+9}\big), \qquad
J^{\mathrm{new}}_i = \lVert s_i - p_i \rVert + \ell(P^{\mathrm{new}}_i) + \beta_C\,\mathbb{1}[\text{repair 후에도 conflict}]
$$

**Bid.**

$$
b_i(c) =
\begin{cases}
J^{\mathrm{cur}}_i - J^{\mathrm{new}}_i & P^{\mathrm{new}}_i \neq \varnothing,\;\; J^{\mathrm{cur}}_i - J^{\mathrm{new}}_i > \varepsilon \\
0 & \text{otherwise}
\end{cases}
\qquad \varepsilon = 0.5\,\mathrm{m}
$$

예: 4대, seed 0, robot 0의 사이클 1. 남은 경로가 공유 계획과 겹쳐서 $J^{\mathrm{cur}} = 35.88 + 50 = 85.88$ m이고,
TimedDijkstra로 피해 가는 새 경로는 $J^{\mathrm{new}} = 38.96$ m라서 $b = 46.92$ m다(1.6 m/s, `st_sweep5/dj_speed`).

$\beta_C$ 항 덕분에 공유 계획과 겹친 경로를 가진 로봇은 bid가 커지고, 토큰을 먼저 받아 경로를 바꾼다.

**bid의 크기와 우선순위.** $\beta_B$, $\beta_C$는 경로 길이 차이(보통 몇 m)보다 훨씬 크다. 그래서 bid의 크기가
대략 상황을 나누고, merit에서는 위 칸의 로봇이 먼저 토큰을 받는다.

| 상황 | bid |
|---|---|
| 현재 경로가 막혔고($\beta_B$) 새 경로는 뚫림 | 약 100 m 이상 |
| 현재 경로가 공유 계획과 겹치고($\beta_C$) 새 경로는 피함 | 약 50 m 이상 |
| 둘 다 문제없고 더 짧은 경로가 생김 | $\varepsilon$ – 몇 m |
| 개선이 $\varepsilon$ 이하, 또는 새 경로 없음 | 0 |

- 새 경로도 repair 후 conflict가 남으면 두 $\beta_C$가 상쇄되어 길이 차이만 남는다.
- 비용은 길이와 두 벌점뿐이다. 걸리는 시간, 기다림, 회전은 들어가지 않는다(이것을 바꾼 것이 §7).

**시작점의 예외.** 공유 없는 `merit_current`(§12)이거나 직전 step의 DWA 예측이 없으면(reset 직후) $s_i = p_i$이고,
$\lVert s_i - p_i \rVert = 0$이다.

DMA-RRT는 이미 자라 있는 tree에서 bid를 바로 읽는다. 여기서는 새 경로를 실제로 계산해야 비용을 알 수 있으므로,
bid마다 TimedDijkstra를 한 번 푼다. 이 경로는 bid에만 쓰고 채택하지 않는다. 토큰 보유자가 replan하면 §4의 방식으로
다시 푼다(둘의 차이는 부록 C.1).

### 3.3 Token 전달

사이클 $c$의 토큰 보유자 $h(c)$는 사이클 $c-1$의 bid로 정한다. 처음 보유자는 $h(0) = 0$이다.
$\mathcal{A}(c)$는 사이클 $c$ 시작 전에 도착하지 않은 로봇 중 $c-1$에 bid를 낸 로봇들이다.

$$
\mathcal{K}(c) = \mathcal{A}(c) \setminus \{h(c-1)\}\;\; (\text{비면 } \mathcal{A}(c)), \qquad
h(c) \sim \mathrm{Uniform}\Big(\arg\max_{j \in \mathcal{K}(c)} b_j(c-1)\Big)
$$

- 직전 보유자는 후보에서 뺀다(DMA-RRT와 같다).
- 동률이면 무작위로 하나를 고른다. 모든 bid가 0이면 후보 전체가 동률이다.
- $\mathcal{A}(c) = \varnothing$이면 직전 보유자가 아직 활성일 때 토큰을 유지하고, 아니면 보유자가 없다.
- 도착한 로봇은 팀에서 빠진다.
- **round robin**(`rr_*`)은 bid와 무관하게 직전 보유자 다음 번호의 활성 로봇에게 토큰을 넘긴다
  (DMA-RRT Sec. 7.2.1의 baseline).

### 3.4 Replan 규칙

$$
a_i(k) = \mathbb{1}\big[k = cL \;\wedge\; i = h(c) \;\wedge\; b_i(c) > 0\big]
$$

한 사이클에 경로를 바꾸는 로봇은 최대 한 대이다. 나머지 로봇은 기존 경로를 따라간다.
토큰은 $c-1$의 bid로 정하지만, replan 여부는 보유자의 $c$ 시점 bid로 정한다.

---

## 4. 어디서부터 replan하는가: Committed Start

새 경로는 step $k$의 정보로 계산되지만 step $k+9$부터 쓰인다. 그 사이 로봇은 1.6 m/s 기준으로 약 1.4 m를 간다.
현재 위치 $p_i(k)$에서 계획하면 경로를 바꾸는 순간 로봇은 이미 새 경로의 시작점을 지나 있다.

DMA-RRT는 다음 계획 사이클 동안 실행할 구간을 먼저 확정(commit)하고, 그 끝에서 다음 계획을 시작한다.
여기서는 DWA의 1 s 예측을 그 확정 구간으로 쓴다. step $k$의 예측 $\hat\tau_i(k)$에서 $\hat p^h$는 시각
$t_k + h\Delta t$의 예측 위치이다.

$$
\hat p_i = \hat p^{\,L-1}, \qquad
P^{\mathrm{new}}_i = \Big(p_i(k),\; \hat p^{1}, \dots, \hat p^{\,L-1},\; \mathcal{T}\big(\mathcal{M}_i(k), \hat p_i, g_i;\; t_0 = t_{k+9}\big)\Big)
$$

새 경로는 지금 위치에서 시작해 예측된 9 step을 지나고, $\hat p_i$에서 TimedDijkstra 경로로 이어진다.
그래서 DWA 예측이 맞는 만큼, 경로를 바꾸는 시각에 로봇은 경로 위에 있다.

- $\hat p_i$에서 계획하지 못하면 $p_i(k)$에서 계획한다.
- 예측이 없는 reset 직후에는 지연 없이 $p_i(k)$에서 계획한다.
- 지연을 없앤 설정($L = 1$, §9의 끝)에서는 확정할 구간이 없으므로 $p_i(k)$에서 계획한다.

---

## 5. Shared Timed Paths

### 5.1 PlanBoard 메시지

로봇 $i$는 경로를 채택할 때마다 메시지를 게시한다. reset 때의 첫 경로와 성공한 모든 replan이 여기에 해당한다.

$$
\mu = \big(i,\; k^{\mathrm{post}},\; P,\; [T]\big), \qquad |\mu| = 1 + 2|P|\ (+\,|P|)\ \text{floats}
$$

- $P$는 §4의 committed 구간을 포함한 경로 전체이다. 첫 점은 replan을 요청한 순간의 위치 $p_i(k)$이다.
- $T$는 각 점의 시각표다($T_0 = 0$). 기본값에서는 없고, tracker 시각표(§5.7)나 space-time 계획(§6)일 때 붙는다.
- $k^{\mathrm{post}}$는 계획한 시뮬레이터 step이다. replan에서는 $k+9$이다. 경로 첫 점의 시각은
  $t^i_0 = t_{k^{\mathrm{post}} - 9}$(committed 경로) 또는 $t_{k^{\mathrm{post}}}$이다.
- 메시지는 $k' > k^{\mathrm{post}}$인 step부터 보인다. 즉 한 step 늦게 도착한다.
  각 로봇에 대해 가장 최근의 보이는 메시지를 쓴다.

DMA-RRT의 계획에는 실제로 실행될 시각표가 붙어 있다. 여기서는 DWA가 시각표를 지키지 않으므로, 기본값에서는
메시지에 경로와 게시 시각만 담고 각 점의 시각은 받는 쪽이 추정한다(§5.2). 시각표가 붙어도 보내는 쪽의 추정일 뿐,
DWA가 그대로 따른다는 보장은 없다.

메시지의 시작 시각 $t^j_0$와 경로의 첫 점은 위치 정보(§1.2)에 따라 쓰이는 방식이 다르다.

- 위치 공유 O에서는 둘 다 예측에 쓰지 않는다. 예측은 매 step 아는 실제 위치 $p_j(k)$에서 출발한다.
- 위치 공유 X에서는 경로의 첫 점과 그 시각 $t^j_0$에서 예측을 시작한다.
- 보일 때만에서는 $j$를 마지막으로 본 시각이 $t^j_0$보다 이르거나 한 번도 못 봤을 때만 위치 공유 X와 같이
  $t^j_0$에서 시작한다. 그 밖에는 마지막으로 본 위치에서 시작한다.

### 5.2 위치 예측

step $k$에서 로봇 $i$는 다른 로봇 $j$가 시각 $\tau \geq t_k$에 어디 있을지 예측한다.
$j$의 최근 메시지 경로를 $P^j$(누적 호 길이 $\sigma^j$)로 두고, $j$의 현재 위치에서 가장 가까운 점을
$n^\star = \arg\min_n \lVert P^j_n - p_j(k) \rVert$로 둔다. $j$가 이 점부터 경로를 따라 속도 $\bar v$로 간다고 본다.

$$
s_j(\tau) = \mathrm{clip}\Big(\sigma^j_{n^\star} + \bar v\,(\tau - t_k),\;\; \sigma^j_{n^\star},\;\; \sigma^j_{\mathrm{end}}\Big),
\qquad
\tilde p_j(\tau) = P^j\big(s_j(\tau)\big), \qquad \bar v = 1.6\,\mathrm{m/s}
$$

- $P^j(\cdot)$는 호 길이에 대한 선형 보간이다.
- 위치 공유 O에서 예측은 게시 시각이 아니라 **지금의 실제 위치** $p_j(k)$에서 출발한다. DWA가 시각표를 지키지
  않아서, 게시 시각부터 계산하면 오차가 쌓이기 때문이다.
- 경로 끝에 닿으면 그 자리에 머문다고 본다.
- 보이는 메시지가 없거나 $j$가 이미 도착했으면 $\tilde p_j(\tau) = p_j(k)$이다.
- $\bar v$는 이 실행에서 관찰한 DWA 평균 속도이다. 실제로 멈춰 있는 로봇도 $\bar v$로 움직인다고 예측하게 된다(§15).

$\bar v$ 자리에 다른 값을 넣는 변형이 있다. 비교 결과는 [timing_sweep.md](../results/timing_sweep.md)에 있다.

| 변형 | 예측에 쓰는 것 |
|---|---|
| 기본 | $\bar v = 1.6\,\mathrm{m/s}$ |
| 가정 속도 2.0 | $\bar v = 2.0\,\mathrm{m/s}$ (자기 경로 시각에도 적용) |
| `*_measured` | 받는 로봇이 잰 $v_j = \mathrm{clip}(\lVert p_j(k) - p_j(k-10)\rVert / 1\,\mathrm{s},\, 0,\, 2.0)$. 처음 1 s는 $\bar v$ |
| tracker 시각표 | 메시지의 시각표 $T^j$. $n^\star$의 시각을 지금으로 본다 |

시각표가 있으면 호 길이 대신 시각으로 보간한다.

$$
t_j(\tau) = \mathrm{clip}\Big(a_j + (\tau - t_k),\;\; a_j,\;\; T^j_{\mathrm{end}}\Big),
\qquad a_j = T^j_{n^\star},
\qquad
\tilde p_j(\tau) = P^j\big(t_j(\tau)\big)
$$

여기서 $P^j(\cdot)$는 시각 $T^j$에 대한 선형 보간이고, $a_j$는 로봇이 지금 시각표의 어디에 있는지(기준 시각)다.
대기가 있는 시각표(§6)와 진행률(§8.2)은 $a_j$와 기울기를 바꾼다.

**위치 공유 X**이면 $p_j(k)$를 쓰지 않는다. DMA-RRT처럼 메시지만으로 예측한다. 경로 첫 점의 시각 $t^j_0$부터 흐른
시간만큼 경로를 따라 이동했다고 본다.

$$
s_j(\tau) = \mathrm{clip}\big(\bar v\,(\tau - t^j_0),\; 0,\; \sigma^j_{\mathrm{end}}\big)
\quad\text{또는}\quad
t_j(\tau) = \mathrm{clip}\big(\tau - t^j_0,\; 0,\; T^j_{\mathrm{end}}\big)
$$

- 메시지가 아직 보이지 않을 때(reset 직후 1 step)와 도착한 뒤에는 예외로 $p_j(k)$를 쓴다.
- `*_measured`와 함께 쓸 수 없다. 측정 속도는 위치가 필요하기 때문이다.

**보일 때만**이면 로봇 $i$는 자기 lidar에 보이는 로봇의 위치만 안다. 로봇 $j$의 중심에서
$r + 0.3 = 1.3\,\mathrm{m}$ 안에 scan 점이 있으면 보이는 것으로 보고, 그때의 $(p_j(k), k)$를 기록한다.
예측의 기준점은 마지막으로 본 $(p_j(k_s), k_s)$이다. 위 식에서 $p_j(k)$를 $p_j(k_s)$로, $t_k$를 $t_{k_s}$로 바꾼다.

- 지금 보이면 $k_s = k$라서 위치 공유 O와 같다.
- $k_s < k^j_0$(본 뒤에 $j$가 새 경로를 보냄)이거나 한 번도 못 봤으면 위치 공유 X의 식을 쓴다.
- 보이면 정확한 위치를 쓰고, 어느 로봇인지 안다고 가정한다. `*_measured`와 함께 쓸 수 없다.

### 5.3 Conflict 판정

로봇 $i$가 자기 경로 $P$를 시각 $t_0$부터 $\bar v$로 따라간다고 보고, 각 점에 시각 $t_n = t_0 + \sigma_n / \bar v$를
붙인다. 시각표가 있으면 $t_n = t_0 + T_n$이다.

- tracker 시각표에서 $T$는 로봇의 지금 상태(방향, 속도, 각속도)에서 시작한 rollout이다(§5.7, 최대 $T_{\mathrm{hor}} + W$).
- space-time 계획(§6)에서 자기 남은 경로는 자기 시각표를 쓴다.
- `*_measured`에서도 자기 경로에는 $\bar v$를 쓴다.

$t_n \le t_0 + T_{\mathrm{hor}}$인 점만 3개 간격으로 골라 쓴다($T_{\mathrm{hor}} = 15\,\mathrm{s}$).
속도 추정이 틀릴 수 있으므로 상대의 시각을 $\pm W$($W = 1\,\mathrm{s}$, ST + 판정(space-time 기본)이면 $0.5\,\mathrm{s}$, §6.4)만큼 어긋나게 해서도 비교한다.
점 $n$에서 로봇 $j$와 conflict라는 것은 다음을 뜻한다.

$$
\exists\, \eta \in \{-W,\, 0,\, +W\}: \quad
\Big\lVert P_n - \tilde p_j\big(\max(t_n + \eta,\; t_k)\big) \Big\rVert < d_c, \qquad d_c = 2.3\,\mathrm{m}
$$

$\mathrm{conflict}(P, t_0)$는 conflict인 점 가운데 가장 이른 시각 $t_c$와 상대 로봇 $j$를 돌려준다.
conflict가 없으면 $\varnothing$이다. 같은 시각에 여러 로봇과 conflict이면 로봇 번호가 작은 쪽을 고른다
(변형: 그 시각에 가장 가까운 쪽).

### 5.4 Bid에서의 conflict

§3.2의 두 $\beta_C$ 항이 여기서 나온다.

- $J^{\mathrm{cur}}$: 남은 경로 $R$을 지금 시각 $t_k$부터 따라간다고 보고 conflict를 판정한다.
- $J^{\mathrm{new}}$: TimedDijkstra가 repair를 다 써도 conflict를 없애지 못했으면 표시를 남긴다.

### 5.5 TimedDijkstra

$\mathcal{T}(\mathcal{M}, s, g; t_0)$는 conflict가 없어질 때까지 경로를 고치는 Dijkstra이다.
매 repair마다 상대 로봇이 conflict 시각 전후에 있을 위치를 원판 장애물로 지도에 추가하고, 다시 계획한다.

```
D ← ∅                                                       # 지금까지 추가한 원판 중심
last ← ∅
for r = 0, 1, ..., R_max:                                    # R_max = 8 → Dijkstra 최대 9번 (ST + 판정이면 4, §6.4)
    P ← G(M ⊕ Disc(D, ρ), s, g)                              # ρ = 1.3 m
    if P = ∅: break                                          # 원판이 길을 막음
    last ← P
    if conflict(P, t0) = ∅: return P                          # 성공
    (t_c, j) ← conflict(P, t0)
    C ← { p̃_j(max(t_c + q, t_k)) : q = -1, -0.75, ..., +1 }  # 0.25 s 간격 9개
    C ← { c ∈ C : ‖c − s‖ > κ and ‖c − g‖ > κ }               # κ = ρ + r + 0.2 = 2.5 m
    if C = ∅: break
    D ← D ∪ C
if last = ∅: return G(M, s, g)                                # 원판 없이 (표시 없음)
return last, 표시 "conflict 남음"
```

- 원판은 누적된다. $r$번째 계획은 그때까지 나온 모든 conflict 구간을 함께 피한다.
- Dijkstra는 원판도 $\bar r$만큼 inflate한다. 그래서 경로 중심은 원판 중심에서 $\rho + \bar r = 2.4\,\mathrm{m}$
  이상 떨어진다. 이는 $d_c = 2.3\,\mathrm{m}$보다 크다.
- 시작점이나 목표에서 $\kappa$ 안에 있는 원판은 넣지 않는다. 그런 원판은 길을 아예 막는다.
- reset 때의 첫 계획(step 0)은 메시지가 없으므로 원판 없이 계획한다.
- TimedDijkstra는 경로의 **모양**만 바꾼다. 멈춰서 기다리는 계획은 만들 수 없다(이것을 바꾼 것이 §6).

### 5.6 DWA penalty

DWA 후보의 각 step 위치 $p_m^h$를 같은 시각의 다른 로봇 예측 위치 $q_j^h = \tilde p_j(t_k + h\Delta t)$와 비교한다.

$$
V_m = \sum_{j \neq i} \sum_{h=1}^{H} \max\!\big(0,\; d_D - \lVert p_m^h - q_j^h \rVert\big), \qquad d_D = 2\bar r = 2.2\,\mathrm{m}
$$

$$
J'(\tau_m) =
\begin{cases}
J(\tau_m) + \lambda\,(1 + V_m) & J(\tau_m) < \infty,\;\; V_m > 0 \\
J(\tau_m) & \text{otherwise}
\end{cases}
\qquad \lambda = 1000
$$

§2.2의 lidar 충돌 검사($\infty$)는 그대로 남는다. penalty는 충돌하지 않는 후보들 사이의 순위만 바꾼다.
즉 예측 위치에 가까워지는 후보는 다른 후보도 모두 penalty를 받을 때만 고른다.

### 5.7 Tracker 시각표

CL-RRT/DMA-RRT의 closed-loop 예측처럼, 경로를 따라가는 unicycle을 rollout해서 각 점의 시각을 정한다.
이 시각표는 시각을 정하는 데만 쓴다. 로봇은 여전히 DWA로 움직인다.

- **추종기**: 경로 위 앞보기 점 $\ell = 1.0\,\mathrm{m}$(로봇 반지름)를 향하는 pure pursuit이다.
  - 곡률을 유지하면서 $|\omega| \le 2\,\mathrm{rad/s}$가 되도록 속도를 낮춘다.
  - 경로 끝에서 멈출 수 있도록 감속한다: $v \le \sqrt{2a\,\max(s_{\mathrm{remain}} - 0.2,\, 0)}$. 0.2 m는 끝점 허용 거리다.
  - 앞보기 점이 뒤에 있으면 제자리에서 돈다(DWA에는 후진이 없다).
- **한계**: DWA와 같다. $v \in [0, 2]\,\mathrm{m/s}$, $|\omega| \le 2\,\mathrm{rad/s}$, 가속도 2.5 m/s², 각가속도
  4 rad/s², $\Delta t = 0.1\,\mathrm{s}$. 옆방향 속도($|v_y| \le 0.1$)는 무시한다.
- **진행과 시각**: 매 step 앞보기 거리 안에서 가장 가까운 경로 점까지 진행한 것으로 보고, 그 사이 점들에는 호 길이
  비율로 시각을 나눠 준다.
- **대상**: 장애물과 다른 로봇은 보지 않는다. 즉 혼자 달릴 때의 시각이다. 60 s 안에 끝나지 않으면 나머지는
  $\bar v$로 채운다.

보내는 쪽(§5.1의 $T$):

$$
T = \big(0,\; \Delta t,\; \dots,\; 8\Delta t,\;\; 9\Delta t + \mathrm{track}(P_{9:},\, \theta_i, v_i, \omega_i)\big)
$$

committed 구간(§4의 DWA 예측 9 step)은 DWA의 0.1 s 간격을 그대로 쓴다. 나머지는 게시할 때 로봇의 상태에서
시작한 rollout이다. committed가 아니면 경로 전체를 rollout한다. 앞보기 $\ell$을 고른 과정은 부록 C.3에 있다.

---

## 6. 기다릴 수 있는 계획: Space-time A\*

TimedDijkstra(§5.5)는 원판을 피해 **돌아가는** 길만 찾는다. 상대가 지나갈 때까지 잠깐 서 있는 편이 빠를 때도
마찬가지다. Space-time A\*는 위치와 시각을 함께 탐색해서, 기다리는 계획도 만든다.
공유 변형에서 $\mathcal{T}$ 자리에 들어간다. bid의 새 경로(§3.2)와 채택하는 경로(§4) 모두 이것으로 계획하고,
계획을 찾지 못하면 TimedDijkstra로 계획한다.

### 6.1 탐색

**1단계: 상태.** 상태는 격자 셀 $(i, j)$와, 새 경로를 쓰기 시작하는 시각 $t_0 = t_{k+9}$부터 잰 시각 $t$이다.
시각은 연속값이고, 닫힌 집합에는 1 s 단위 bin으로 묶어서 넣는다(Hybrid A\*가 상태를 칸으로 묶는 것과 같다).

$$
s = (i, j, t), \qquad b(t) = \lfloor t / \Delta_b \rfloor, \qquad \Delta_b = 1\,\mathrm{s}
$$

**2단계: 행동과 걸리는 시간.** 8방향 이웃 셀로 가거나, 같은 셀에서 다음 bin이 시작될 때까지 기다린다.
이동 속도 $v_p$는 계획의 속도다(6.3절).

$$
\text{이동: } t' = t + \frac{\lVert (\Delta i, \Delta j) \rVert\, \Delta x}{v_p}, \qquad
\text{대기: } t' = \big(b(t) + 1\big)\Delta_b
$$

예: $v_p = 1.6$ m/s이면 한 칸 이동이 0.0625 s, 대각선 이동이 0.088 s다.
대기는 장애물이 있는 bin($b < B$) 안에서만 쓴다. 그 뒤에는 기다려도 얻는 것이 없다.

**3단계: bin마다 막힌 셀.** 다른 로봇 $j$의 예측 위치(§5.2)를 0.25 s 간격으로 뽑는다. bin $b$에는 그 bin의 앞뒤로
0.5 s 넓힌 구간 $(b - 0.5,\; b + 1.5)$ s의 표본을 모두 원판으로 넣는다. 원판 반지름은 TimedDijkstra와 같은
$\rho + \bar r = 2.4$ m다.

$$
\mathcal{B}_b = \bigcup_{j \neq i}\;\bigcup_{u \in U_b} \Big\{ q : \big\lVert q - \tilde p_j(t_0 + u) \big\rVert \le \rho + \bar r \Big\},
\qquad U_b = \{-0.5, -0.25, 0, \dots\} \cap (b - 0.5,\; b + 1.5)
$$

- 시작점이나 목표에서 $\kappa = 2.5$ m 안의 원판은 넣지 않는다(§5.5와 같다).
- $B = \lceil T_{\mathrm{hor}} / \Delta_b \rceil = 15$ bin 뒤는 비어 있다고 본다.
- 상태 $(i, j, t)$는 셀이 지도 $\mathcal{M}_i(k)$(inflate)에서 비어 있고, $(i, j) \notin \mathcal{B}_{b(t)}$일 때만 쓸 수 있다.

예: 4대, seed 0, robot 0이 step 79에 계획할 때, bin마다 다른 3대 × 표본 7개 = 21개의 원판이 15개 bin에 놓였다.

**4단계: 비용과 휴리스틱.** 비용은 도착 시각이다. 휴리스틱은 (원판 없는) 지도의 Dijkstra 거리장 $D_g$를 $v_p$로
나눈 값이다. 원판과 기다림은 시각을 늦추기만 하므로, 휴리스틱은 남은 시간을 과대평가하지 않는다.

$$
f(s) = t + \frac{D_g(i, j)}{v_p}
$$

**5단계: 경로와 대기.** 목표 셀에 처음 닿은 상태에서 거꾸로 되짚어 경로와 시각표를 얻는다. 같은 셀이 이어지는
구간이 대기다. 대기는 같은 점을 도착 시각과 출발 시각으로 두 번 적어서 나타낸다.

예: 위의 계획(robot 0, step 79, $v_p = 1.6$ m/s)은 길이 25.0 m로 이동만 15.6 s다. 여기에 대기 두 번이 들어갔다.
한 번은 $t_0$ 뒤 1.86 s부터 4.0 s까지(2.14 s), 다른 한 번은 4.69 s부터 5.0 s까지(0.31 s)다.
그래서 도착은 $t_0$ 뒤 18.08 s다. 확장한 상태는 9,983개였고, 0.04 s 걸렸다.

### 6.2 공유와 실행

**6단계: 공유 시각표.** 메시지의 경로는 committed 구간(시각 0, 0.1, …, 0.8 s)과 계획(시각 $0.9\,\mathrm{s} + t$)을
이은 것이다(§4, §5.1). 받는 쪽은 §5.2의 시각 보간으로 예측한다. 다만 기준 시각 $a_j$는 대기를 반영한다.
로봇이 대기 점에 있으면, 경로를 시작한 뒤 흐른 시간으로 그 대기의 어디쯤인지 정한다.

$$
a_j =
\begin{cases}
\mathrm{clip}\big(t_k - t^j_0,\;\; T^j_{\mathrm{arr}},\;\; T^j_{\mathrm{dep}}\big) & P^j_{n^\star}\text{가 대기 점} \\
T^j_{n^\star} & \text{그 밖}
\end{cases}
$$

자기 경로의 conflict 판정(§5.3)과 bid에서도 같은 방식으로 자기 시각표를 쓴다.

**7단계: 실행.** DWA는 대기 점에서 출발 시각까지 멈춘다. 출발 시각 전에는 DWA의 참조 경로를 대기 점에서 끝내서,
로봇이 그 점에 서 있게 만든다. 출발 시각보다 늦게 대기 점에 닿으면 기다리지 않는다. 대기 사이의 구간에서는 DWA가
시각표 없이 평소처럼 달린다.

### 6.3 계획 속도와 시각 모델

$v_p$와 계획의 시각을 만드는 방법은 다섯 가지다. 모델은 다른 로봇의 예측이 아니라 **자기 계획**의 시각을 정한다.

| 시각 모델 | 계획 시각 | 예 (4대, seed 0–19, 채택된 계획) |
|---|---|---|
| speed | $v_p = \bar v$ (1.6 또는 2.0 m/s) | 211개 모두 1.6 m/s |
| measured | $v_p = \mathrm{clip}\big(\mathrm{mean}\{\lVert v_i(t)\rVert : t \in [t_k - 3, t_k],\ \lVert v_i\rVert \ge v_{\mathrm{mov}}\},\ 1.0,\ 2.0\big)$. 표본이 5개 미만이면 $\bar v$ | 243개, 중앙값 1.72 m/s, 범위 1.0–2.0 |
| tracker | $v_p$ = 지금 경로의 남은 부분을 tracker로 달린 평균 속도(clip 1.0–2.0). 찾은 계획을 tracker로 다시 시간을 매긴다(아래) | 194개, 중앙값 1.94 m/s. 다시 매긴 시각 채택 156개, 거부 38개 |
| start | $t(s) = t_{\mathrm{start}} + s / v_{\mathrm{cruise}}$ (아래) | 결과 없음 |
| start_tracker | start로 탐색하고 tracker로 다시 시간을 매긴다 | 결과 없음 |

$v_{\mathrm{mov}} = 0.3$ m/s가 기본이다. 1.0 m/s로 올리면 가속·감속 구간이 빠진다.

**tracker로 다시 시간 매기기.** 계획을 대기에서 끊어 조각으로 나누고, 조각마다 tracker(§5.7)로 시각을 매긴다.
첫 조각은 로봇의 지금 상태에서, 대기 다음 조각은 정지 상태에서 출발한다. 대기는 계획한 출발 시각에 끝나고,
늦게 도착했으면 도착하자마자 끝난다. 새 시각의 어느 점(대기는 걸친 모든 bin)이 그 bin의 막힌 셀에 들어가면
새 시각을 버리고 탐색의 시각을 쓴다.

**start 모델.** 출발에서 잃는 시간과 순항 속도를 로봇의 한계(tracker)로 정한다. clip은 하지 않는다.

- $v_{\mathrm{cruise}} = L / T$: 지금 경로의 남은 부분을 tracker가 $v_{\max}$로, 경로 방향을 보고 출발해서 달린 평균
  속도다. 그래서 경로의 굽이와 끝의 정지만 이 속도를 낮춘다.
- $t_{\mathrm{start}}$: 첫 이동 방향의 8 m 직선을 tracker가 로봇의 상태(속도, 방향, 각속도)에서 출발해 달린 시간에서,
  $v_{\max}$로 정렬해 출발했을 때의 시간을 뺀 값이다. 상태는 새 경로가 시작되는 곳의 것이다(지금, 또는 committed
  start이면 DWA 예측의 끝).
- 탐색에서 출발 셀을 떠나는 이동과 대기 뒤의 이동에 그 방향의 $t_{\mathrm{start}}$를 더한다. 대기 뒤에는 정지 상태에서,
  대기로 들어온 이동의 방향을 보고 있다고 본다.

예: 정지해서 이동 방향을 보고 있으면 $t_{\mathrm{start}} = 0.4$ s, 정지해서 90° 돌아 있으면 0.8 s, 정지해서 180° 돌아
있으면 1.5 s, 2.0 m/s로 반대 방향으로 달리고 있으면 1.9 s다.

**TimedDijkstra로 대신 계획한 경로**(탐색 실패, reset)에도 같은 모델로 시각표를 붙인다. speed 모델만 시각표 없이
보낸다(받는 쪽이 $\bar v$로 추정).


### 6.4 ST + 판정 (기본, `--no_st_judge`로 끔)

6.1의 탐색은 원판을 bin 앞뒤 0.5 s로 놓고 시작점·목표 $\kappa$ 안의 원판을 뺀다. bid의 conflict 판정(§5.3)은
$\pm W$로 보고 원판 제외가 없다. 그래서 탐색이 찾은 새 경로가 판정에 걸릴 수 있다. 판정이 없으면(`--no_st_judge`, 2026-12-04 전의 space-time 결과) 이것을
검사하지 않아 새 경로에 벌점이 붙지 않는다($J^{\mathrm{new}}$의 표시 없음, §5.4). ST + 판정은 두 기준을 맞춘다. `--planner spacetime`의 기본이다.

**1단계: 원판 시각.** bin $b$의 원판 구간을 $(b - W,\; b + 1 + W)$로 한다(6.1의 0.5 s 대신 $W$).
ST + 판정의 $W = 0.5$ s에서는 6.1과 같은 구간이 된다. 탐색을 판정에 맞춰 넓히는 대신 판정을 탐색에 맞춰 좁힌 셈이다.

**2단계: 검사와 다시 찾기.** 계획을 게시될 시각표 그대로 $\mathrm{conflict}(P, t_0)$로 검사한다. 걸리면
TimedDijkstra(§5.5)처럼 상대 $j$의 예측 위치 $\tilde p_j(t_c + q)$, $q = -W, -W + 0.25, \dots, +W$를 원판으로 더하는데,
여기서는 각 원판을 자기 시각의 bin에만 넣고 다시 탐색한다. 원판은 누적되고 $\kappa$ 안의 것은 뺀다. 최대 $R_{\max}$번.

**3단계: 남은 conflict.** 더할 원판이 없거나(conflict가 출발점·목표 옆), 원판이 길을 막거나, $R_{\max}$번을 다 쓰면
마지막 계획을 쓰고 $J^{\mathrm{new}}$에 conflict 벌점(50)을 붙인다.

**4단계: 값.** ST + 판정은 모든 로봇의 $W$를 0.5 s로, $R_{\max}$를 4로 바꾼다(`spacetime.set_judge`; 대신 계획한
TimedDijkstra도 같은 값). ±1 s · 8번과 비교해 도착과 충돌은 구분되지 않았고 계산 시간은 줄었다. 5번째부터의 다시 찾기는
같은 원판으로 같은 경로를 냈다. 판정이 없으면 $W = 1$ s, $R_{\max} = 8$이다(Dijkstra와 같음). 결과는 README의
ST + 판정 소절에 있다.

남는 conflict는 대부분 출발점 바로 옆에서 난다. 출발점에서 $\kappa$ 안에는 원판을 넣지 않으므로 다시 찾기로는
풀리지 않는다.

---

## 7. 시간 bid

§3.2의 bid는 남은 **길이**의 개선이라 기다림을 비용으로 보지 못한다. space-time 계획(§6)의 길이는 대기가 있어도
같으므로, 길이 bid로는 "돌아가는 길"과 "기다리는 길"을 구분하지 못한다. 시간 bid는 도착 시각의 개선으로 잰다.
space-time 계획과 함께만 쓴다.

**1단계: 현재 경로의 남은 시간.**

$$
T^{\mathrm{cur}}_i = T^{\mathrm{drive}}_{\mathrm{cur}} + W_{\mathrm{cur}}
+ \frac{\beta_B}{v_p}\,\mathbb{1}[\text{막힘}] + C_{\mathrm{cur}}
$$

- $W_{\mathrm{cur}}$: 자기 시각표에 남은 대기 시간.
- $T^{\mathrm{drive}}_{\mathrm{cur}}$: 시각표의 남은 시간에서 대기를 뺀 값(`time`). 또는 남은 길이를 지금의 $v_p$로
  나눈 값(`time_now`). 시각표는 계획할 때의 속도로 만든 것이라, measured 모델에서는 둘이 다르다.
  시각표가 없으면 $(\lVert p_i - R_0 \rVert + \ell(R)) / v_p$다.
- $C_{\mathrm{cur}}$: conflict 벌점. 기본은 $\beta_C / v_p$다. `wait` 벌점이면 아래의 $w^\star$다.

**2단계: 새 계획의 시간.**

$$
T^{\mathrm{new}}_i = (t_0 - t_k) + T^{\mathrm{drive}}_{\mathrm{new}} + W_{\mathrm{new}}
\qquad (+\, \beta_C / v_p \text{: TimedDijkstra로 대신 계획했고 conflict가 남음})
$$

$t_0 - t_k = 0.9$ s는 committed 구간이다.

**3단계: bid.**

$$
b_i(c) = T^{\mathrm{cur}}_i - T^{\mathrm{new}}_i \quad (\le \varepsilon_t \text{이면 } 0), \qquad \varepsilon_t = 0.5\,\mathrm{s}
$$

예: 4대, seed 0, 1.6 m/s, robot 1의 사이클 4. 현재 경로는 conflict가 있어서
$T^{\mathrm{cur}} = 24.39 + 0 + 0 + 31.25 = 55.64$ s다($\beta_C / v_p = 50 / 1.6$).
새 계획은 $T^{\mathrm{new}} = 0.9 + 19.30 + 0.84 = 21.04$ s로, 0.84 s를 기다린다. 그래서 $b = 34.6$ s다.

**wait 벌점.** 지금 경로에서 conflict를 없애는 가장 짧은 대기 $w^\star$를 벌점으로 쓴다. 기다리기만 하면 풀리는
conflict는 그만큼만 비싸다.

$$
w^\star = \min\Big\{ w \in \{0.5, 1.0, \dots, 10\}\ \mathrm{s} \;:\; \exists\, n \in \mathcal{N}:\
\mathrm{conflict}\big(R \text{에서 점 } n \text{에 } w \text{만큼 대기},\ t_k;\ T_{\mathrm{hor}} + w\big) = \varnothing \Big\}
$$

- $\mathcal{N}$은 첫 conflict 지점에서 1, 2, 3, 4, 6, 8 m 앞의 점들과 지금 위치다. 늦은 점부터 시험한다.
- 대기 뒤의 시각은 모두 $w$만큼 밀린다. 검사 범위도 $w$만큼 늘린다.
- 10 s까지 기다려도 안 풀리면(정면으로 마주 오는 경우) 기본 벌점 $\beta_C / v_p$를 쓴다.
- $\beta_B$ 벌점은 그대로 둔다. 기다려도 장애물은 없어지지 않는다.

---

## 8. 시각표 기반 조정의 보강 (실험 전)

space-time 계획(§6)과 함께 쓰는 세 가지 보강이다. 코드는 있지만 실행 결과는 아직 없다. 아래 예의 값은 식에서
계산한 것이다.

### 8.1 Conflict 범위 $T_d$

conflict 검사(§5.3)와 space-time 탐색의 장애물(§6.1)을 15 s가 아니라 다음 시간까지만 본다.

$$
T_d = N\,T_c + T_{\mathrm{lat}} + \frac{v_{\max}}{a_{\max}}
$$

로봇이 토큰을 받기까지 최대 $N$ 사이클을 기다리고(직전 보유자만 빠지므로 보장은 아니다), 새 경로는
$T_{\mathrm{lat}}$ 뒤에 쓰이고, $v_{\max}$에서 멈추는 데 $v_{\max}/a_{\max}$가 걸린다. 이보다 먼 conflict는 다음
replan에서 고칠 시간이 있다고 본다.

예: $N = 4$이면 $T_d = 4 + 0.9 + 2.0/2.5 = 5.7$ s, $N = 8$이면 9.7 s다. bin 수 $B$도 $\lceil T_d \rceil$이 된다.

### 8.2 진행률 $\rho$

시각표가 있는 로봇이 최근 1 s 동안 시각표를 얼마나 따라왔는지 재서, 예측의 기울기로 쓴다.
늦게 가는 로봇은 늦게, 멈춘 로봇은 멈춰 있다고 예측한다.

$$
\rho_j = \max\!\left(\frac{a_j(t_k) - a_j(t_k - 1\,\mathrm{s})}{1\,\mathrm{s}},\; 0\right), \qquad
t_j(\tau) = \mathrm{clip}\big(a_j + \rho_j (\tau - t_k),\; a_j,\; T^j_{\mathrm{end}}\big)
$$

- $a_j$는 §5.2와 §6.2의 기준 시각이다. 지난 1 s 안에 경로가 바뀌었거나 시각표가 없으면 $\rho_j = 1$이다.
- 예측의 기준이 지금 위치일 때만 쓴다(위치 공유 O, 또는 보일 때만에서 지금 보이는 로봇). $a_j(t_k - 1\,\mathrm{s})$는
  그 로봇의 실제 궤적 기록으로 잰다. 즉 1 s 전의 정확한 위치도 안다고 가정한다.
- 자기 남은 시각표도 같은 $\rho_i$로 늘린다(남은 시각 / $\rho_i$). $\rho_i = 0$이면 그 자리에 머문다고 본다.

### 8.3 Hold

replan하지 않는 사이클에서, 자기 경로의 첫 conflict가 replan으로 피하기에 너무 가까우면 한 사이클 멈춘다.

$$
t_c - t_k < T_h = T_c + T_{\mathrm{lat}} + \frac{v_{\max}}{a_{\max}}
\;\;\wedge\;\; j \text{가 아직 달림}
\;\;\wedge\;\; \big(b_i(c-1),\, i\big) < \big(b_j(c-1),\, j\big)
$$

- 세 조건이 모두 맞으면, 로봇 $i$는 경로 위로 정지 거리 $v_i^2 / (2a_{\max})$ 앞의 점에서 $t_k + T_c$까지 기다린다.
  상대 $j$는 지난 사이클의 bid가 더 크거나, 같으면 번호가 더 크다.
- 다음 사이클에 다시 판단한다. 계획과 공유 경로는 그대로 두므로, 다른 로봇은 진행률(§8.2)로 멈춘 것을 안다.

예: $T_h = 1 + 0.9 + 0.8 = 2.7$ s다. 1.6 m/s로 달리던 로봇은 $1.6^2 / 5 = 0.51$ m 앞에서 멈춘다.

---

## 9. 시각 대신 칸을 예약하기: Cell Coordination

§5–§8은 경로와 시각을 공유하고 예측으로 피한다. 예측이 틀리면 피하지 못한다. Cell coordination은 시각을 공유하지
않고, 기둥 사이의 칸을 **예약**해서 한 칸에 한 로봇만 있게 한다. PIBT / Causal-PIBT [Okumura et al.]의 우선순위와
우선순위 상속을 연속 공간의 로봇에 맞춘 것이다.

**1단계: 칸 나누기.** 기둥의 모서리를 따라 지도를 $9 \times 9$ 띠 셀로 자른다. 띠 번호 $(I, J)$가 둘 다 짝수면
**정사각형 칸**(네 기둥 사이, 또는 지도 가장자리), 하나만 홀수면 **틈**(두 기둥 사이, 길이 2.1 m), 둘 다 홀수면 기둥이다.
정사각형 칸은 $5 \times 5 = 25$개다. 예약하는 것은 정사각형 칸이고, 틈은 두 칸 사이의 통로일 뿐이다.

$$
\mathrm{need}(c) =
\begin{cases}
\{c\} & c \text{가 정사각형 칸} \\
\{\text{틈 } c \text{의 양 끝 칸}\} & c \text{가 틈}
\end{cases}
$$

**2단계: 보유와 요청.** 로봇 $i$는 자기 위치의 칸을 보유한다: $H_i \supseteq \mathrm{need}(\mathrm{cell}(p_i))$.
경로를 따라 3 m 앞까지 지나갈 칸들을 차례로 요청한다. 위치에도 요청에도 없는 칸은 놓는다.
로봇은 틈의 양 끝 칸을 다 보유할 때만 틈에 들어갈 수 있다. 그래서 중심이 자기 칸 안에 있는 한, 두 로봇의 중심은
틈 하나(2.1 m) 이상 떨어진다. 이는 $2r = 2.0$ m보다 크다.

**3단계: 허가.** 우선순위 순서 $\pi$대로 요청을 처리한다(기본은 robot 0이 가장 높고, 순서가 바뀌지 않는다).
요청한 칸 $q$에 대해 다음과 같이 한다.

| $q$의 상태 | 결과 |
|---|---|
| 아무도 보유하지 않음 | 허가 |
| 더 높은 로봇이 보유 | 거절, 기다림 |
| 더 낮은 로봇이 미리 보유했고, 그 로봇이 4.2 m 이상 떨어져 있음 | 빼앗음(그 로봇은 멈출 수 있다) |
| 더 낮은 로봇이 그 칸 안에 있음 | 거절하고, 그 로봇을 민다(4단계) |

한 로봇의 요청은 처음 거절된 칸에서 멈춘다.

**4단계: 비켜 주기(우선순위 상속).** 밀린 로봇 $h$가 다음 칸을 이미 받아서 떠나는 중이 아니면, 비어 있는 이웃 칸으로
비켜 준다. 이웃 칸은 다음 순서로 고른다.

$$
\text{이웃 칸 } q \text{의 순위} = \Big(\ \mathbb{1}\big[q \in \textstyle\bigcup_{\pi(r) < \pi(h)} (H_r \cup \text{요청}_r)\big],\ \
d_{\mathrm{BFS}}(q, g_h),\ \ q\ \Big)
$$

즉 더 높은 로봇들이 쓰지 않는 칸, 그중 자기 목표에 가까운 칸이다. 그 칸의 중심에서 0.5 m 안에 들어가면 비켜 주기가
끝나고, 상대가 지나간 뒤 경로로 돌아간다.

**5단계: DWA가 따를 경로.** 비켜 주는 동안은 그 칸의 중심까지의 직선을 따른다. 그 밖에는 자기 경로를 따르되,
아직 받지 못한 칸(또는 양 끝을 다 받지 못한 틈)의 1.2 m 앞에서 경로를 끝내서 그 자리에 서게 한다.

**6단계: 누가 언제 replan하는가.** 칸 예약은 움직임만 제한하고, 경로를 바꾸는 규칙은 따로 정한다.

| 규칙 | 내용 |
|---|---|
| 토큰 (기본) | §3과 같다 |
| fixed | 토큰 없이 모든 로봇이 사이클마다 한 번, 우선순위 순으로 $T_c \cdot \mathrm{rank}/N$씩 어긋난 시각에 판단한다. $b_i > 0$이면 replan |
| delay | fixed와 같고, 우선순위가 지연을 따른다. 기다리거나 비켜 준 시간이 바로 위 로봇보다 3 s 이상 길면(또는 위 로봇이 도착했으면) 자리를 바꾼다. 1 s마다 한 칸씩, 비켜 주기가 진행 중일 때는 바꾸지 않는다 |
| wait | 사이클도 없다. 칸을 거절당한 로봇이 그때 판단한다. 한 로봇이 판단하면 그 새 경로가 쓰일 때까지($L$ step) 다른 로봇은 기다리고, 우선순위가 높은 로봇부터 판단한다. 같은 칸을 다시 거절당하면 3 s 뒤에 다시 판단한다. 비켜 주기에서 돌아온 로봇은 replan한다. 우선순위는 delay와 같다 |

wait 규칙에는 두 가지를 더할 수 있다.

- **push replan**: 밀린 로봇이 이웃 칸으로 비켰다 돌아오는 대신, 미는 로봇의 칸(보유, 요청, 경로 8 m 앞까지)과 다른
  로봇들이 보유한 칸을 피해 목표까지 다시 계획한다. 그런 경로가 없으면 4단계처럼 비켜 준다.
- **claims**: 다른 로봇의 경로가 6 m 안에 요청할 칸도 "곧 보유할 칸"으로 본다(7단계의 $D$와 우회 후보에 쓴다).

**7단계: 칸을 고려한 bid.** 시간으로 잰다. 다른 로봇이 보유한 칸을 지나가야 하면, 그 칸마다 $\tau$초를 기다린다고 본다.

$$
T(P) = \frac{\ell(P)}{\bar v} + D(P), \qquad
D(P) = \tau \cdot \big|\{ q \in \mathrm{need}(P_{\le 12\,\mathrm{m}}) : q \text{를 다른 로봇이 보유} \}\big|
+ 100\,\mathbb{1}[P \text{가 도착한 로봇의 칸을 지남}]
$$

$$
b_i = T(R) - \big(T_{\mathrm{lat}} + T(P^{\mathrm{new}})\big) \quad (\le 0.5\,\mathrm{s} \text{이면 } 0)
$$

- 새 경로 후보는 둘이다. 하나는 그냥 계획한 경로, 다른 하나는 다른 로봇이 보유한 칸을 막고 계획한 우회 경로다.
  $T$가 작은 쪽을 고른다. 즉 칸이 풀리기를 기다릴지, 돌아갈지를 $\tau$로 정한다.
- 도착한 로봇의 칸은 항상 막는다. 그 로봇은 떠나지 않는다.
- $\beta_B$, $\beta_C$ 벌점은 쓰지 않는다. 충돌은 예약이 막는다.

예: $\tau = 2$ s, 4대, seed 0, robot 1의 사이클 11. 현재 경로는 다른 로봇이 보유한 칸 2개를 지나서
$T(R) = 21.11 + 4.0 = 25.11$ s다. 새 경로는 $0.9 + 22.84 + 0 = 23.74$ s라서 $b = 1.37$ s다.

**지연 없는 계획.** 칸 예약 실험에서는 계획 지연을 $L = 1$로 줄인 설정도 쓴다. 새 경로를 다음 step부터 쓰고,
committed start는 쓰지 않는다(§4).

---

## 10. 단일 로봇 planner의 대안

### 10.1 Hybrid A\*

Dijkstra 경로는 8-connected 격자 위의 꺾인 선이라 DWA가 그대로 따르지 못한다. Hybrid A\*는 unicycle이 달릴 수 있는
경로를 만든다. $\mathcal{G}$ 자리에 들어가므로 TimedDijkstra, committed start, bid가 모두 그대로 동작한다.
space-time 계획(§6)과는 함께 쓰지 않는다.

- **상태**: $(x, y, \theta)$, 연속값. 닫힌 집합은 0.2 m × 0.2 m × 5° 칸으로 묶는다.
- **이동**: 길이 0.4 m의 전진 호, 곡률 $\kappa \in \{-1, -0.5, 0, 0.5, 1\} / R_{\min}$이다. 후진은 없다(DWA의 $v_x \ge 0$).
  $R_{\min} = v_{\max} / \omega_{\max} = 2.0 / 2.0 = 1.0$ m다.
- **비용**: $\ell + 0.1\,|\kappa|\,\ell + 0.1\,|\Delta\kappa|$ [m]. 굽은 길과 곡률 바꾸기에 벌점을 준다.
- **휴리스틱**: Dijkstra와 같은 지도의 거리장.
- **시작 방향**: 로봇의 지금 방향, 또는 committed start이면 DWA 예측의 진행 방향이다. 그 방향에서 전진 호가 모두 막혀
  길이 없을 때만, 모든 방향에서 다시 탐색하고 제자리 회전에 1 m/rad의 비용을 매긴다.
- **끝**: 목표에서 3 m 안에서 방향이 10° 안이면 직선으로 잇는다. 0.3 m 안이면 직선으로 닿는다.
- **충돌**: 호를 0.1 m마다 검사한다. 시작점(목표)의 inflation 안에서는 시작점(목표)보다 장애물에 더 가까워지지만
  않으면 허용한다.
- 동점은 난수로 깬다. 그러나 비용이 연속이라 동점이 드물어서, seed가 달라도 같은 실행이 되는 경우가 많다.

### 10.2 DWA 옵션

DWA(§2.2)는 후보를 1 s 예측의 끝점으로만 평가하고, 방향 항의 가중치가 $10^{-4}$이다. 기둥을 마주 보면 전진 후보가 모두
충돌하고, 남은 후보 중 옆으로 미끄러지는 것($v_y = \pm 0.1$)이 경로에 더 가까워서 뽑힌다. 그러면 로봇은 기둥을 따라
0.1 m/s로 옆으로 미끄러진다. 차동 구동 로봇은 할 수 없는 움직임이다.

- **unicycle**: 옆 방향 속도를 없앤다($v_y = 0$, 후보 40개).
- **recovery**: DWA가 로봇을 세우면(고른 후보의 끝 속도 < 0.05 m/s) 다음 동작을 한다.
  1. 목표 방향을 정한다. 72개 방향 중 1 m 직선이 DWA의 충돌 검사로 비어 있고 양옆 방향도 빈 것 가운데, 경로 방향
     (가장 가까운 경로 점에서 1 m 앞의 점)에 가장 가까운 것이다.
  2. 목표 방향과 15° 넘게 어긋나 있으면, 5° 안이 될 때까지 제자리에서 돈다.
  3. 목표 방향에 가장 가까운 전진 후보로 0.5 m 간다. 다른 로봇에 대한 벌점(§5.6)을 받는 후보는 쓰지 않는다.
     그래서 양보하려고 선 것은 그대로 둔다.
  4. 모든 후보가 충돌하면(로봇이 이미 inflation 안에 조금 들어감), 지금보다 장애물에 가까워지지 않는 후보만 허용한다.
  - 고르는 것은 항상 DWA의 후보 중 하나다.
- **unicycle_recovery**: 둘 다.

---

## 11. 전체 알고리즘

로봇 $i$의 스레드는 다음을 수행한다. 모든 로봇이 시뮬레이터 step마다 동기화된다는 점은 §1.2와 같다.
`[ST]`는 space-time 계획(§6), `[H]`는 hold(§8.3), `[C]`는 cell coordination(§9)일 때만 하는 일이다.

```
reset:
    P_i ← G(M_i(0), p_i(0), g_i);  board.post(i, 0, P_i)

while not (도착 or 충돌로 멈춤 or k ≥ 500):
    a ← 0
    if k mod L = 0:
        c ← k / L
        h ← token.holder(c)                                      # c-1의 bid로 결정 (§3.3)
        b ← J_cur − J_new  (≤ ε이면 0)                            # §3.2, §5.4  ([ST] 판정 §6.4, 시간 bid이면 §7)
        token.post_bid(c, i, b)
        if h = i and b > 0: a ← 1                                 # §3.4
        else if [H] and 첫 conflict가 T_h 안이고 상대의 bid가 큼:   # §8.3
            경로 위 정지 거리 앞에 t_k + T_c까지의 대기를 둠
    if a = 1:
        요청 시점 k의 지도 M_i(k)와 DWA 예측 τ̂_i(k)를 쓴다
        DWA(J')로 기존 경로 P_i를 9 step 따라감                       # k → k+9 (§2.3, §5.6)
        Q ← T(M_i(k), p̂⁹, g_i; t_{k+9})                            # §5.5  ([ST] §6.1 + 판정 §6.4, 실패하면 §5.5)
        P ← (p_i(k), p̂¹, ..., p̂⁹, Q)                               # §4
        if P ≠ ∅: P_i ← P;  board.post(i, k+9, P_i, [T])           # §5.1  ([ST] 대기가 있는 시각표, §6.2)
        DWA(J')로 P_i를 1 step 따라감
    else:
        DWA(J')로 P_i를 1 step 따라감
    # 매 DWA step: [ST] 대기 점에서 출발 시각까지 참조 경로를 자름 (§6.2)
    #              [C]  받지 못한 칸 1.2 m 앞에서 참조 경로를 자르거나, 비켜 줄 칸으로 감 (§9)

도착 시: token과 board에 기록. 그 자리에 정지한 채 다른 로봇과 계속 동기화
```

[C]에서 토큰 대신 fixed / delay / wait 규칙(§9 6단계)을 쓰면, 위의 `if k mod L = 0` 블록이 그 규칙으로 바뀐다.

---

## 12. 비교 변형

`merit_shared`에서 한 요소씩 빼거나 바꾼 변형들이다. 변형 이름(`time_current` 등)과 설정을 고르는 방법은 부록 H에 있다.

| 변형 | `merit_shared`와의 차이 |
|---|---|
| `time_current` | when2replan baseline. 토큰 없이 모든 로봇이 매 사이클 replan, 시작점 $p_i(k)$, 공유 없음 |
| `time_committed` | `time_current`에 committed start(§4) |
| `merit_current` | 시작점 $p_i(k)$, 공유 없음 |
| `merit_committed` | 공유 없음(§5 전체와 bid의 $\beta_C$ 항이 빠짐). Dijkstra $\mathcal{G}$를 그대로 씀 |
| `merit_measured` | §5.2의 $\bar v$ 대신 측정 속도 $v_j$. 자기 경로의 시각(§5.3)에는 여전히 $\bar v$ |
| `rr_*` | 토큰을 bid와 무관하게 고정 순서로 넘김(§3.3). replan 여부는 여전히 $b_i > 0$ |

여기에 다음 설정을 조합한다.

| 설정 | 바꾸는 것 | 함께 쓸 수 있는 변형 |
|---|---|---|
| 가정 속도 $\bar v = S$ | 예측과 자기 경로 시각 모두 (§5.2) | 모두 |
| tracker 시각표 | §5.7의 시각표를 메시지에 붙이고 예측과 자기 경로 시각에 씀 | `*_shared` |
| 거리로 conflict 고르기 | 같은 시각의 conflict는 가장 가까운 로봇 (§5.3) | `*_shared` |
| 위치 공유 X / 보일 때만 | §1.2, §5.2 | `*_shared` |
| space-time 계획 + 시각 모델 | §6 (기본은 ST + 판정 §6.4, `--no_st_judge`로 끔) | `*_shared`, `*_measured` |
| 시간 bid, wait 벌점 | §7 | space-time과 함께 |
| $T_d$, 진행률, hold | §8 (실험 전) | space-time과 함께 |
| cell coordination + 규칙, 칸 bid, $L = 1$ | §9 | 모두 (실험은 `merit_committed`) |
| Hybrid A\* | §10.1 | 모두 (space-time 제외) |
| DWA 옵션 | §10.2 | 모두 |

공유가 없는 변형에서 DWA는 when2replan DWA와 완전히 같다($J' = J$).

---

## 13. 파라미터

"근거" 열은 다음 세 가지로 구분한다.

- **W2R**: when2replan의 원래 설정
- **유도**: 다른 값에서 계산한 값
- **설정**: 이 실험을 위해 정한 값

**기본 방법 (§2–§5)**

| 기호 | 값 | 의미 | 근거 |
|---|---|---|---|
| $\Delta t$ | 0.1 s | 제어 주기 | W2R |
| $L$, $T_c$ | 10 step, 1 s | 계획 주기 = token 사이클 | W2R |
| $T_{\mathrm{lat}}$ | 0.9 s | 계획 지연($(L-1)\Delta t$) | 유도 |
| $r$, $\delta$, $\bar r$ | 1.0, 0.1, 1.1 m | 반지름, inflation, 합 | W2R |
| $v_{\max}$, $a$ | 2.0 m/s, (2.5, 2.5, 4.0) | DWA 속도/가속 한계 | W2R |
| $H$, 후보 | 10 step (1 s), 120개 | DWA 예측 길이, 속도 격자 | W2R |
| DWA 가중치 | 1, $10^{-4}$, 1 | sub goal 거리/각도, 경로 거리 | W2R |
| $\varepsilon$ | 0.5 m | bid 최소 개선량 | 설정 |
| $\beta_B$ | 100 m | 막힌 경로 비용 | 설정 |
| $\beta_C$ | 50 m | 공유 계획과 겹친 경로 비용 | 설정 |
| $\bar v$ | 1.6 m/s | 가정 속도(관찰된 DWA 평균) | 설정 |
| $T_{\mathrm{hor}}$ | 15 s | conflict 검사 범위 | 설정 |
| $d_c$ | 2.3 m | conflict 거리($\approx 2\bar r + 0.1$) | 설정 |
| $W$ | 1 s (ST + 판정: 0.5 s) | 시간 창 $\pm W$ | 설정 |
| 점 간격 | 경로 점 3개마다 | conflict 검사 해상도 | 설정 |
| $\rho$ | 1.3 m | repair 원판 반지름($\rho + \bar r = 2.4$) | 설정 |
| 원판 시각 | $t_c \pm W$, 0.25 s 간격 | repair당 9개($W = 0.5$ s이면 5개) | 설정 |
| $\kappa$ | 2.5 m | 시작/목표 근처 원판 제외($\rho + r + 0.2$) | 설정 |
| $R_{\max}$ | 8 (ST + 판정: 4) | 최대 repair 횟수 | 설정 |
| $d_D$ | 2.2 m | DWA penalty 거리($2\bar r$) | 유도 |
| $\lambda$ | 1000 | DWA penalty 크기 | 설정 |
| 보임 거리 | 1.3 m | 이 안에 scan 점이 있으면 보임($r + 0.3$) | 설정 |
| $\ell$ | 1.0 m | tracker 앞보기 거리(로봇 반지름, §5.7) | 설정 |
| tracker 한계 | 2.0 m/s, 2 rad/s, 2.5 m/s², 4 rad/s² | DWA의 속도/가속 한계 | W2R |
| 제자리 회전, 도착 | 0.5 s, 0.2 m | 앞보기 점을 향하는 시간, 끝점 허용 거리 | 설정 |

**Space-time 계획과 시간 bid (§6–§8)**

| 기호 | 값 | 의미 | 근거 |
|---|---|---|---|
| $\Delta_b$ | 1 s | 시각 bin | 설정 |
| bin 여유, 표본 간격 | 0.5 s, 0.25 s | bin의 원판을 뽑는 구간과 간격 | 설정 |
| $B$ | 15 bin | 장애물이 있는 bin 수($T_{\mathrm{hor}} / \Delta_b$) | 유도 |
| 확장 한도 | 200,000 | 넘으면 TimedDijkstra로 계획 | 설정 |
| $v_{\mathrm{mov}}$, 창, 최소 표본 | 0.3 m/s, 3 s, 5개 | measured 모델 | 설정 |
| $v_p$ 범위 | 1.0–2.0 m/s | measured, tracker 모델의 clip | 설정 |
| 출발 직선 | 8 m | start 모델의 $t_{\mathrm{start}}$를 재는 직선 | 설정 |
| $\varepsilon_t$ | 0.5 s | 시간 bid 최소 개선량 | 설정 |
| 대기 후보 | 0.5–10 s(0.5 s 간격), 1/2/3/4/6/8 m 앞 | wait 벌점 | 설정 |
| $a_{\max}$ | 2.5 m/s² | $T_d$, $T_h$, 정지 거리 | W2R |
| 진행률 창 | 1 s | §8.2 | 설정 |

**Cell coordination (§9)**

| 기호 | 값 | 의미 | 근거 |
|---|---|---|---|
| 정지 여유 | 1.2 m | 받지 못한 칸 앞에서 멈추는 거리 | 설정 |
| 요청 거리 | 3 m | 이만큼 앞의 칸을 요청 | 설정 |
| 빼앗는 거리 | 4.2 m | 낮은 로봇이 이만큼 떨어져 있으면 칸을 빼앗음 | 설정 |
| 비켜 주기 끝 | 0.5 m | 칸 중심에서 이 안 | 설정 |
| 순서 바꾸기 | 3 s | delay, wait 규칙 | 설정 |
| 재시도 | 3 s | wait 규칙, 같은 칸 | 설정 |
| claims 거리 | 6 m | 다른 로봇이 곧 요청할 칸 | 설정 |
| push 범위 | 8 m | push replan이 피하는 미는 로봇의 경로 | 설정 |
| $\tau$ | 4 s (실험 2, 4, 8 s) | 보유된 칸 하나의 예상 대기 | 설정 |
| $D$ 범위, 도착 로봇 칸 | 12 m, 100 s | 칸 bid | 설정 |

**Hybrid A\*, DWA 옵션 (§10)**

| 기호 | 값 | 의미 | 근거 |
|---|---|---|---|
| $R_{\min}$ | 1.0 m | 최소 회전 반경($v_{\max} / \omega_{\max}$) | 유도 |
| 호 길이, 곡률 | 0.4 m, $\{-1, -0.5, 0, 0.5, 1\} / R_{\min}$ | 이동 | 설정 |
| 굽음, 곡률 변경 비용 | 0.1, 0.1 | 비용 가중치 | 설정 |
| 제자리 회전 비용 | 1 m/rad | 2 rad/s로 돌 때 2 m/s로 1 m 가는 시간 | 유도 |
| 끝 | 3 m·10°, 0.3 m | 직선으로 잇기 | 설정 |
| 닫힌 집합 | 0.2 m, 5° | | 설정 |
| recovery | 0.05 m/s, 72방향, 1 m, 15°/5°, 0.5 m | 시작 조건, 방향 수, 빈 직선, 회전 시작/끝, 전진 거리 | 설정 |

---

## 14. DMA-RRT와의 대응과 차이

| | DMA-RRT | merit_shared | 확장 |
|---|---|---|---|
| 단일 로봇 planner | CL-RRT: 계획 = 실행될 closed-loop 궤적 | Dijkstra(경로만) + DWA(매 step 독립 결정) | Hybrid A\*: 달릴 수 있는 경로, 실행은 여전히 DWA |
| 계획 사이클 | $\Delta t$: 계획 한 번에 쓰는 시간 | $T_c = 1$ s: when2replan의 계획 지연 | 칸 예약에서 $L = 1$ |
| bid | 현재 계획 비용 − tree 최선 비용(추가 계획 없음) | $J^{\mathrm{cur}} - J^{\mathrm{new}}$ [m]. TimedDijkstra를 한 번 풀고 문턱 $\varepsilon$ 적용 | 도착 시각 [s] (§7), 칸 대기 (§9) |
| token | 최고 bid, 직전 보유자 제외 | 같음(동률은 무작위) | 칸 예약: 토큰 없는 순서 규칙 |
| commit | 다음 $\Delta t$ 동안 실행할 구간 확정 | DWA의 9 step 예측을 경로 앞에 붙임 | |
| 공유 정보 | 시각이 붙은 실행 계획 | 경로 + 게시 시각. 시각은 받는 쪽이 $\bar v$로 추정(tracker: 보내는 쪽의 혼자 달릴 때 시각표) | space-time: 대기가 있는 계획 시각표 |
| 다른 로봇 위치 | 쓰지 않음(계획을 그대로 실행하므로 계획에서 앎) | 기본은 모든 로봇의 실제 위치를 0.1 s마다 읽음(§1.2) | 보일 때만, 위치 공유 X |
| 다른 로봇 회피 | 계획 전체 시각별 검사(horizon 없음). 끝 정지 상태는 영원히 장애물 | 15 s 안에서 $\pm W$ 검사 후 원판 repair, DWA에서 1 s penalty | space-time: 시각 bin별 장애물, 기다림 / 칸 예약 |
| 계획을 지킴 | 계획 = 실행 | 지키지 않음 | space-time: 대기 점에서만 출발 시각을 지킴 |
| 안전 보장 | 있음 | 없음(§15) | 없음 |

---

## 15. 가정과 한계

1. **안전 보장이 없다.** DMA-RRT는 공유한 계획을 그대로 실행하고 끝 정지 상태가 안전하므로 충돌이 없음을 보장한다.
   여기서는 다음 이유로 그 보장이 성립하지 않는다.
   - 다른 로봇의 시각은 추정한 값이다($\bar v$, 측정 속도, tracker, 또는 계획 시각).
   - TimedDijkstra는 멈춰서 기다리는 계획을 만들 수 없다. space-time 계획은 기다릴 수 있지만, DWA가 지키는 것은 대기
     점의 출발 시각뿐이다. 대기 사이의 구간과 늦은 도착은 시각표와 다르다.
   - DWA는 공유 시각표와 무관하게 매 step 스스로 결정한다.
   - 칸 예약은 중심이 자기 칸 안에 있을 때만 거리를 보장한다. DWA는 받지 않은 칸에 조금 들어갈 수 있다.
2. **DWA의 충돌 처리가 약하다.**
   - 다른 로봇을 1 s 동안 정지한 장애물로 본다.
   - 목표 속도는 현재 속도 ±0.25 m/s 안에서 정해지고 1 s 내내 유지된다. 그래서 0.25 m/s보다 빠르게 달리는 중에는
     그 1 s 안에 멈추는 후보가 없다.
   - 모든 후보가 $\infty$이면 index 0(가장 느린 전진, 가장 오른쪽 회전)을 고른다.
   - clearance 항이 없고, Fox et al. (1997)의 허용 속도(admissible velocity) 조건도 없다.
   - 전진 후보가 모두 막히면 기둥을 따라 옆으로 미끄러진다(§10.2). recovery 옵션은 이것을 고치지만, 기본 실험은 원래
     DWA를 쓴다.
3. **고정 속도 가정 때문에 deadlock이 생길 수 있다.** 멈춘 로봇도 $\bar v$로 움직인다고 예측한다.
   8대 seed 0에서는 이 예측 때문에 DWA penalty가 서로를 막아 deadlock이 생겼고, 3대가 timeout으로 끝났다.
   `merit_measured`에서는 이 deadlock이 해소된다. 다만 seed 10개로 보면 timeout은 측정 속도와 tracker를 포함한
   모든 시각 가정에서 생긴다([timing_sweep.md](../results/timing_sweep.md) 3절). 진행률(§8.2)은 이 문제를 겨냥한
   것이지만 아직 실험하지 않았다.
4. **다른 로봇의 위치를 완전히 안다고 가정한다(기본).** 위치 예측과 conflict 판정은 사거리나 가림 없이 정확한 위치를
   0.1 s마다 쓴다(§1.2). 이 위치는 TimedDijkstra와 space-time의 원판, bid, DWA penalty에 모두 들어간다.
   - lidar로 알 수 있는 경우는 4대에서 16%, 8대에서 35%뿐이다.
   - DMA-RRT는 공유한 계획만 쓰므로, 이 가정은 DMA-RRT보다 강하다.
   - 공유 없는 변형에는 이 정보가 없으므로, 공유 변형과의 차이에는 경로 공유와 위치 정보의 효과가 섞여 있다.
   - `*_measured`와 진행률(§8.2)은 같은 로봇의 위치를 1 s 간격으로 두 번 써야 하므로, 이 가정에 가장 많이 기댄다.
     space-time의 measured 모델은 자기 속도만 쓰므로 이 가정이 필요 없다.
   - 위치 공유 X로 이 가정을 빼면 예측 오차가 커지고, 충돌로 멈춘 로봇이 88대가 된다(seed 10개, 4/6/8대, merit + rr).
     그중 86대가 로봇–로봇 충돌, 2대가 로봇–벽 충돌이다. 위치 공유 O에서는 로봇–로봇 충돌 2대다.
     공유 변형이 충돌을 없앤 데에는 이 위치 정보의 역할이 컸다.
   - 보일 때만이면 merit의 충돌로 멈춘 로봇이 4대(모두 로봇–로봇 충돌)로, 위치 공유 O(2대)와 비슷하다. 충돌을 막는 데
     필요한 것은 가까운 로봇의 위치였다. 단 보이면 정확한 위치와 로봇 번호를 안다고 가정했다.
   - 칸 예약은 모든 로봇의 정확한 위치와, 모든 로봇이 함께 보는 예약표를 가정한다.
5. **지도에 보이는 로봇이 정지 장애물로 남는다.** 모든 global planner는 $\mathcal{M}_i(k)$에서 계획하므로, 지금 lidar에
   보이는 로봇은 계획의 모든 시각에 그 자리에 있는 것으로 취급된다. space-time 계획도 마찬가지라서, 곧 떠날 로봇을
   기다리는 계획 대신 돌아가는 계획이 나올 수 있다.
6. **bid에 잡음이 있다.** $J^{\mathrm{cur}}$는 $p_i$에서 재고, $J^{\mathrm{new}}$는 $\hat p_i$까지의 직선 거리에 그 뒤
   경로 길이를 더해서 잰다. grid 경로 길이에도 잡음이 있다. 현재는 $\varepsilon$($\varepsilon_t$)으로 이 잡음을 덮고 있다.
7. **"설정" 상수가 많다.** §13에서 "설정"으로 분류한 상수들에는 이론적 근거가 없다. 특히 $\bar v$, $T_{\mathrm{hor}}$,
   $d_c$, $W$, $\rho$, $R_{\max}$, $\beta_B$, $\beta_C$, $\lambda$, $\varepsilon$, $\Delta_b$, $\tau$가 그렇다.

---

# 부록

본문의 방법을 코드로 옮길 때의 세부다. 방법을 이해하는 데는 필요 없지만, 결과를 재현하거나 코드를 고칠 때 필요하다.

## A. 구현 위치

| 내용 | 파일 |
|---|---|
| 실행 루프, 변형 조합, 충돌 기록, hold, $T_d$ | [experiments/token_replan.py](../../experiments/token_replan.py) |
| Bid(길이, 시간, wait 벌점, 칸), merit token, 메시지 게시 planner | [ma_replan/merit_token.py](../../ma_replan/merit_token.py) |
| Committed start, DWA 예측 기록 | [ma_replan/committed_start.py](../../ma_replan/committed_start.py) |
| PlanBoard, 위치 예측, 진행률, conflict, TimedDijkstra, DWA penalty | [ma_replan/shared_plans.py](../../ma_replan/shared_plans.py) |
| Tracker 시각표 | [ma_replan/unicycle_tracker.py](../../ma_replan/unicycle_tracker.py) |
| Space-time A\*, 시각 모델, 대기 적용, 판정(`set_judge`, `_judge`) | [ma_replan/spacetime.py](../../ma_replan/spacetime.py) |
| Cell coordination, 칸 bid, 칸을 고려한 planner | [ma_replan/cell_coordination.py](../../ma_replan/cell_coordination.py) |
| Hybrid A\*, 시작 방향 | [ma_replan/hybrid_astar.py](../../ma_replan/hybrid_astar.py) |
| DWA 옵션 | [ma_replan/dwa_options.py](../../ma_replan/dwa_options.py) |
| 동기화 multi-robot env, 상태 교환 | [ma_replan/multi_robot.py](../../ma_replan/multi_robot.py) |
| 시각 가정 비교(seed × 로봇 수) | [experiments/token_sweep.py](../../experiments/token_sweep.py), [docs/results/timing_sweep.md](../results/timing_sweep.md) |
| 설정(navigation, DWA, Dijkstra) | [config/run/multi_robot.yaml](../../config/run/multi_robot.yaml) |
| 시나리오(로봇 0–7) | [config/scenario/sixteen_pillar/multi_robot/](../../config/scenario/sixteen_pillar/multi_robot/) |
| Dijkstra / DWA(when2replan, 수정 없음) | `navigation_stack_py/global_planner/djikstra_planner.py`, `navigation_stack_py/local_planner/dwa_planner.py` |

## B. 실행 구조와 결정성

- **스레드와 lock-step.** 로봇마다 자기 스레드에서 자기 시뮬레이터와 스택을 돌린다. `RobotStateExchanger`가 step마다
  상태를 교환하고, 계산은 compute lock으로 한 번에 한 로봇만 한다.
- **난수.** Dijkstra(pymap2d의 `path_from_dijkstra_field`)는 동점 셀을 numpy 전역 난수로 고른다. 로봇마다 자기 난수
  상태를 두고 계산할 때 바꿔 끼우므로, 스레드 순서와 무관하게 경로가 같다. 스레드에서 `np.random`을 추가로 부르면
  경로가 바뀐다. 토큰은 자기 `default_rng(seed)`를 쓴다. Hybrid A\*도 동점을 numpy 전역 난수로 깬다.
- **메시지가 한 step 늦게 보이는 이유.** 같은 step에 먼저 계산한 로봇의 메시지가 나중에 계산하는 로봇에게 보이면
  결과가 스레드 순서에 따라 달라진다. 그래서 메시지는 $k' > k^{\mathrm{post}}$부터 보인다.
- **칸 예약의 결정.** 한 step의 예약 결정은 그 step에 처음 호출한 로봇이 모든 로봇에 대해 한 번 내린다. 입력은 그 step의
  위치와 직전 step의 경로다. 그래서 스레드 순서와 무관하다.
- **env를 고치지 않는다.** 모든 방법은 `env._global_planner` / `env._local_planner`를 감싸거나, `simulator.step`,
  `dwa._eval_trajectory`, `dwa.compute_velocity_command`를 그 인스턴스에서만 바꿔서 적용한다.
  `navigation_stack_py`의 내부 이름이 바뀌면 함께 고쳐야 한다.
- **위치 정보.** 위치 공유 O는 `shared_plans.seen_robots`가 시뮬레이터의 `_other_robots`를 그대로 읽는 것이다.
  보일 때만은 `update_sightings`가 매 step scan 점을 보고 기록하고, `known_robots`가 마지막으로 본 위치와 step을 준다.
- **전역 설정.** 변형의 설정은 모듈 전역 값(`shared.SPEED`, `TIMING`, `POSITIONS`, `HORIZON`, `PROGRESS`,
  `merit_token.BID`, `PENALTY`, `spacetime.TIME_MODEL` …)으로 바꾼다. 그래서 변형마다 별도 프로세스로 돌린다.

## C. 기본 방법의 구현 세부

### C.1 bid의 새 경로와 채택되는 경로

토큰 보유자가 replan하면 env가 이전 경로로 9 step을 굴린 뒤 §4의 방식으로 다시 푼다. 지도는 같은 $\mathcal{M}_i(k)$다.
그래도 채택되는 경로는 bid의 $P^{\mathrm{new}}_i$와 조금 다를 수 있다.

- 시작점: bid는 step $k-1$의 DWA 예측 끝점, 채택 경로는 step $k$의 예측 9번째 점이다. 둘 다 $t_k + 0.9$ s의 예측이다.
- TimedDijkstra가 보는 다른 로봇의 위치와 메시지: 채택 경로는 step $k+9$ 시점의 것을 본다. 구현에서 replan 경로는
  지연 rollout이 끝난 시점 $t_{k+9}$에 계산되기 때문이다. 지도는 $k$ 시점의 것이다.
- Dijkstra의 동점 처리 난수.

### C.2 측정 속도

`SpeedTracker`가 매 step 다른 로봇의 위치를 11개(1 s) 보관하고, 처음과 끝의 거리로 속도를 잰다. 같은 객체가 1 s, 3 s
뒤의 예측을 기록해 두었다가 그 시각에 실제 위치와 비교해 예측 오차를 잰다(결과 YAML의 `prediction_errors`).

### C.3 tracker 앞보기 $\ell$의 선택

$\ell$은 merit_shared(4대, seed 0)의 공유 경로에서 골랐다.

- $\ell = 1.0$: rollout이 경로에서 최대 0.77 m 벗어나고, 중심이 기둥에서 0.92 m 이상 떨어진다(경로 자체는 0.97 m).
- $\ell = 0.7$: 경로의 grid 계단에서 진동한다.
- $\ell = 1.5$와 $2.0$: 코너를 더 깎아 기둥에 0.52 m, 0.27 m까지 다가간다.
- DWA의 sub goal 거리($3v + 2$, 최대 8 m)를 쓰면 기둥을 가로질러 코너 점을 너무 일찍 지난다.

### C.4 자기 경로의 tracker 시각

자기 경로의 conflict 판정에서 tracker 시각은 로봇의 지금 상태에서 시작한다(`own_times`). committed start의 경로는
$\hat p$에서 시작하므로 이 시각은 근사다. rollout은 $T_{\mathrm{hor}} + W = 16$ s에서 멈추고 나머지는 $\bar v$로 채운다.

## D. Space-time 계획의 구현 세부

- **클래스.** `SpaceTimeDijkstra`는 `TimedDijkstra`를 상속하고, 탐색이 실패하면 부모의 `make_plan`을 부른다.
  `SpaceTimePostingPlanner`가 메시지를 보내고, 자기 시각표(`env._own_schedule`)와 대기 목록(`env._spacetime_waits`)을
  env에 남긴다. 공유 경로에 대기가 있다는 표시는 `shared.TIMING = "spacetime"`이다.
- **시작이 inflation 안일 때.** 시작 셀이 inflate한 지도에서 막혀 있으면, 시작에서 1.2 m 안의 inflation 셀(점유 셀 제외)을
  지나갈 수 있게 한다. 시작 셀과 목표 셀은 항상 비어 있다고 본다.
- **env가 쓰는 경로.** env에는 반복된 셀(대기)을 뺀 경로를 준다. 대기 점의 위치는 이 경로에서의 index로 바꿔서 기억한다.
  `apply_waits`는 DWA의 `compute_velocity_command`를 감싸서, 출발 시각 전에는 참조 경로를 그 index에서 자른다.
  같은 함수가 measured 모델에 쓸 자기 속도도 매 step 기록한다.
- **TimedDijkstra로 대신 계획할 때의 conflict 판정.** 이때 자기 경로의 시각은 $\bar v$로 매긴다(`own_times`는 tracker일 때만
  시각을 준다).
- **기록.** 채택한 계획은 `spacetime/<variant>_seed<seed>_plans.pkl`에 남는다(원판, 시각, 대기, 확장 수, 계산 시간, 그때
  다른 로봇의 위치). `experiments/explanation/plot_spacetime.py`가 이것을 그린다.
- **결정성.** 탐색은 난수를 쓰지 않는다. heap의 동점은 (f, t, i, j, b) 순서로 깨진다.
- **판정(§6.4).** `set_judge(True)`가 `JUDGE`를 켜고 `shared.TIME_WINDOW`, `shared.MAX_REPAIRS`를 `JUDGE_TIME_WINDOW`(0.5),
  `JUDGE_MAX_REPAIRS`(4)로 바꾼다. `set_judge(False)`는 import 때의 값(1.0, 8)으로 되돌린다. token_replan은 실행 프로세스마다
  `MA_REPLAN_ST_JUDGE`(기본 `1`, `--no_st_judge`이면 `0`)로 이것을 부른다. `_judge`는 탐색 뒤 `first_conflict`로 검사하고,
  다시 찾기 원판을 `(로봇, 시각, 중심)`으로 쌓아 `_obstacles(extra=...)`가 각 원판을 자기 시각의 bin에 넣게 한다. 남은
  conflict는 `last_conflict`로 bid에 넘긴다. 통계는 `stats`의 `judged`, `repairs`, `conflicts_left`다.
- **hold의 대기.** hold(§8.3)는 같은 대기 목록에 `hold=True`인 대기를 맨 앞에 넣고, 다음 사이클에 지운다.
- **진행률.** `PlanBoard.record`가 매 step 위치를 기록하고, `progress_rate`가 1 s 전과 지금의 기준 시각으로 $\rho$를 잰다.
  자기 시각표는 `own_timed_remaining`이 같은 $\rho$로 늘린다.

## E. Cell coordination의 구현 세부

- **띠 경계.** $x$: 0, 2.1, 4.2, 8.3, 10.4, 14.5, 16.6, 20.7, 22.8, 25.0 m. $y$: 0, 2.2, 4.3, 8.4, 10.5, 14.6, 16.7, 20.8,
  22.9, 25.0 m. 이 지도(sixteen_pillar)에 맞춘 값이라 다른 지도에는 그대로 쓸 수 없다.
- **경로의 칸.** 비켜 주기에서 돌아온 로봇은 경로 밖에 있으므로, 지금 위치에서 경로의 가장 가까운 점까지의 직선을
  경로 앞에 붙여서 칸을 센다(`route_of`).
- **DWA.** `apply_cells`가 DWA의 `compute_velocity_command`를 감싸서 허가된 참조 경로를 준다.
- **순서 규칙의 시각.** fixed/delay에서 로봇은 step $k$가 $k > 0$이고 $(k - \lfloor L \cdot \mathrm{rank} / N \rfloor) \bmod L = 0$일
  때 판단한다. wait에서 판단 기회(turn)는 `take_turn`으로 다음 step에 받는다. 한 번 준 뒤에는 새 경로가 쓰일 때까지
  ($\max(L, 2)$ step) 다음 기회를 주지 않는다. push replan은 같은 로봇에 $\max(L + 2, 10)$ step 안에 다시 주지 않는다.
- **칸을 고려한 planner.** `CellAwarePlanner`는 칸을 점유 셀로 칠한 지도에서 Dijkstra를 다시 푼다. 목표에서 1 m 안까지
  닿지 못하는 경로(칸이 목표를 막아서 중간에 끊긴 경로)는 경로가 없는 것으로 본다.
- **$\tau$.** 실행 프로세스 안에서 환경변수 `MA_REPLAN_TAU`로 읽는다.
- **기록.** `cells/<variant>_seed<seed>_cells.pkl`에 step마다 위치, 보유 칸, 비켜 주기, 기다림, 밀기, 순서를 남긴다.
  `experiments/explanation/cell_video.py`가 이것을 그린다.

## F. Hybrid A\*와 DWA 옵션의 구현 세부

- `HybridAStarPlanner`는 `DijkstraPlanner`와 같은 인터페이스(`set_costmap`, `make_plan`)를 가진다. 그래서 감싸는 클래스들이
  그대로 동작한다. `make_plan`은 방향을 받지 않으므로 `HeadingProvider`가 시작 위치로 방향을 찾는다. 시작 위치가 지금
  위치이면 지금 방향, DWA 예측 기록에 있는 위치이면 그 예측의 진행 방향이다(이동이 0.01 m 미만이면 지금 방향).
- 확장 한도는 30,000이다.
- DWA 옵션은 DWAPlanner 인스턴스 하나만 바꾼다. 옵션을 주면 결과 YAML에 `dwa_recovery_steps`가 붙는다.
- `tests/test_hybrid_astar.py`, `tests/test_dwa_options.py`가 단위 테스트와 재생한 갇힘 상태를 검사한다.
  `tests/test_default_unchanged.py`는 옵션 없이 돌린 결과가 커밋된 YAML과 바이트 단위로 같은지 본다.

## G. 충돌 기록

`collisions/<variant>_seed<seed>.yaml`에 로봇마다 다음을 남긴다. 결과 YAML은 바뀌지 않는다. 2026-12-03 이후의 실행에만 있다.

- `collision`: 로봇을 멈춘 충돌. 시각, 위치, `cause`(`static`: 정적 지도만으로도 겹침 = 로봇–벽 충돌, `robot`: 다른 로봇
  원판과 겹침 = 로봇–로봇 충돌), 가장 가까운 로봇과 그 거리.
- `robot_contacts`: 중심 거리가 $2r = 2.0$ m보다 작았던 구간(상대, 시작, 끝, 최소 거리). 로봇을 멈추지 않은 겹침도 포함한다.

검사는 시뮬레이터 step마다 한다. replan step은 여러 시뮬레이터 step이므로 env step이 아니라 시뮬레이터 step을 감싼다.

## H. 설정과 실행 옵션의 대응

`experiments/token_replan.py`의 인자다. 기본 출력 폴더는 `outputs/token_replan/<N>robot` 뒤에 접미사를 붙인 것이다.
일부 값은 실행 프로세스에 환경변수로 넘긴다.

| 본문의 설정 | 인자 | 접미사 | 전역 값 / 환경변수 |
|---|---|---|---|
| 변형 (§12) | `--variants time_current merit_shared …` | – | – |
| 로봇 수, seed | `--robots N`, `--seed S` | `<N>robot` | – |
| 가정 속도 | `--speed S` | `_speed<S>` | `shared.SPEED` |
| 거리로 conflict 고르기 | `--tie_break distance` | `_tiedistance` | `shared.TIE_BREAK` |
| tracker 시각표 / 시각 모델 | `--timing tracker\|measured\|start\|start_tracker` | `_timing<T>` | `shared.TIMING`, `spacetime.TIME_MODEL` |
| 위치 정보 | `--positions exact\|visible\|none` | `_positions<P>` | `shared.POSITIONS` |
| Hybrid A\* / space-time | `--planner hybrid_astar\|spacetime` | `_planner<G>` | – |
| DWA 옵션 | `--dwa unicycle\|recovery\|unicycle_recovery` | `_dwa<D>` | – |
| $T_d$ | `--horizon td\|<초>` | `_horizon<H>` | `shared.HORIZON` ← `MA_REPLAN_HORIZON` |
| 진행률 | `--progress` | `_progress` | `shared.PROGRESS` ← `MA_REPLAN_PROGRESS` |
| hold | `--hold` | `_hold` | `HOLD_TIME` ← `MA_REPLAN_HOLD` |
| ST + 판정 끄기 (§6.4) | `--no_st_judge` (기본은 켬) | `_nojudge` | `spacetime.set_judge`: `JUDGE`, `shared.TIME_WINDOW` = 0.5 / 1.0, `shared.MAX_REPAIRS` = 4 / 8 ← `MA_REPLAN_ST_JUDGE` (`1` / `0`) |
| 시간 bid / 칸 bid | `--bid time\|time_now\|cells` | `_bid<B>` | `merit_token.BID` |
| wait 벌점 | `--penalty wait` | `_penaltywait` | `merit_token.PENALTY` |
| cell coordination | `--coordination cells` | `_coordcells` | – |
| $\tau$ | `--tau T` | `_tau<T>` | `MA_REPLAN_TAU` |
| 순서 규칙 | `--order fixed\|delay\|wait` | `_order<O>` | – |
| push replan | `--push replan` | `_pushreplan` | `MA_REPLAN_PUSH` |
| claims | `--claims` | `_claims` | `MA_REPLAN_CLAIMS` |
| 계획 지연 $L$ | `--latency L` | `_latency<L>` | `MA_REPLAN_LATENCY` |
| $v_{\mathrm{mov}}$ | `--moving_speed V` | `_moving<V>` | `spacetime.MOVING_SPEED` ← `MA_REPLAN_MOVING_SPEED` |

- 함께 쓸 수 없는 조합은 실행 전에 오류로 막는다. 예를 들어 space-time은 `*_shared`/`*_measured` 변형에서만,
  시간 bid와 $T_d$·진행률·hold는 space-time과 함께만, 순서 규칙과 칸 bid는 cell coordination과 함께만 쓸 수 있다.
- 접미사는 위 표의 순서로 붙는다. 예: `4robot_dwarecovery_bidcells_coordcells_tau2_orderwait_pushreplan_claims_latency1`.
