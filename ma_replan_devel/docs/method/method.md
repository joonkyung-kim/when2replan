# Method: merit_shared

이 문서는 `ma_replan_devel`의 `merit_shared` 방법을 논문의 Method 절 수준으로 정리한 것이다.
when2replan의 단일 로봇 내비게이션 스택(Dijkstra + DWA)은 그대로 두고, 그 위에 DMA-RRT [Desaraju & How, 2012]의
세 가지 요소를 얹었다.

1. **누가 replan하는가: merit token (§3).** 한 사이클(1 s)에 토큰을 가진 한 로봇만 경로를 바꾼다.
   토큰은 경로 개선량(bid)이 가장 큰 로봇에게 넘어간다.
2. **어디서부터 replan하는가: committed start (§4).** 계획 지연(0.9 s) 동안 로봇이 갈 위치를 DWA 예측으로 정하고,
   그 위치에서 새 경로를 시작한다.
3. **다른 로봇의 계획을 어떻게 반영하는가: shared timed paths (§5).** 경로를 바꾼 로봇은 그 경로를 게시 시각과 함께
   방송한다. 나머지 로봇은 이 경로를 따라가는 위치를 시간별로 예측해서 global planner(TimedDijkstra), local
   planner(DWA), bid에서 피한다.

수식과 상수는 현재 코드와 일치한다. 비교 변형은 [§7](#7-비교-변형), 구현 위치는 [§10](#10-구현-위치)에 있다.

---

## 1. 문제 설정 및 시스템 모델

### 1.1 로봇, 시간, 지도

- 로봇 집합 $\mathcal{I} = \{0, \dots, N-1\}$, $N \in \{4, 6, 8\}$. 모든 로봇은 같은 스택과 같은 방법을 쓴다.
- 제어 주기 $\Delta t = 0.1\,\mathrm{s}$. 시뮬레이터 step $k$의 시각은 $t_k = k\Delta t$이다.
- 로봇 $i$의 상태는 $x_i = (p_i, \theta_i, v_i, \omega_i)$이다. 위치는 $p_i \in \mathbb{R}^2$, 몸체 좌표계 속도는
  $v_i = (v_x, v_y)$, 각속도는 $\omega_i$이다.
- 로봇 반지름 $r = 1.0\,\mathrm{m}$, inflation $\delta = 0.1\,\mathrm{m}$, 둘의 합 $\bar r = r + \delta = 1.1\,\mathrm{m}$.
- 지도는 sixteen pillar(25 m × 25 m, 해상도 $\Delta x = 0.1\,\mathrm{m}$)이고, 움직이는 장애물은 없다.
  로봇 0–3은 꼭짓점, 4–7은 변의 중점에서 출발한다. 목표 $g_i$는 출발점의 점대칭 위치라서 모든 경로가 중앙에서 교차한다.

### 1.2 동기화 실행과 관측

각 로봇은 자기 스레드에서 자기 시뮬레이터와 스택을 돌리고, 모든 로봇은 시뮬레이터 step마다 동기화된다
(lock-step). 한 step은 다음 순서로 진행된다.

1. 모든 로봇이 한 step 이동한다.
2. 상태를 교환한다. 로봇 $i$의 시뮬레이터에서 다른 로봇 $j \neq i$는 반지름 $r$인 원형 장애물로 그려진다.
3. 관측을 만든다. lidar는 $360^\circ$, 200 ray, 사거리 10 m이다.

계산은 한 번에 한 로봇만 한다. 각 로봇은 자기 numpy 전역 난수 상태를 쓴다(Dijkstra가 동률 셀을 `np.random`으로
고르기 때문). 그래서 결과는 스레드 순서와 무관하게 결정적이다.

- $\mathcal{M}_i(k)$: 로봇 $i$가 step $k$에 보는 지도. 알려진 정적 지도에 lidar scan(다른 로봇 포함)을 합친 것이다.
- $d_{\mathcal{M}}(q)$: 점 $q$에서 $\mathcal{M}$의 가장 가까운 장애물 셀까지의 거리.
- $p_j(k)$: 다른 로봇 $j$의 현재 위치. 시뮬레이터의 실제 값을 쓴다. 즉 사거리나 가림과 무관하게 다른 로봇의
  위치를 정확히 안다고 가정한다.

### 1.3 충돌과 종료

- 충돌은 시뮬레이터의 grid 충돌 검사로 판정한다(`strict_robot_collision: False`). 로봇끼리의 충돌은 중심 거리가
  약 1.6–1.7 m보다 작을 때 검출된다. 몸체가 실제로 닿는 거리는 $2r = 2.0\,\mathrm{m}$이다.
- $\lVert p_i - g_i \rVert < 1.0\,\mathrm{m}$이면 도착이다. 도착한 로봇은 그 자리에 정지한 채 장애물로 남는다.
- 에피소드는 도착, 충돌, 또는 500 step(50 s) 초과(timeout)로 끝난다.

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

**선택.** $m^\star = \arg\min_m J'(\tau_m)$을 고른다. $J'$은 §5.6에서 정의한다. 고른 후보의 첫 step 속도를 명령으로
보낸다. 고른 궤적의 위치열 $\hat\tau_i(k) = (\hat p^1, \dots, \hat p^H)$는 committed start(§4)에서 쓴다.

### 2.3 계획 지연 모델

계획 주기는 $L = 10$ step($T = 1\,\mathrm{s}$, `global_planner_calculation_interval`)이다.
로봇이 step $k$에 replan을 요청하면 다음과 같이 진행된다.

1. step $k$의 지도 $\mathcal{M}_i(k)$로 새 경로를 계산한다.
2. 그동안 로봇은 기존 경로를 따라 $L-1 = 9$ step을 간다.
3. step $k+9$부터 새 경로를 쓰며 1 step을 더 간다.

새 경로를 찾지 못하면 기존 경로를 유지한다. replan하지 않는 step은 기존 경로로 1 step만 간다.

---

## 3. 누가 replan하는가: Merit Token

### 3.1 사이클

사이클 $c$는 step $k = cL$에서 시작한다. replan step은 $L$ step, 일반 step은 1 step이므로 사이클 경계는 항상
$L$의 배수에 맞는다. 모든 로봇은 사이클이 시작할 때마다 bid를 계산해서 게시한다.

### 3.2 Bid

DMA-RRT의 potential path improvement(식 5)를 따른다. bid는 지금 replan했을 때 남은 경로 비용이 줄어드는 양이고,
단위는 m이다.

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

$\beta_C$ 항 덕분에 공유 계획과 겹친 경로를 가진 로봇은 bid가 커지고, 토큰을 먼저 받아 경로를 바꾼다.

DMA-RRT는 이미 자라 있는 tree에서 bid를 바로 읽는다. 여기서는 새 경로를 실제로 계산해야 비용을 알 수 있으므로,
bid마다 TimedDijkstra를 한 번 푼다. 이 경로는 bid에만 쓰고 채택하지 않는다.

### 3.3 Token 전달

사이클 $c$의 토큰 보유자 $h(c)$는 사이클 $c-1$의 bid로 정한다. 처음 보유자는 $h(0) = 0$이다.
$\mathcal{A}(c)$는 사이클 $c$ 시작 전에 도착하지 않은 로봇 중 $c-1$에 bid를 낸 로봇들이다.

$$
\mathcal{K}(c) = \mathcal{A}(c) \setminus \{h(c-1)\}\;\; (\text{비면 } \mathcal{A}(c)), \qquad
h(c) \sim \mathrm{Uniform}\Big(\arg\max_{j \in \mathcal{K}(c)} b_j(c-1)\Big)
$$

- 직전 보유자는 후보에서 뺀다(DMA-RRT와 같다).
- 동률이면 seed가 고정된 별도 난수 생성기로 하나를 고른다. 모든 bid가 0이면 후보 전체가 동률이다.
- $\mathcal{A}(c) = \varnothing$이면 직전 보유자가 아직 활성일 때 토큰을 유지하고, 아니면 보유자가 없다.
- 도착한 로봇은 팀에서 빠진다.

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

---

## 5. Shared Timed Paths

### 5.1 PlanBoard 메시지

로봇 $i$는 경로를 채택할 때마다 메시지를 게시한다. reset 때의 첫 경로와 성공한 모든 replan이 여기에 해당한다.

$$
\mu = \big(i,\; k^{\mathrm{post}},\; P\big), \qquad |\mu| = 1 + 2|P|\ \text{floats}
$$

- $P$는 §4의 committed 구간을 포함한 경로 전체이다.
- $k^{\mathrm{post}}$는 계획한 시뮬레이터 step이다. replan에서는 $k+9$이다.
- 메시지는 $k' > k^{\mathrm{post}}$인 step부터 보인다. 각 로봇에 대해 가장 최근의 보이는 메시지를 쓴다.
  그래서 스레드가 계산하는 순서와 무관하게 모든 로봇이 같은 정보를 본다.

DMA-RRT의 계획에는 실제로 실행될 시각표가 붙어 있다. 여기서는 DWA가 시각표를 지키지 않으므로, 메시지에는 경로와
게시 시각만 담고 각 점의 시각은 받는 쪽이 추정한다.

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
- 예측은 게시 시각이 아니라 **지금 보이는 위치**에서 출발한다. DWA가 시각표를 지키지 않아서, 게시 시각부터
  계산하면 오차가 쌓이기 때문이다.
- 경로 끝에 닿으면 그 자리에 머문다고 본다.
- 보이는 메시지가 없거나 $j$가 이미 도착했으면 $\tilde p_j(\tau) = p_j(k)$이다.
- $\bar v$는 이 실행에서 관찰한 DWA 평균 속도이다. 실제로 멈춰 있는 로봇도 $\bar v$로 움직인다고 예측하게 된다(§11).

### 5.3 Conflict 판정

로봇 $i$가 자기 경로 $P$를 시각 $t_0$부터 $\bar v$로 따라간다고 보고, 각 점에 시각 $t_n = t_0 + \sigma_n / \bar v$를
붙인다. $t_n \le t_0 + T_{\mathrm{hor}}$인 점만 3개 간격으로 골라 쓴다($T_{\mathrm{hor}} = 15\,\mathrm{s}$).

속도 추정이 틀릴 수 있으므로 상대의 시각을 $\pm W$($W = 1\,\mathrm{s}$)만큼 어긋나게 해서도 비교한다.
점 $n$에서 로봇 $j$와 conflict라는 것은 다음을 뜻한다.

$$
\exists\, \eta \in \{-W,\, 0,\, +W\}: \quad
\Big\lVert P_n - \tilde p_j\big(\max(t_n + \eta,\; t_k)\big) \Big\rVert < d_c, \qquad d_c = 2.3\,\mathrm{m}
$$

$\mathrm{conflict}(P, t_0)$는 conflict인 점 가운데 가장 이른 시각 $t_c$와 상대 로봇 $j$를 돌려준다.
conflict가 없으면 $\varnothing$이다.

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
for r = 0, 1, ..., R_max:                                    # R_max = 8 → Dijkstra 최대 9번
    P ← G(M ⊕ Disc(D, ρ), s, g)                              # ρ = 1.3 m
    if P = ∅: break                                          # 원판이 길을 막음
    last ← P
    if conflict(P, t0) = ∅: return P                          # 성공
    (t_c, j) ← conflict(P, t0)
    C ← { p̃_j(max(t_c + q, t_k)) : q = -1, -0.75, ..., +1 }  # 0.25 s 간격 9개
    C ← { c ∈ C : ‖c − s‖ > κ and ‖c − g‖ > κ }               # κ = ρ + r + 0.2 = 2.5 m
    if C = ∅: break
    D ← D ∪ C
return last, 표시 "conflict 남음"                              # last = ∅이면 원판 없이 G(M, s, g)
```

- 원판은 누적된다. $r$번째 계획은 그때까지 나온 모든 conflict 구간을 함께 피한다.
- Dijkstra는 원판도 $\bar r$만큼 inflate한다. 그래서 경로 중심은 원판 중심에서 $\rho + \bar r = 2.4\,\mathrm{m}$
  이상 떨어진다. 이는 $d_c = 2.3\,\mathrm{m}$보다 크다.
- 시작점이나 목표에서 $\kappa$ 안에 있는 원판은 넣지 않는다. 그런 원판은 길을 아예 막는다.
- reset 때의 첫 계획(step 0)은 메시지가 없으므로 원판 없이 계획한다.
- TimedDijkstra는 경로의 **모양**만 바꾼다. 멈춰서 기다리는 계획은 만들 수 없다.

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

---

## 6. 전체 알고리즘

로봇 $i$의 스레드는 다음을 수행한다. 모든 로봇이 시뮬레이터 step마다 동기화된다는 점은 §1.2와 같다.

```
reset:
    P_i ← G(M_i(0), p_i(0), g_i);  board.post(i, 0, P_i)

while not (도착 or 충돌 or k ≥ 500):
    a ← 0
    if k mod L = 0:
        c ← k / L
        h ← token.holder(c)                                      # c-1의 bid로 결정 (§3.3)
        b ← J_cur − J_new  (≤ ε이면 0)                            # §3.2, §5.4
        token.post_bid(c, i, b)
        if h = i and b > 0: a ← 1                                 # §3.4
    if a = 1:
        요청 시점 k의 지도 M_i(k)와 DWA 예측 τ̂_i(k)를 쓴다
        DWA(J')로 기존 경로 P_i를 9 step 따라감                       # k → k+9 (§2.3, §5.6)
        P ← (p_i(k), p̂¹, ..., p̂⁹, T(M_i(k), p̂⁹, g_i; t_{k+9}))   # §4, §5.5
        if P ≠ ∅: P_i ← P;  board.post(i, k+9, P_i)                # §5.1
        DWA(J')로 P_i를 1 step 따라감
    else:
        DWA(J')로 P_i를 1 step 따라감

도착 시: token과 board에 기록. 그 자리에 정지한 채 다른 로봇과 계속 동기화
```

구현에서 replan 경로는 지연 rollout이 끝난 시점 $t_{k+9}$에 계산된다. 그래서 TimedDijkstra가 쓰는 다른 로봇 위치와
메시지는 $k+9$ 시점의 것이고, 지도는 $k$ 시점의 것이다.

---

## 7. 비교 변형

`merit_shared`에서 한 요소씩 빼거나 바꾼 변형들이다. 모두 [experiments/token_replan.py](../../experiments/token_replan.py)의
`--variants`로 실행한다.

| 변형 | `merit_shared`와의 차이 |
|---|---|
| `time_current` | when2replan baseline. 토큰 없이 모든 로봇이 매 사이클 replan, 시작점 $p_i(k)$, 공유 없음 |
| `merit_current` | 시작점 $p_i(k)$, 공유 없음 |
| `merit_committed` | 공유 없음(§5 전체와 bid의 $\beta_C$ 항이 빠짐). Dijkstra $\mathcal{G}$를 그대로 씀 |
| `merit_measured` | §5.2의 $\bar v$ 대신 측정 속도 $v_j = \mathrm{clip}(\lVert p_j(k) - p_j(k-10)\rVert / 1\,\mathrm{s},\, 0,\, 2.0)$. 자기 경로의 시각화(§5.3)에는 여전히 $\bar v$ |
| `rr_shared` | 토큰을 bid와 무관하게 고정 순서로 넘김(DMA-RRT Sec. 7.2.1의 baseline). replan 여부는 여전히 $b_i > 0$ |

공유가 없는 변형에서 DWA는 when2replan DWA와 완전히 같다($J' = J$).

---

## 8. 파라미터

"근거" 열은 다음 세 가지로 구분한다.
- **W2R**: when2replan의 원래 설정
- **유도**: 다른 값에서 계산한 값
- **설정**: 이 실험을 위해 정한 값

| 기호 | 값 | 의미 | 근거 |
|---|---|---|---|
| $\Delta t$ | 0.1 s | 제어 주기 | W2R |
| $L$ | 10 step (1 s) | 계획 지연 = token 사이클 | W2R |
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
| $W$ | 1 s | 시간 창 $\pm W$ | 설정 |
| 점 간격 | 경로 점 3개마다 | conflict 검사 해상도 | 설정 |
| $\rho$ | 1.3 m | repair 원판 반지름($\rho + \bar r = 2.4$) | 설정 |
| 원판 시각 | $t_c \pm 1$ s, 0.25 s 간격 | repair당 9개 | 설정 |
| $\kappa$ | 2.5 m | 시작/목표 근처 원판 제외($\rho + r + 0.2$) | 설정 |
| $R_{\max}$ | 8 | 최대 repair 횟수 | 설정 |
| $d_D$ | 2.2 m | DWA penalty 거리($2\bar r$) | 유도 |
| $\lambda$ | 1000 | DWA penalty 크기 | 설정 |

---

## 9. DMA-RRT와의 대응과 차이

| | DMA-RRT | merit_shared |
|---|---|---|
| 단일 로봇 planner | CL-RRT: 계획 = 실행될 closed-loop 궤적 | Dijkstra(경로만) + DWA(매 step 독립 결정) |
| 계획 사이클 | $\Delta t$: 계획 한 번에 쓰는 시간 | $T = 1$ s: when2replan의 계획 지연 |
| bid | 현재 계획 비용 − tree 최선 비용(추가 계획 없음) | $J^{\mathrm{cur}} - J^{\mathrm{new}}$. TimedDijkstra를 한 번 풀고 문턱 $\varepsilon$ 적용 |
| token | 최고 bid, 직전 보유자 제외 | 같음(동률은 seed 난수) |
| commit | 다음 $\Delta t$ 동안 실행할 구간 확정 | DWA의 9 step 예측을 경로 앞에 붙임 |
| 공유 정보 | 시각이 붙은 실행 계획 | 경로 + 게시 시각. 시각은 받는 쪽이 $\bar v$로 추정 |
| 다른 로봇 회피 | 계획 전체 시각별 검사(horizon 없음). 끝 정지 상태는 영원히 장애물 | 15 s 안에서 $\pm W$ 검사 후 원판 repair, DWA에서 1 s penalty |
| 안전 보장 | 있음 | 없음(§11) |

---

## 10. 구현 위치

| 내용 | 파일 |
|---|---|
| 실행 루프, 변형 조합 | [experiments/token_replan.py](../../experiments/token_replan.py) |
| Bid, merit token, 메시지 게시 planner | [ma_replan/merit_token.py](../../ma_replan/merit_token.py) |
| Committed start, DWA 예측 기록 | [ma_replan/committed_start.py](../../ma_replan/committed_start.py) |
| PlanBoard, 위치 예측, conflict, TimedDijkstra, DWA penalty | [ma_replan/shared_plans.py](../../ma_replan/shared_plans.py) |
| 동기화 multi-robot env, 상태 교환 | [ma_replan/multi_robot.py](../../ma_replan/multi_robot.py) |
| 설정(navigation, DWA, Dijkstra) | [config/run/multi_robot.yaml](../../config/run/multi_robot.yaml) |
| 시나리오(로봇 0–7) | [config/scenario/sixteen_pillar/multi_robot/](../../config/scenario/sixteen_pillar/multi_robot/) |
| Dijkstra / DWA(when2replan, 수정 없음) | `navigation_stack_py/global_planner/djikstra_planner.py`, `navigation_stack_py/local_planner/dwa_planner.py` |

---

## 11. 가정과 한계

1. **안전 보장이 없다.** DMA-RRT는 공유한 계획을 그대로 실행하고 끝 정지 상태가 안전하므로 충돌이 없음을 보장한다.
   여기서는 세 가지 이유로 그 보장이 성립하지 않는다.
   - 다른 로봇의 시각은 $\bar v$로 추정한 값이다.
   - Dijkstra는 멈춰서 기다리는 계획을 만들 수 없다.
   - DWA는 공유 시각표와 무관하게 매 step 스스로 결정한다.
2. **DWA의 충돌 처리가 약하다.**
   - 다른 로봇을 1 s 동안 정지한 장애물로 본다.
   - 정지하는 후보가 없다. 목표 속도는 현재 속도 ±0.25 m/s 안에서 정해지고 1 s 내내 유지된다.
   - 모든 후보가 $\infty$이면 index 0(가장 느린 전진, 가장 오른쪽 회전)을 고른다.
   - clearance 항이 없고, Fox et al. (1997)의 허용 속도(admissible velocity) 조건도 없다.
3. **고정 속도 가정 때문에 deadlock이 생길 수 있다.** 멈춘 로봇도 $\bar v$로 움직인다고 예측한다.
   8대 seed 0에서는 이 예측 때문에 DWA penalty가 서로를 막아 deadlock이 생겼고, 3대가 timeout으로 끝났다.
   `merit_measured`에서는 이 deadlock이 해소된다.
4. **다른 로봇의 위치를 완전히 안다고 가정한다.** 위치 예측과 conflict 판정은 사거리나 가림 없이 정확한 위치를
   쓴다(§1.2).
5. **bid에 잡음이 있다.** $J^{\mathrm{cur}}$는 $p_i$에서 재고, $J^{\mathrm{new}}$는 $\hat p_i$까지의 직선 거리에 그 뒤
   경로 길이를 더해서 잰다. grid 경로 길이에도 잡음이 있다. 현재는 $\varepsilon$으로 이 잡음을 덮고 있다.
6. **"설정" 상수가 많다.** §8에서 "설정"으로 분류한 상수들($\bar v$, $T_{\mathrm{hor}}$, $d_c$, $W$, $\rho$, $R_{\max}$,
   $\beta_B$, $\beta_C$, $\lambda$, $\varepsilon$)에는 이론적 근거가 없다.
