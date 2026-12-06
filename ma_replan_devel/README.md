# ma_replan_devel — when2replan 기반 multi-robot replanning 연구 개발

when2replan(단일 로봇 RL 재계획)을 여러 대의 로봇으로 확장하고, DMA-RRT(Desaraju & How, 2012)의 아이디어를
적용하는 실험을 한곳에 모은 폴더입니다. 다음 세 곳에 흩어져 있던 코드, 설정, 결과를 복사해 정리했습니다.
원본은 그대로 남아 있습니다.

- `scripts/run_multi_robot.py`
- `DMA-RRT/implementation/`
- `log/run_multi_robot/`

when2replan 본체는 상위 repo에 두고 그대로 사용합니다. `navigation_stack_py`(pip -e로 설치), `maps/`,
`trained_model/`이 여기에 해당합니다.

## 1. 연구 흐름

| 단계 | 질문 | 코드 | 결과 |
|---|---|---|---|
| 0 | when2replan의 방법들을 로봇 N대에 그대로 쓰면? (baseline) | `experiments/multi_robot_baseline.py` | `outputs/multi_robot_baseline/` |
| 1 | 새 경로를 현재 위치가 아니라, 경로가 도착할 시점의 예측 위치에서 계획하면? (DMA-RRT의 committed start) | `ma_replan/committed_start.py`, `experiments/committed_start.py` | `outputs/committed_start/` |
| 2 | 누가 재계획할지 토큰으로 정하면? (merit / round-robin) | `ma_replan/merit_token.py`, `experiments/token_replan.py` | `outputs/token_replan/` |
| 3 | 재계획한 경로를 시간 정보와 함께 공유하면? (shared / measured / tracker 시각표, 위치를 아는 정도) | `ma_replan/shared_plans.py`, `ma_replan/unicycle_tracker.py`, `experiments/token_replan.py`, `experiments/token_sweep.py` | `outputs/token_replan/`, `docs/results/timing_sweep.md` |
| 4 | Dijkstra 경로를 RRT처럼 sparse waypoint로 바꿔도 될까? | `ma_replan/sparse_path.py`, `experiments/sparsify_path.py`, `experiments/sparse_tracking.py` | `outputs/sparse_path/` |
| 5 | 회전 반경이 있는 경로(Hybrid A\*)를 쓰면? | `ma_replan/hybrid_astar.py` (`--planner hybrid_astar`) | `outputs/token_replan/sweep/*_plannerhybrid_astar/` |
| 6 | DWA가 기둥 옆에서 옆걸음으로 갇히는 것을 막으면? | `ma_replan/dwa_options.py` (`--dwa ...`) | 작업 보류 (7절) |
| 7 | 공간뿐 아니라 시간까지 계획해서, 다른 로봇을 **기다릴 수** 있게 하면? (space-time A\*, 시간 bid, ST + 판정) | `ma_replan/spacetime.py` (`--planner spacetime`, `--bid time`), `experiments/ablation_sweep.py` | `outputs/token_replan/st_sweep*/`, `st_measured_variants/`, `planner_compare/`, `dwa_ablation/`, `timed_dijkstra_ablation/`, `docs/results/{planner_compare,ablations}.md` |
| 7b | 토큰 대신 when2replan의 재계획 방법(RL, time, stuck, distance, random)으로 로봇마다 정하면? | `experiments/token_replan.py` (`rl_shared`, `time_shared`, ...), `experiments/ablation_sweep.py` | `outputs/token_replan/replan_rules/`, `docs/results/replan_rules.md` |
| 8 | 시각을 공유하지 않고, 기둥 사이의 칸을 예약해서 지나가면? (PIBT 방식) | `ma_replan/cell_coordination.py` (`--coordination cells`) | `outputs/token_replan/4robot_*coordcells*/` |
| ref | DMA-RRT 논문 자체의 재현 (steps 0-11) | `dma_rrt/`, `experiments/dma_rrt_study/` | `outputs/dma_rrt_study/` |

## 2. 폴더 구조

```
ma_replan_devel/
├── README.md
├── config/                         설정 (ma_replan_devel 기준 상대경로)
│   ├── run/multi_robot.yaml        다중 로봇 실행 + navigation 설정 (baseline, token_replan, sparse_tracking)
│   ├── run/single_robot.yaml       when2replan의 config/run/default.yaml 사본 (committed_start)
│   ├── rl_params/default.yaml      관측/보상 설정 (trained_model과 맞아야 함)
│   └── scenario/sixteen_pillar/
│       ├── multi_robot/robot0-7.yaml   로봇별 start/goal (점대칭, 중앙에서 교차)
│       └── random.yaml                 단일 로봇, 랜덤 start/goal + 이동 장애물 10개
├── ma_replan/                      ★ 라이브러리: when2replan × DMA-RRT 아이디어
│   ├── paths.py                    DEVEL_DIR / REPO_DIR / OUTPUT_DIR, 설정 경로, load_yaml, output_file
│   ├── multi_robot.py              RobotStateExchanger, MultiRobotSimulator, MultiRobotNavigationStackEnv
│   ├── committed_start.py          LocalPlannerRecorder (DWA 예측 기록), CommittedStartPlanner
│   ├── merit_token.py              MeritToken (merit / round robin), compute_bid (eq. 5), 시간 bid, PostingPlanner
│   ├── shared_plans.py             PlanBoard, SpeedTracker, TimedDijkstra, patch_dwa, 대기가 있는 경로의 예측
│   ├── unicycle_tracker.py         공유 경로의 시각표 (unicycle pure pursuit rollout, --timing tracker)
│   ├── spacetime.py                space-time A* (x, y, 1 s bin), SpaceTimePostingPlanner, apply_waits
│   ├── hybrid_astar.py             HybridAStarPlanner (전진 호, 최소 회전 반경 1 m), HeadingProvider
│   ├── dwa_options.py              DWA 옵션: unicycle (옆걸음 없음), recovery (제자리 회전 후 진행)
│   ├── cell_coordination.py        CellCoordinator: 기둥 사이 정사각형 칸의 예약, 우선순위 상속
│   ├── sparse_path.py              line_of_sight / RDP / resample / to_tree, SparseGlobalPlanner
│   ├── video.py                    side_by_side, grid_video (ffmpeg)
│   └── pygame_visualizer.py        when2replan 시각화 도구 사본 (다중 로봇 렌더링 포함)
├── experiments/                    ★ 실행 진입점 (python -m experiments.<name>)
│   ├── multi_robot_baseline.py     (Hydra) 로봇마다 when2replan 방법: rl / time / stuck / distance / random / no
│   ├── committed_start.py          단일 로봇: current와 committed 비교 (여러 seed 병렬 실행)
│   ├── token_replan.py             다중 로봇: time_* / merit_* / rr_* 변형과 모든 옵션 (3절)
│   ├── token_sweep.py              공유 경로의 시각 가정 비교 (seed × 로봇 수 × 1.6 / 2.0 / 측정 속도 / tracker)
│   ├── ablation_sweep.py           계획 방식 비교(ST + 판정 / ST / Dijkstra), DWA 규칙·TimedDijkstra를 하나씩 끈 실험,
│   │                               토큰 대신 when2replan 재계획 방법 (replan_rules)
│   ├── measure/                    visibility.py (lidar에 보인 비율), profile_variants.py (부분별 CPU 시간),
│   │                               time_window.py (예측 시각 오차가 first_conflict의 ±1 s 안인지),
│   │                               scan_blocking.py (lidar에 보인 다른 로봇이 space-time 계획을 얼마나 바꾸는지)
│   ├── sparsify_path.py            sparse 경로 분석 그림
│   ├── sparse_tracking.py          촘촘한 경로와 sparse 경로 추종 비교 영상
│   ├── explanation/                설명 영상과 그림 (record*.py: 내부 정보 기록, make_*video.py: 렌더링,
│   │                               plot_spacetime.py, time_bid_video.py, cell_video.py)
│   └── dma_rrt_study/              DMA-RRT 재현용 demo_* / compare_*
├── tests/                          pytest (3절): Hybrid A*, DWA 옵션, 기본 설정의 결과가 바이트 단위로 같은지
├── dma_rrt/                        DMA-RRT 재구현 패키지 (CL-RRT, Team, AsyncTeam, Cooperative, ...)
├── maps/dma_rrt/                   논문 Fig. 4, 7의 맵 (open_40, hallway, four_agents)
├── scripts/                        ★ 실행 스크립트 (어디서 실행해도 됨)
│   ├── common.sh                   env, ffmpeg PATH, PYTHONPATH, cd 설정
│   ├── run_multi_robot_baseline.sh
│   ├── run_committed_start.sh
│   ├── run_token_replan.sh
│   ├── run_sparse_path.sh
│   ├── run_dma_rrt_study.sh
│   ├── make_explanation_video.sh   → video/explanation/
│   └── replay.sh                   저장된 pkl을 다시 렌더링
├── docs/
│   ├── dma_rrt_study_notes.md      DMA-RRT 구현 노트 전체 (steps 0-11, 논문과의 차이, 결과표). 명령은 새 구조로 수정함
│   ├── dma_rrt_overview.md         DMA-RRT 개요와 진행표
│   ├── method/method.md            방법 정리: merit_shared와 확장(space-time, 시간 bid, cells, Hybrid A*, DWA 옵션). 구현 세부는 부록
│   ├── results/timing_sweep.md     공유 경로의 시각 가정 비교 결과 (seed 10개, 4/6/8대)
│   ├── results/planner_compare.md  ST + 판정 / ST / Dijkstra × merit / rr 비교 (seed 20개, 4/6/8대)
│   ├── results/ablations.md        DWA 규칙 ①②와 TimedDijkstra 다시 찾기를 하나씩 끈 결과 (8대, seed 20개)
│   ├── results/replan_rules.md     토큰 대신 RL / time / stuck / distance / random (4/6/8대, seed 20개)
│   └── paper/                      DMA-RRT 논문 PDF (git에는 올리지 않음)
├── video/explanation/             설명 영상(committed vs shared, 빨간 원, DWA, bid, tracker, 갇힘)과 단계별 설명 README
└── outputs/                        모든 결과 (아래 4절)
```

### 원본 위치 대응표

| 새 위치 | 원본 |
|---|---|
| `ma_replan/multi_robot.py` | `scripts/run_multi_robot.py`의 env와 동기화 클래스 |
| `experiments/multi_robot_baseline.py` | `scripts/run_multi_robot.py`의 실행부 (`HyperParameters` 대신 `RunParameters` 사용) |
| `ma_replan/committed_start.py` + `experiments/committed_start.py` | `DMA-RRT/implementation/experiments/when2replan_committed_start.py` |
| `ma_replan/merit_token.py` + `experiments/token_replan.py` | `DMA-RRT/implementation/experiments/when2replan_merit_multi_robot.py` |
| `ma_replan/shared_plans.py` | `DMA-RRT/implementation/experiments/when2replan_shared_plans.py` |
| `ma_replan/sparse_path.py` | `DMA-RRT/implementation/dma_rrt/sparse_path.py` + `demos/demo_sparse_tracking.py`의 `SparseGlobalPlanner` |
| `experiments/sparse_tracking.py`, `experiments/sparsify_path.py` | `DMA-RRT/implementation/demos/demo_sparse_tracking.py`, `experiments/sparsify_path.py` |
| `ma_replan/video.py` | `demo_sparse_tracking.side_by_side`, `when2replan_merit_multi_robot.grid_video` |
| `ma_replan/pygame_visualizer.py` | `scripts/pygame_visualizer.py` |
| `dma_rrt/`, `maps/dma_rrt/`, `experiments/dma_rrt_study/` | `DMA-RRT/implementation/{dma_rrt, maps, demos, experiments/compare_*}` |
| `config/run/multi_robot.yaml` | `config/run/multi_robot.yaml` (경로 키만 `log_dir`, `model_path`로 바꾸고 `hydra.run.dir` 추가) |
| `outputs/multi_robot_baseline/4robot/` | `log/run_multi_robot/DijkstraxDWA/16pillar/4robot/` |
| `outputs/token_replan/` | `DMA-RRT/implementation/outputs/when2replan_merit_multi_robot/` |
| `outputs/committed_start/` | `DMA-RRT/implementation/outputs/when2replan_committed_start/` (0바이트였던 `results.yaml`은 복사하지 않음) |
| `outputs/sparse_path/` | `DMA-RRT/implementation/outputs/when2replan_sparse_path/` (`figures/`, `videos/`, `replay/`로 나눔) |
| `outputs/dma_rrt_study/` | `DMA-RRT/implementation/outputs/{1_basic_rrt, ..., not_paper, time_explained}` |

`ma_replan/` 아래의 spacetime, hybrid_astar, dwa_options, cell_coordination은 이 폴더에서 새로 만든 것이라 원본이 없습니다.

## 3. 환경과 실행

when2replan repo 안에서 `when2replan311` conda env를 씁니다(설치 방법은 repo의 `CLAUDE.md`, `setup.py`).
`scripts/common.sh`가 다음을 자동으로 처리합니다.

- env의 python을 사용합니다.
- env의 ffmpeg를 PATH에 추가합니다. ffmpeg가 시스템 PATH에 없어도 됩니다.
- `PYTHONPATH`를 설정합니다.
- 작업 디렉토리를 `ma_replan_devel/`로 옮깁니다.

다른 env를 쓰려면 `MA_REPLAN_ENV=/path/to/env`를 지정하세요.

| 스크립트 | 하는 일 | 기본 실행 시간 (24코어 기준) |
|---|---|---|
| `scripts/run_multi_robot_baseline.sh [hydra overrides]` | 4대, seed 0, 6가지 방법. 예: `run.num_robots=8 run.seeds=[0,1] run.method_list=[time_based_replan]` | 방법당 약 1분 (영상 포함) |
| `scripts/run_token_replan.sh [args]` | 인자 없이 실행하면 `outputs/token_replan/<N>robot*`의 기본 실행을 재현. 인자를 주면 `token_replan.py`에 그대로 전달. 예: `--robots 6 --variants time_current merit_shared rr_shared --seed 1 [--no_video] [--speed 2.0]` | 4대 4개 변형은 영상 없이 약 45초 |
| `scripts/run_committed_start.sh [args]` | 인자 없이 실행하면 30 seed × 4 방법 × 2 모드, 이어서 seed 1, 23, 33의 비교 영상. 예: `--seeds 50 --workers 20`, `--video time_based_replan 1` | 4 seed에 약 1분 |
| `scripts/run_sparse_path.sh [args]` | sparsify 그림, 그리고 촘촘한 경로와 sparse 경로의 추종 영상 | 약 1분 |
| `scripts/run_dma_rrt_study.sh demos\|compare\|<module> [args]` | DMA-RRT 재현용 데모와 비교 실험 | `compare`는 수 시간 |
| `scripts/replay.sh <data.pkl> <map.pkl> [--headless --save_path x.mp4]` | 저장된 실행을 다시 렌더링 | |

Python으로 직접 실행하려면 `ma_replan_devel/`에서 `python -m experiments.token_replan --help`처럼 하면 됩니다.

### token_replan.py의 옵션

옵션을 주지 않으면 결과가 이전과 바이트 단위로 같습니다(`tests/test_default_unchanged.py`).
옵션을 주면 출력 폴더 이름에 붙습니다. 예: `4robot_timingtracker_plannerspacetime`.

| 옵션 | 뜻 | 쓸 수 있는 변형 |
|---|---|---|
| `--robots N`, `--seed S`, `--speed V` | 로봇 수(2–8), seed(Dijkstra 동점 처리만 바뀜), 공유 경로의 가정 속도(기본 1.6 m/s) | 모두 |
| `--variants <방법>_<시작>` | 토큰 대신 로봇마다 when2replan의 재계획 방법: 방법 `rl`(DQN `trained_model/DijkstraxDWA/16pillar.zip`), `time`, `stuck`, `distance`, `random` × 시작 `current`, `committed`, `shared`, `measured`. 예: `rl_shared` = `merit_shared`에서 토큰과 bid만 RL로 | 모두 |
| `--timing tracker` | 공유 경로의 시각을 unicycle tracker rollout으로 만듦 | `*_shared` |
| `--positions none\|visible` | 다른 로봇의 위치: 모름(시작 시각부터 경로 위로 예측) / lidar에 보일 때만 앎. 기본은 정확한 위치(`exact`) | `*_shared` |
| `--planner hybrid_astar` | Dijkstra 대신 Hybrid A\* | 모두 |
| `--planner spacetime` | space-time A\*, 기본은 ST + 판정(아래). 실패하면 TimedDijkstra로 계획 | `*_shared` |
| `--timing measured\|tracker\|start\|start_tracker` | space-time 계획의 시각을 만드는 속도 모델 (`spacetime.py` docstring). `start`는 아직 결과 없음, `start_tracker`는 아래 ST + 판정 실험에서만 씀 | `--planner spacetime` |
| `--no_st_judge` | ST + 판정을 끔. `--planner spacetime`의 기본은 ST + 판정입니다: space-time 탐색이 bid의 conflict 판정 기준으로 피하고, 계획 뒤 같은 판정으로 검사해 걸리면 원판을 더해 다시 찾음. 이때 **모든 로봇의 conflict 판정 시간 창이 ±0.5 s, 최대 다시 찾기가 4번**(`spacetime.set_judge`). 끄면 판정 없는 ST, ±1 s, 8번. 2026-12-04 전의 space-time 결과(`st_sweep*` 등)는 모두 판정 없는 ST입니다 | `--planner spacetime` |
| `--scan_robots keep\|drop` | 전역 계획의 지도(정적 지도 + 요청 때의 lidar)에 찍힌 다른 로봇: 모든 시각의 장애물로 둠(`keep`, 기본) / 지도에서 뺌(`drop`): 그러면 다른 로봇은 예측 원판과 conflict repair로만 피함 | `--planner spacetime` |
| `--moving_speed V` | `measured`에서 이 속도 이상인 샘플만으로 순항 속도를 잼(기본 0.3 m/s) | `--timing measured` |
| `--bid time\|time_now`, `--penalty wait` | merit bid를 남은 길이 [m] 대신 도착 시각의 개선 [s]으로. `wait`: conflict 비용을 그것을 피하는 가장 짧은 대기로 | `--planner spacetime` |
| `--horizon td\|S`, `--progress`, `--hold` | conflict를 보는 시간 범위 $T_d = N T_c + T_{lat} + v_{max}/a_{max}$ / 시각표를 지킨 비율 ρ로 예측 / 늦은 conflict 앞에서 한 사이클 멈춤. **아직 결과 없음** | `--planner spacetime` |
| `--dwa unicycle\|recovery\|unicycle_recovery` | DWA 옵션 (`dwa_options.py`) | 모두 |
| `--coordination cells` (+ `--bid cells`, `--tau`, `--order fixed\|delay\|wait`, `--push replan`, `--claims`, `--latency 1`) | 칸 예약 방식의 조정 (`cell_coordination.py`) | 모두 (실험은 `merit_committed`) |

### 테스트

```bash
cd ma_replan_devel
python3 -m pytest tests -m "not slow"   # 단위 테스트, 수 초
python3 -m pytest tests                 # token_replan 실행 포함, 수 분
```

## 4. outputs 구조

새 실행 결과는 모두 `outputs/` 아래에 저장됩니다. 기본 경로가 절대경로라서 어디서 실행해도 같은 곳에 저장됩니다.
git에는 결과 YAML만 올리고, 영상·그림·CSV·pkl은 로컬에만 둡니다(`.gitignore`).

```
outputs/
├── multi_robot_baseline/<N>robot/<seed>/<method>/{csv, pkl, video}/
├── committed_start/{results.yaml, videos/, comparison/, replay/}
├── token_replan/<N>robot[_speed<S>][_tie<rule>][_timing<T>][_positions<P>][_planner<G>][_dwa<D>]...[_coordcells]/
│   ├── results/<variant>_seed<k>.yaml    로봇별 outcome/time/replans/travel/min_dist, 사이클별 holder/bid, 예측 오차
│   ├── collisions/<variant>_seed<k>.yaml 로봇–로봇과 로봇–기둥 충돌을 나눈 기록 (2026-12-03 이후 실행에만 있음)
│   ├── spacetime/<variant>_seed<k>_plans.pkl  --planner spacetime의 채택된 계획 (plot_spacetime.py)
│   ├── cells/<variant>_seed<k>_cells.pkl      --coordination cells의 칸 예약 기록 (cell_video.py)
│   ├── videos/<variant>_seed<k>.mp4      robot 0 시점, 다른 로봇과 그 경로도 표시
│   ├── token/<variant>_seed<k>_token.png 토큰 보유자, bid, 재계획 타임라인 (shared 변형만)
│   ├── grid/                             변형 3-4개를 나란히 놓은 영상
│   └── replay/                           시각화 도구용 pkl (git 제외)
├── token_replan/sweep/<N>robot_<조건>[_positions<P>][_planner<G>]/results/, summary[_hybrid_astar].yaml   token_sweep.py
├── token_replan/st_sweep5/<설정>/            space-time sweep, 4대, 정확한 위치, seed 0-19
├── token_replan/st_sweep5_visible/<설정>/    같은 것, 보일 때만 위치 앎
├── token_replan/st_sweep_{6,8}robot/<설정>/  6대, 8대, 두 위치 조건, seed 0-9
├── token_replan/st_measured_variants/{default2,moving1}/<설정>/   measured 속도 모델의 변형, 4대, seed 0-19
├── token_replan/scan_robots/<N>robot_<설정>/{keep,drop}/   --scan_robots 비교 (판정 없는 ST)
├── token_replan/time_window/, deadlock_examples/   measure/time_window.py 기록, 교착 예시 영상
├── token_replan/{planner_compare,dwa_ablation,timed_dijkstra_ablation,replan_rules}/   ablation_sweep.py (docs/results/{planner_compare,ablations,replan_rules}.md)
│   ├── runs/<설정>/seed<S>.yaml          로봇별 outcome/time/replans/min_dist, 충돌 기록, Dijkstra 다시 찾기 횟수
│   ├── summary.yaml                      설정별 값과 짝 비교 (runs만 읽어서 만듦)
│   ├── seed<S>/<설정>/                    영상을 남기며 다시 돌린 실행 (영상은 git 제외)
│   └── raw/, logs/, videos/, page/       token_replan의 원래 출력(약 400 MB), 출력 로그, 영상, 설명 페이지 (git 제외)
├── sparse_path/{figures, videos, replay}/
├── dma_rrt_study/<step folder>/
└── hydra/                               Hydra 실행 로그 (git 제외)
```

`st_*` 폴더의 `<설정>` 이름은 다음과 같습니다. 모두 `merit` 토큰, `--no_video`입니다.

| 이름 | `token_replan.py` 인자 |
|---|---|
| `dj_speed` / `dj_s20` / `dj_tracker` | `--variants merit_shared` / `+ --speed 2.0` / `+ --timing tracker` (Dijkstra) |
| `dj_measured` | `--variants merit_measured` (다른 로봇의 속도를 잼) |
| `djvis_*` (6, 8대) / `st_sweep5_visible/dj_*` (4대) | 위의 Dijkstra에 `--positions visible` |
| `st_<timing>_<bid>` | `--variants merit_shared --planner spacetime --no_st_judge`, timing: `speed`(1.6 m/s) / `s20`(`--speed 2.0`) / `measured` / `tracker`, bid: `length`(기본) / `time`(`--bid time`) |
| `vis_<timing>_<bid>` (6, 8대), `st_sweep5_visible/st_*` (4대) | 위의 space-time에 `--positions visible` |
| `st_measured_variants/default2/` | `st_measured_*`에 `--speed 2.0` (측정 샘플이 모이기 전의 속도) |
| `st_measured_variants/moving1/` | `st_measured_*`에 `--moving_speed 1.0` |

예: `python -m experiments.token_replan --robots 8 --seed 3 --variants merit_shared --planner spacetime --no_st_judge --timing tracker --bid time --positions visible --no_video --out_dir outputs/token_replan/st_sweep_8robot/vis_tracker_time`.
`st_*` sweep을 한 번에 돌리는 스크립트는 repo에 없습니다(7절). `planner_compare` 등 세 폴더는 `experiments/ablation_sweep.py`로 다시 돌립니다. 이 sweep들은 ST + 판정이 기본이 되기 전에 돌린 것이라,
지금 다시 돌리려면 `--no_st_judge`가 필요합니다.

## 5. 현재 결과 요약 (16 pillar 맵)

**Baseline** (`multi_robot_baseline/4robot`, seed 0). when2replan의 방법을 그대로 쓰면 모든 방법에서 4대 중
2대가 중앙에서 충돌합니다. `no_replan`은 2대 충돌, 2대 timeout입니다.

| 방법 | 도착 | 충돌 | 재계획 (4대 합) | 최소 로봇 간 거리 [m] |
|---|---|---|---|---|
| rl_based_replan | 2/4 | 2 | 80 | 1.63 |
| time_based_replan | 2/4 | 2 | 87 | 1.57 |
| distance / stuck / random | 2/4 | 2 | 73 / 51 / 61 | 1.62-1.66 |

**Token과 계획 공유** (`token_replan`, seed 0 또는 2, 실행 1-2회)

| 로봇 수 | time_current | 토큰만 (merit/rr, current/committed) | 토큰 + 공유 (`*_shared`) | 토큰 + 공유 + 속도 측정 (`*_measured`) |
|---|---|---|---|---|
| 4 | 2/4, 충돌 | 2-3/4, 충돌 | **4/4** (merit, rr 모두) | – |
| 6 | 4/6, 충돌 | – | **6/6** (seed 0, 2) | – |
| 8 | 8/8, 재계획 268회 | – | 5-6/8, timeout | **8/8**, 재계획 34-38회 |
| 8, `--speed 2.0` | – | – | 8/8 | – |

- 계획을 공유하면 충돌이 사라지고, 재계획 횟수가 time based의 약 1/7로 줄어듭니다.
- merit과 round-robin 사이에는 아직 뚜렷한 차이가 없습니다.
- **주의: 공유 변형은 기본으로 다른 로봇의 정확한 위치를 0.1 s마다 씁니다.** 거리, 가려짐과 상관없이 모든 로봇의
  위치를 `RobotStateExchanger`에서 직접 읽습니다(`shared_plans.seen_robots`). 공유 없는 변형은 lidar에 보이는 점만
  씁니다. 그래서 위 표의 차이에는 경로 공유의 효과와 이 위치 정보의 효과가 섞여 있습니다.
  lidar에 실제로 보인 경우는 4대에서 16%, 8대에서 35%뿐입니다([docs/results/timing_sweep.md](docs/results/timing_sweep.md) 5절).
  이 가정을 빼거나 줄인 결과는 아래의 "위치 공유 X"와 "보일 때만 위치 앎"에 있습니다.

**공유 경로의 시각 가정** (`token_sweep`, seed 0-9, 실행 240회). 다른 로봇의 미래 위치를 공유 경로 위에서 어떤
속도나 시각으로 예측할지 비교했습니다. 네 조건 모두 위의 정확한 위치를 씁니다.
자세한 표와 해석은 [docs/results/timing_sweep.md](docs/results/timing_sweep.md)에 있습니다.

| 도착 로봇 (seed 10개 합) | 1.6 m/s | 2.0 m/s | 측정 속도 | tracker |
|---|---|---|---|---|
| merit, 4대 | 40/40 | 40/40 | 40/40 | 40/40 |
| merit, 6대 | 59/60 | 59/60 | 59/60 | 60/60 |
| merit, 8대 | 64/80 | 74/80 | **79/80** | 69/80 (로봇–로봇 충돌로 2대 멈춤) |
| rr, 4대 | 39/40 | 40/40 | 40/40 | 39/40 |
| rr, 6대 | 57/60 | 57/60 | 59/60 | 53/60 |
| rr, 8대 | 73/80 | 67/80 | 76/80 | 63/80 |

| 1 s 예측 오차 [m] | 1.6 m/s | 2.0 m/s | 측정 속도 | tracker |
|---|---|---|---|---|
| merit, 4대 | 0.59 | 0.47 | 0.47 | **0.41** |
| merit, 8대 | 0.82 | 0.80 | **0.46** | 0.71 |
| rr, 4대 | 0.52 | **0.33** | 0.41 | 0.38 |
| rr, 8대 | 0.66 | 0.82 | **0.41** | 0.74 |

- 4대에서는 tracker(merit)나 2.0 m/s(rr)의 예측이 가장 정확합니다. 6–8대에서는 측정 속도가 가장 정확합니다.
  멈추거나 양보하는 로봇을 측정 속도만 반영하기 때문입니다.
- 도착 수의 차이는 대부분 seed 10개로 구분되지 않습니다. 가장 큰 차이는 8대 merit 측정 속도이고, 1.6 m/s와
  tracker보다 5개 seed에서 많고 적은 seed는 없습니다(부호 검정 p = 0.06).
- 측정 속도는 같은 로봇의 위치를 1 s 간격으로 두 번 알아야 하므로, 정확한 위치 가정에 가장 많이 기댑니다.
- 8대 merit tracker의 충돌 2대는 seed 4에서 robot 0과 3이 서로 부딪혀 멈춘 것입니다(충돌 기록으로 다시 실행해 확인).

**위치 공유 X** (`token_sweep --positions none`, seed 0-9, 실행 180회). DMA-RRT처럼 경로와 시작 시각만으로
예측하고, 위치는 쓰지 않습니다. 자세한 내용은 [docs/results/timing_sweep.md](docs/results/timing_sweep.md) 6절에 있습니다.

| 4/6/8대, merit + rr 합 | 1.6 m/s | 2.0 m/s | tracker |
|---|---|---|---|
| 충돌로 멈춘 로봇, 위치 공유 O → X | 1 → 37 | 0 → 33 | 2 → 18 |
| 8대 merit 1 s 오차 [m], 위치 공유 O → X | 0.82 → 2.11 | 0.80 → 4.53 | 0.71 → 3.21 |

- 위치를 빼면 예측 오차가 2–6배로 커지고, 로봇끼리 충돌합니다. 대부분 첫 중앙 교차(8–10 s)에서 같은 두 로봇이
  seed와 상관없이 부딪힙니다. merit + rr의 충돌 88대 중 86대가 **로봇–로봇**(중심 거리 2.0 m 미만), 2대가
  **기둥**입니다(timing_sweep.md 6절). 충돌 기록(`collisions/`)이 생기기 전의 실행이라 멈춘 위치의 거리로 나눈 것입니다.
- 공유 변형이 충돌을 없앤 데에는 정확한 위치의 역할이 컸습니다. 위치 없이는 tracker의 오차가 4–6대에서 가장
  작고 충돌 합도 가장 적지만(18대 vs 33–37대), 0은 아닙니다.

**보일 때만 위치 앎** (`token_sweep --positions visible --methods merit`, seed 0-9, 실행 90회). 통신으로 위치를 받지
않고, 자기 lidar에 보이는 로봇만 위치를 업데이트합니다. 안 보이면 마지막으로 본 순간부터 시각표로 예측합니다.
자세한 내용은 [docs/results/timing_sweep.md](docs/results/timing_sweep.md) 7절에 있습니다.

| merit, 4/6/8대 | 위치 공유 O | 보일 때만 | 위치 공유 X |
|---|---|---|---|
| 충돌로 멈춘 로봇 합 (세 조건) | 2 | 4 | 44 |
| 8대 1.6 m/s 도착 로봇 | 64/80 | **77/80** | 57/80 |
| 8대 tracker 1 s 오차 [m] | 0.71 | 1.40 | 3.21 |

- 가까운 로봇만 보여도 충돌은 위치 공유 O 수준으로 거의 사라집니다. 경로 공유와 자기 lidar만으로 공유 방식이
  성립합니다.
- 보일 때만의 충돌 4대는 모두 **로봇–로봇**입니다. 8대 2.0 m/s의 seed 0, 1에서 robot 3과 6이 약 21–22 s에
  서로 부딪혀 멈췄습니다(`st_sweep_8robot/djvis_s20/collisions/`, 같은 설정을 충돌 기록과 함께 다시 돌린 것).
  위치 공유 O의 2대도 로봇–로봇입니다(위의 seed 4).
- 예측 오차는 O와 X 사이입니다. 도착 수는 1.6 m/s에서 가장 좋았지만(O보다도 많음), 이유는 아직 확인하지 않았습니다.

**Hybrid A\*** (`token_sweep --planner hybrid_astar --methods merit`, seed 0-9, `sweep/summary_hybrid_astar.yaml`).
Dijkstra와 같은 조건을 Hybrid A\*로 돌렸습니다. 4대는 거의 모든 조건에서 40/40로 둘 다 같습니다.

| 도착 로봇, merit, Dijkstra → Hybrid A\* | 1.6 m/s | 2.0 m/s | 측정 속도 | tracker |
|---|---|---|---|---|
| 정확한 위치, 6대 | 59 → 60 | 59 → 56 | 59 → 60 | 60 → 60 |
| 정확한 위치, 8대 | 64 → **80** | 74 → **80** | 79 → 64 | 69 → 75 |
| 보일 때만, 8대 | 77 → 75 | 69 → 59 | – | 69 → 68 |
| 위치 공유 X, 8대 | 57 → 55 | 71 → 40 | – | 67 → 75 |

- **주의:** Hybrid A\*는 비용이 연속이라 동점이 거의 없습니다. 그래서 seed 10개가 조건마다 서로 다른 실행 1–10개밖에
  되지 않습니다. 위의 차이는 몇 개의 실행이 반복된 결과일 수 있습니다.
- 8대 측정 속도의 64/80은 robot 5가 10개 seed 모두에서 기둥을 마주 보고 멈춘 것입니다. DWA가 제자리 회전 대신
  옆걸음으로 움직이기 때문이고, 이것이 DWA 옵션(단계 6)을 만든 계기입니다.
- 이 sweep에도 충돌 원인 기록은 없습니다(`summary_hybrid_astar.yaml`의 `collisions`는 원인을 나누지 않은 수).

**DWA 옵션** (`--dwa`). 기본 DWA는 기둥을 따라 0.1 m/s로 8–27 s 동안 옆으로 미끄러집니다(8대, 측정 속도,
Hybrid A\*의 robot 5). `unicycle_recovery`를 쓰면 같은 상태를 재생했을 때 0.9–2.9 s 만에 빠져나옵니다.
이전 버전으로 돌린 merit sweep은 합계가 좋아졌지만, 옵션과 상관없이 두 로봇이 마주 보고 막히는 교착이 보였습니다.
이것은 조정의 문제라 DWA 작업은 보류했습니다. sweep은 모두 기본 DWA이고, `recovery`는 cell coordination 실행과
단일 실행 몇 개(`4robot_*dwarecovery*`)에만 쓰였습니다.

**Space-time A\*, 판정 없음** (`--planner spacetime --no_st_judge`, merit, 4대 seed 0-19, 6·8대 seed 0-9). (x, y, 1 s bin)에서 탐색하므로
다른 로봇의 예측 원판을 피해 돌아갈 뿐 아니라 그 자리에서 기다릴 수 있습니다. 공유 경로에는 계획의 시각이 실리고,
DWA는 대기 지점에서 출발 시각까지 멈춥니다. 같은 seed의 공유 Dijkstra(TimedDijkstra)와 비교했습니다.

칸 안의 값: 도착 로봇 · makespan. makespan은 한 실행에서 마지막 로봇이 끝난 시각의 seed 평균입니다. 도착하지 못한
로봇은 멈춘 시각으로 셉니다(timeout은 50 s). 도착하지 못한 로봇은 따로 적지 않으면 모두 timeout입니다.
Dijkstra의 "측정 속도"는 다른 로봇의 속도를 재는 `merit_measured`이고, space-time의 "측정 속도"는 자기 순항 속도로
계획 시각을 만드는 `--timing measured`라 서로 다른 방법입니다.

정확한 위치:

| | 1.6 m/s | 2.0 m/s | 측정 속도 | tracker |
|---|---|---|---|---|
| 4대 Dijkstra | 80/80 · 27.4 s | 80/80 · 28.2 s | 80/80 · 27.7 s | 80/80 · 25.4 s |
| 4대 ST, 길이 bid | 80/80 · 27.3 s | 80/80 · 28.6 s | 80/80 · **24.7 s** | 80/80 · **23.7 s** |
| 4대 ST, 시간 bid | 80/80 · 29.0 s | 79/80 (기둥 1) · 27.2 s | 80/80 · 26.3 s | 80/80 · 26.2 s |
| 6대 Dijkstra | 59/60 · 32.7 s | 59/60 · 39.5 s | 59/60 · 33.5 s | 60/60 · 35.7 s |
| 6대 ST, 길이 bid | 60/60 · 34.1 s | 60/60 · **28.3 s** | 55/60 · 41.5 s | 58/60 · 38.7 s |
| 6대 ST, 시간 bid | 60/60 · 34.0 s | 60/60 · 29.5 s | 59/60 · 38.0 s | 59/60 · 33.8 s |
| 8대 Dijkstra | 64/80 · 46.6 s | 74/80 · 47.5 s | 79/80 · 40.1 s | 69/80 (로봇–로봇 2) · 45.5 s |
| 8대 ST, 길이 bid | 78/80 · **37.7 s** | 76/80 · 45.2 s | 74/80 · 43.3 s | 78/80 · 38.3 s |
| 8대 ST, 시간 bid | 78/80 (기둥 1) · 40.9 s | 73/80 · 47.0 s | 77/80 · 40.9 s | 79/80 · 39.4 s |

보일 때만 위치 앎 (Dijkstra의 측정 속도는 정확한 위치가 필요해서 없음):

| | 1.6 m/s | 2.0 m/s | 측정 속도 | tracker |
|---|---|---|---|---|
| 4대 Dijkstra | 79/80 · 28.0 s | 80/80 · 28.1 s | – | 80/80 · 26.2 s |
| 4대 ST, 길이 bid | 80/80 · **23.0 s** | 80/80 · 26.4 s | 78/80 · 29.1 s | 80/80 · 24.7 s |
| 4대 ST, 시간 bid | 80/80 · 25.2 s | 79/80 (기둥 1) · **22.2 s** | 78/80 · 30.9 s | 80/80 · 26.3 s |
| 6대 Dijkstra | 60/60 · 32.6 s | 60/60 · 33.6 s | – | 55/60 · 41.2 s |
| 6대 ST, 길이 bid | 60/60 · 32.9 s | 60/60 · **28.8 s** | 60/60 · 34.5 s | 59/60 · 33.9 s |
| 6대 ST, 시간 bid | 60/60 · 29.8 s | 59/60 · 33.8 s | 60/60 · 32.6 s | 58/60 · 34.2 s |
| 8대 Dijkstra | 77/80 · 43.5 s | 69/80 (로봇–로봇 4) · 46.4 s | – | 69/80 · 47.5 s |
| 8대 ST, 길이 bid | 75/80 · 44.0 s | 78/80 · 41.7 s | 76/80 · 42.8 s | 79/80 · 38.8 s |
| 8대 ST, 시간 bid | **80/80** · **35.8 s** | 77/80 · 42.5 s | 79/80 · 40.8 s | 78/80 · 41.9 s |

- 8대에서 space-time은 Dijkstra가 약했던 조건의 도착 수를 크게 올립니다(정확한 위치 1.6 m/s 64 → 78,
  tracker 69 → 78–79). 다만 Dijkstra의 가장 좋은 조건(측정 속도 79/80)을 넘지는 않습니다.
  보일 때만 + 1.6 m/s + 시간 bid는 8대 80/80, 35.8 s로 이 표에서 가장 좋습니다.
- 4대에서는 makespan이 줄어드는 조합이 있습니다(정확한 위치의 측정 속도·tracker + 길이 bid, 보일 때만의 1.6 m/s +
  길이 bid). 6대는 2.0 m/s에서 빨라지고(39.5 → 28.3 s), 측정 속도에서는 느려집니다(33.5 → 41.5 s, 55/60).
- 길이 bid와 시간 bid 중 어느 쪽이 나은지는 조건마다 다릅니다.
- **충돌:** space-time 실행에서 충돌로 멈춘 로봇(표의 "기둥 1")은 모두 기둥과의 충돌입니다(커밋 9992d43에서 확인).
  space-time 실행은 충돌 기록이 생기기 전에 돌린 것이라 로봇–로봇 접촉 구간(중심 거리 < 2.0 m, 멈추지 않음)은
  기록이 없습니다. Dijkstra 쪽의 로봇–로봇 충돌은 위의 두 경우(8대 tracker seed 4, 보일 때만 2.0 m/s seed 0, 1)입니다.
- 유의성 검정은 하지 않았습니다. 6·8대는 seed 10개입니다.

**ST + 판정, 지금 기본** (`--planner spacetime`, merit_shared, 길이 bid, 정확한 위치, 4/6/8대 × seed 0–9 ×
시각 옵션 4개(1.6 m/s, 2.0 m/s, 측정 속도, tracker) = 120번). 판정 없는 ST(`--no_st_judge`)는 원판을 bin 앞뒤 0.5 s로 놓고
출발점·목표 2.5 m 안은 빼므로, 새 경로가 bid의 conflict 판정(±1 s)에 걸려도 모르고 벌점 없이 냅니다. ST + 판정은
탐색이 판정과 같은 시간 창으로 피하고, 계획 뒤 같은 판정(`first_conflict`)으로 검사해 걸리면 TimedDijkstra처럼
원판을 더해 다시 찾습니다. 그래도 남으면 새 경로에 conflict 벌점 50을 붙입니다(method.md §6.4).

| | 4대 도착 · 시간 | 6대 도착 (timeout) · 시간 | 8대 도착 (timeout) · 시간 | 8대 새 경로가 판정에 걸림 | 8대 0.9 s 넘은 주기 (1.6 m/s / start_tracker) |
|---|---|---|---|---|---|
| Dijkstra (±1 s, 8번) | 160/160 · 27.3 s | 237/240 (3) · 26.8 s | 286/320 (32) · 33.6 s | 47% | 0% / – |
| ST, 판정 없음 (±1 s) | 160/160 · 25.9 s | 233/240 (7) · 27.2 s | 306/320 (14) · 30.6 s | 45% | 0% / 1% |
| ST + 판정, ±1 s · 8번 | 160/160 · 25.1 s | 235/240 (5) · 26.0 s | 313/320 (6) · 29.2 s | 21% | 13% / 27% |
| **ST + 판정, ±0.5 s · 4번 (지금 기본)** | 160/160 · 25.7 s | 235/240 (5) · 26.2 s | 311/320 (8) · 28.8 s | 22% | **0.3% / 5%** |

- 시간: 4대는 마지막 로봇의 도착 시각, 6·8대는 로봇별 도착 시각의 평균(못 가면 50 s). 둘 다 시각 옵션 4개의 평균.
- 0.9 s 넘은 주기: 한 사이클에서 계획 시간(bid + 채택 재계획)이 가장 긴 로봇이 계획 지연 0.9 s를 넘은 비율.
  Python 한 스레드, 실행 6개 동시, seed 0–9, 1.6 m/s와 `--timing start_tracker`로 따로 쟀습니다.
- 판정에 걸리는 새 경로는 45% → 21%로 줄고, 걸린 뒤 다음 사이클에 풀리는 비율은 34% → 61%(8대)로 오릅니다.
  남는 conflict는 대부분 출발점 바로 옆(2.5 m 안, 원판을 놓지 않는 곳)이라 다시 찾기로 풀리지 않습니다.
- ±0.5 s · 4번: ±1 s와 같은 seed끼리 비교한 도착 시간은 12개 조합 중 9개가 구분되지 않습니다. 4번과 8번은 모든
  로봇의 결과가 똑같습니다(5–8번째 다시 찾기는 같은 원판으로 같은 경로를 냈습니다). 새 경로 하나당 다시 찾기는
  8대에서 1.47번 → 0.58번입니다.
- Dijkstra는 최대 다시 찾기를 4번으로 줄이면 8대 도착이 286 → 265로 줄어서 8번을 그대로 둡니다. Dijkstra를 ±0.5 s로
  돌리면 도착은 거의 같았지만(287/320), 기본은 ±1 s로 둡니다(다른 변형을 ±0.5 s로 돌려 보지 않았습니다).
- **충돌**(120번 중): 로봇–로봇 충돌(중심 거리 < 2.0 m)이 난 실행 Dijkstra 4, ST 4, ST + 판정 ±1 s 3, ±0.5 s 1.
  그로 멈춘 로봇 Dijkstra 2, 나머지 0. 로봇–벽 충돌로 멈춘 로봇 Dijkstra 0, ST 0, ST + 판정 1(±1 s, ±0.5 s 모두).
- 이 표의 실행은 `outputs/token_replan/planner_compare/runs/merit/`의 seed 0–9입니다(아래).

**ST + 판정 vs Dijkstra, seed 0–19, merit와 rr** (`planner_compare/`, [docs/results/planner_compare.md](docs/results/planner_compare.md)).
위 표를 seed 0–19와 round robin으로 넓혔습니다(96개 설정 × 20번). 같은 seed·옵션끼리 시간 차이, 옵션 4개를 모아 80쌍,
ST + 판정 − Dijkstra(음수면 ST + 판정이 빠름):

| | 4대 | 6대 | 8대 |
|---|---|---|---|
| merit | −0.89 s (53:27, p = 0.005) | −0.12 s (p = 0.738) | **−3.71 s** (57:23, p < 0.001) |
| rr | **+2.88 s** (16:62, p < 0.001) | −0.16 s (p = 0.738) | **−3.45 s** (59:21, p < 0.001) |

- 8대 도착은 merit 606 vs 574/640, rr 598 vs 566/640, replan은 merit 2,554 vs 3,043번입니다.
- merit − rr은 ST + 판정에서 4/6/8대 모두 약 −1 s지만 구분되지 않습니다(p ≥ 0.057). Dijkstra 4대만 rr이 2.79 s 빠릅니다.
- 판정 없는 ST, ±1 s · 8번과 ST + 판정(기본)의 차이는 8대에서 구분되지 않습니다.
- 충돌: 로봇–로봇 충돌로 멈춘 로봇은 설정마다(80번) 0–4대, 로봇–벽 충돌로 멈춘 로봇은 0–2대입니다.

**하나씩 빼 보기** (8대, merit, 1.6 m/s, seed 0–19, [docs/results/ablations.md](docs/results/ablations.md)).

| 설정 | 도착 /160 | timeout | 로봇–로봇 멈춤 | 로봇–벽 멈춤 | 시간 |
|---|---|---|---|---|---|
| ST + 판정, DWA ① 벌점 ② 대기 끔 | 72 | 0 | 88 | 0 | 39.0 s |
| ST + 판정, ①만 | 154 | 6 | 0 | 0 | 28.2 s |
| **ST + 판정, ① + ② (기본)** | **158** | 2 | 0 | 0 | **27.1 s** |
| Dijkstra, 다시 찾기 X, ① 끔 | 58 | 5 | 97 | 0 | 42.6 s |
| Dijkstra, 다시 찾기 O, ① 끔 | 89 | 3 | 68 | 0 | 37.6 s |
| Dijkstra, 다시 찾기 X, ① 켬 | 82 | 78 | 0 | 0 | 42.3 s |
| **Dijkstra, 다시 찾기 O, ① 켬 (기본)** | **130** | 28 | 2 | 0 | **36.5 s** |

- ①(DWA가 다른 로봇의 1 s 뒤 예측 위치를 피함)이 없으면 robot 4–7이 약 5.8 s에 맵 가운데에서 부딪힙니다.
  ST + 판정에 ①을 켜면 −10.77 s(20:0)입니다. ②(space-time 계획의 대기)는 도착 154 → 158대, 시간은 구분되지 않습니다.
- TimedDijkstra의 다시 찾기는 ① 유무와 상관없이 약 5 s 빠릅니다(16:4, p = 0.012).

**토큰 대신 when2replan의 재계획 방법** (`replan_rules/`, [docs/results/replan_rules.md](docs/results/replan_rules.md)).
merit_shared에서 토큰과 bid만 빼고, 로봇마다 RL(학습된 DQN 그대로)이나 규칙으로 다시 계획할 때를 정했습니다
(`rl_shared`, `time_shared`, `stuck_shared`, `distance_shared`, `random_shared`). 1.6 m/s, seed 0–19, 같은 seed끼리
그 방법 − merit(음수면 빠름):

| ST + 판정 | 4대 | 6대 | 8대 | 8대 도착 /160 |
|---|---|---|---|---|
| merit (기준) | 28.7 s | 26.1 s | 27.1 s | 158 |
| RL | −0.05 s | −4.74 s | −1.35 s | 152 |
| time-based | +17.38 s | +6.45 s | +5.44 s | 160 |
| stuck-based | +7.82 s | +8.39 s | +9.84 s | 142 |
| distance-based | +8.23 s | −0.33 s | +4.75 s | 143 |
| random | +13.33 s | +9.72 s | +10.79 s | 135 |

- RL만 merit와 비슷하거나 빠르고, 규칙 기반 넷은 느립니다. RL은 4–5배 자주 다시 계획합니다.
- time-based는 모든 로봇이 같은 순간에 바꿔서 서로 엇갈리며 두 방향을 오갑니다(4대 seed 0의 robot 2: 13 s 동안 0.7 m).
- ST + 판정에서 time-based는 20개 seed가 모두 같은 실행이고 RL은 4가지뿐이라, 이 둘의 seed 비교는 독립 표본이 아닙니다.
- Dijkstra에서는 time과 random 8대가 대부분 막힙니다(도착 45, 39/160). RL은 −1.51 s(p = 0.115).
- 충돌: 로봇–로봇 충돌로 멈춘 로봇 0–2대, 로봇–벽 충돌로 멈춘 로봇 0–2대(설정마다 20번).

**lidar에 보인 다른 로봇을 지도에서 빼면** (`--scan_robots drop`, 판정 없는 ST라 다시 돌리려면 `--no_st_judge`,
`outputs/token_replan/scan_robots/`). 칸 안: 도착 로봇 · 실행별 makespan 평균.

| 설정 | `keep` (기본) | `drop` |
|---|---|---|
| 4대, 정확한 위치, 1.6 m/s, 길이 bid (seed 0–19) | 80/80 · 27.3 s | 79/80 · 27.4 s |
| 4대, 정확한 위치, 1.6 m/s, 시간 bid (seed 0–19) | 80/80 · 29.0 s | 80/80 · 23.2 s |
| 4대, 보일 때만, 1.6 m/s, 시간 bid (seed 0–19) | 80/80 · 25.2 s | 80/80 · 21.1 s |
| 8대, 정확한 위치, 1.6 m/s, 길이 bid (seed 0–9) | 78/80 · 37.7 s | **42/80** · 49.0 s |
| 8대, 보일 때만, 1.6 m/s, 시간 bid (seed 0–9) | 80/80 · 35.8 s | **39/80** · 50.0 s |

- 4대에서는 `drop`이 시간 bid 두 설정에서 빨라졌지만, 8대에서는 절반 가까이 timeout입니다. 그래서 기본은 `keep`입니다.
- 충돌: 로봇–로봇 충돌로 멈춘 로봇과 로봇–벽 충돌로 멈춘 로봇은 모든 설정에서 0입니다. 로봇–로봇 접촉 구간(중심 거리
  < 2.0 m, 멈추지 않음)은 8대 정확한 위치 `drop`에서만 5번 있었습니다(가장 가까울 때 1.87 m).
- 유의성 검정은 하지 않았습니다.

**measured 속도 모델의 변형** (`st_measured_variants`, 4대, seed 0-19)

| | 정확한 위치, 길이 bid | 정확한 위치, 시간 bid | 보일 때만, 길이 bid | 보일 때만, 시간 bid |
|---|---|---|---|---|
| 기본 (`st_sweep5*`) | 80/80 · 24.7 s | 80/80 · 26.3 s | 78/80 · 29.1 s | 78/80 · 30.9 s |
| `--moving_speed 1.0` | 80/80 · 30.6 s | 78/80 · 29.7 s | 80/80 · 27.2 s | 80/80 · **25.7 s** |
| `--speed 2.0` (`default2`) | 79/80 (기둥 1) · 23.3 s | 80/80 · 28.0 s | 79/80 · 27.3 s | 66/80 (기둥 14) · 25.2 s |

- 가속·감속 구간을 빼고 순항 속도를 재면(`--moving_speed 1.0`) 보일 때만 + 시간 bid가 빨라지고(30.9 → 25.7 s),
  정확한 위치 + 길이 bid는 느려집니다(24.7 → 30.6 s).
- `default2`의 보일 때만 + 시간 bid에서는 20개 seed 중 14개에서 robot 3이 같은 기둥 모서리에 부딪혀 멈춥니다.

**Cell coordination** (`--coordination cells`, 4대, `merit_committed`, seed 0-4). 경로와 시각을 공유하지 않고,
기둥 사이의 정사각형 칸을 예약합니다. 로봇은 자기가 잡은 칸 사이로만 움직이므로 두 로봇 사이에는 항상 틈(2.1 m)이
하나 있습니다. 우선순위가 높은 로봇이 막히면 낮은 로봇이 옆 칸으로 비켜 줍니다(PIBT의 priority inheritance).

| 설정 | 도착 (5 seed) | makespan |
|---|---|---|
| cells 없음 (`merit_committed`) | 10/20, 10대 충돌로 멈춤 (원인 기록 없음) | – |
| cells | 7/20, 13대 timeout | 47.9 s |
| cells + `--dwa recovery` / `unicycle_recovery` | 17/20 / 19/20 | 47.7 / 47.0 s |
| cells + recovery + `--bid cells` (`--tau 2/4/8`) | 20/20 | 38.6 / 39.0 / 34.9 s |
| 위에 `--order`, `--claims`, `--push replan`, `--latency 1` 조합 (16개) | 18–20/20 | 31.3–40.6 s |
| 참고: 공유 Dijkstra 1.6 m/s, 같은 seed 0-4 | 20/20 | 27.8 s |

- 칸 예약만으로도 충돌은 사라지지만, DWA 회복과 칸을 고려한 bid가 있어야 모두 도착합니다.
- 가장 빠른 조합(`tau2_orderwait_pushreplan_claims_latency1`, 31.3 s)도 시각을 공유하는 방식(27.8 s)보다 느립니다.
- seed 5개, 4대만 돌렸습니다.

**Committed start** (단일 로봇, 이동 장애물 10개). 새 경로로 바꿀 때 로봇과 새 경로 사이의 거리가
약 0.2 m에서 0.12 m로 줄어듭니다. seed 4개로 짧게 확인한 값이고, 30 seed 결과는
`scripts/run_committed_start.sh`로 다시 만들어야 합니다.

**DMA-RRT 재현**은 `docs/dma_rrt_study_notes.md`에 정리되어 있습니다. 예를 들어 10대, open map에서
round_robin 대비 merit의 개선은 논문이 +21%, 우리 트리가 +16%입니다.

## 6. 검증

**정리 직후 (2026-11-26).** 같은 seed로 다시 실행해 기존 결과와 비교했습니다.

- `token_replan`: 다음 결과 파일이 **바이트 단위로 같습니다.**
  - 4대: `time_current`, `merit_committed`, `rr_committed`
  - 8대: `merit_measured`, `rr_shared`
  - 6대 `--speed 2.0`: `merit_shared`
- 4대 `merit_shared`, `rr_shared`: 이전 파일에는 나중에 추가된 `prediction_errors` 필드가 없습니다.
  그 필드를 빼면 같습니다.
- `multi_robot_baseline`: 4대의 `time_based_replan`, `rl_based_replan` CSV 8개가 원본 `log/`와 같습니다.
- `committed_start`, `sparse_path`, `dma_rrt_study`의 데모(`demo_rrt`, `demo_team`, 논문 맵 포함), `replay.sh`가
  모두 정상 실행되고 출력이 생성됩니다.

**이후 (2026-12-01부터).** 새 옵션은 모두 기본값에서 꺼져 있습니다. `tests/test_default_unchanged.py`는
hybrid_astar와 dwa_options를 import한 프로세스에서 기본 설정으로 5개 실행을 다시 돌려, 커밋된 결과 YAML과
바이트 단위로 같은지 확인합니다(`sweep/`의 4대 1.6 m/s, 6대 tracker 보일 때만, 8대 2.0 m/s 위치 X,
`4robot/merit_committed`, 그리고 Hybrid A\* 4대 1.6 m/s).

## 7. 주의할 점과 남은 일

- **Dijkstra는 numpy 전역 난수 상태에 의존합니다.** 동점인 셀을 `np.random`으로 고르기 때문입니다.
  로봇마다 난수 상태를 따로 두므로(`RobotStateExchanger`), 스레드에서 `np.random`을 추가로 호출하면 경로가 바뀝니다.
  토큰은 자체 `default_rng`를 씁니다. Hybrid A\*도 동점을 `np.random`으로 깨지만, 동점 자체가 드뭅니다.
- **관측 차원을 바꾸면 `trained_model/`을 쓸 수 없습니다.** `config/rl_params/default.yaml`이 관측 차원을 정합니다.
- **env를 직접 고치지 않습니다.** 모든 아이디어는 `env._global_planner` / `env._local_planner`를 감싸거나
  `simulator.step`, `dwa._eval_trajectory`를 패치하는 방식으로 적용합니다. DWA 옵션도 DWAPlanner 인스턴스 하나만
  바꿉니다. `navigation_stack_py`의 내부 이름이 바뀌면 함께 고쳐야 합니다.
- **`--positions exact`(기본)는 모든 로봇의 실제 위치를 0.1 s마다 읽습니다.** 통신으로 설계한 것이 아니라,
  시뮬레이터끼리 시각을 맞추는 `RobotStateExchanger`의 값을 그대로 쓰는 것입니다. 그래서 지연, 잡음, 통신 범위,
  가려짐이 없습니다. `visible`도 보이는 동안은 정확한 위치와 로봇 번호를 압니다(lidar 점에서 추정하지 않음).
- **충돌 기록은 2026-12-03 이후 실행에만 있습니다.** 그 전 결과(`sweep/`, `st_sweep*`의 space-time과 `dj_*`)의
  `outcome: collision`은 로봇–로봇인지 기둥인지 YAML만으로는 알 수 없습니다. 원인이 필요하면 같은 설정으로 다시
  돌려 `collisions/`를 만드세요.
- **남은 일:**
  - 결과가 없는 옵션(`--timing start`, `--horizon td`, `--progress`, `--hold`)을 sweep으로 돌리고 결과를
    이 README와 docs에 추가합니다.
  - `st_*` space-time sweep(판정 없음, 시간 bid, 보일 때만)과 cell coordination의 결과를 `docs/results/`에 문서로
    정리하고, sweep을 돌린 스크립트(4절의 설정표)를 `ablation_sweep.py`의 study로 넣습니다. 지금은 YAML만 있습니다.
    ST + 판정과 Dijkstra의 비교는 `planner_compare`로 정리했습니다.
  - Dijkstra 4대에서 rr이 merit보다 빠른 이유(1.6 m/s와 2.0 m/s에서 20 seed 모두)를 확인합니다.
  - `replan_rules`를 seed마다 실제로 달라지는 조건(출발·목표 변화, 초기 위치 흔들림)으로 다시 돌리고, 다른 시각 옵션도
    돌립니다. RL을 다중 로봇 세팅에서 다시 학습하거나 토큰과 결합합니다.
  - space-time의 로봇–로봇 접촉 구간을 보려면 충돌 기록과 함께 다시 돌립니다.
  - 보일 때만(`--positions visible`)을 rr로 돌리고, 정확한 위치 대신 lidar 점으로 추정한 위치와 데이터 연관을
    넣습니다. 6대 tracker의 robot 3 timeout도 확인합니다(timing_sweep.md 7절).
  - 위치 공유 X에서 충돌을 막으려면 로봇이 시각표를 따라야 합니다. space-time의 대기는 대기 지점에서만 DWA를
    멈추므로, 그 사이 구간도 시각표를 따르게 하는 방법을 시험합니다.
  - 공유 없는 변형(`time_current`, `merit_committed`, `rr_committed`)을 `token_sweep`과 같은 seed 10개로 돌립니다
    (현재는 seed 0만).
  - cell coordination을 6–8대와 더 많은 seed로 돌립니다.
  - 30 seed로 committed_start 결과를 다시 만듭니다.
  - 6–8대 timeout(서로 막힘, 맴돎, DWA가 기둥 모서리에서 갇힘)은 seed와 시각 가정에 상관없이 생깁니다.
    seed 0에서 확인한 종류는 [docs/results/timing_sweep.md](docs/results/timing_sweep.md) 3절에 있습니다.
  - RL(DQN)이 재계획 여부를 정하는 방식과 토큰, 공유 계획을 결합합니다.
