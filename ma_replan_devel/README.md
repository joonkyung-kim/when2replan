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
| 3 | 재계획한 경로를 시간 정보와 함께 공유하면? (shared / measured) | `ma_replan/shared_plans.py`, `experiments/token_replan.py` | `outputs/token_replan/` |
| 4 | Dijkstra 경로를 RRT처럼 sparse waypoint로 바꿔도 될까? | `ma_replan/sparse_path.py`, `experiments/sparsify_path.py`, `experiments/sparse_tracking.py` | `outputs/sparse_path/` |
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
│   ├── merit_token.py              MeritToken (merit / round robin), compute_bid (eq. 5), PostingPlanner
│   ├── shared_plans.py             PlanBoard, SpeedTracker, TimedDijkstra, patch_dwa
│   ├── sparse_path.py              line_of_sight / RDP / resample / to_tree, SparseGlobalPlanner
│   ├── video.py                    side_by_side, grid_video (ffmpeg)
│   └── pygame_visualizer.py        when2replan 시각화 도구 사본 (다중 로봇 렌더링 포함)
├── experiments/                    ★ 실행 진입점 (python -m experiments.<name>)
│   ├── multi_robot_baseline.py     (Hydra) 로봇마다 when2replan 방법: rl / time / stuck / distance / random / no
│   ├── committed_start.py          단일 로봇: current와 committed 비교 (여러 seed 병렬 실행)
│   ├── token_replan.py             다중 로봇: time_* / merit_* / rr_* 변형
│   ├── sparsify_path.py            sparse 경로 분석 그림
│   ├── sparse_tracking.py          촘촘한 경로와 sparse 경로 추종 비교 영상
│   ├── explanation/                설명 영상 3개 (record*.py: 내부 정보 기록, make_*video.py: 렌더링)
│   └── dma_rrt_study/              DMA-RRT 재현용 demo_* / compare_*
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
│   └── paper/                      DMA-RRT 논문 PDF (git에는 올리지 않음)
├── video/explanation/             설명 영상(committed vs shared, 빨간 원, DWA)과 단계별 설명 README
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
| `scripts/run_token_replan.sh [args]` | 인자 없이 실행하면 `outputs/token_replan`의 실행 전체를 재현. 인자를 주면 `token_replan.py`에 그대로 전달. 예: `--robots 6 --variants time_current merit_shared rr_shared --seed 1 [--no_video] [--speed 2.0]` | 4대 4개 변형은 영상 없이 약 45초 |
| `scripts/run_committed_start.sh [args]` | 인자 없이 실행하면 30 seed × 4 방법 × 2 모드, 이어서 seed 1, 23, 33의 비교 영상. 예: `--seeds 50 --workers 20`, `--video time_based_replan 1` | 4 seed에 약 1분 |
| `scripts/run_sparse_path.sh [args]` | sparsify 그림, 그리고 촘촘한 경로와 sparse 경로의 추종 영상 | 약 1분 |
| `scripts/run_dma_rrt_study.sh demos\|compare\|<module> [args]` | DMA-RRT 재현용 데모와 비교 실험 | `compare`는 수 시간 |
| `scripts/replay.sh <data.pkl> <map.pkl> [--headless --save_path x.mp4]` | 저장된 실행을 다시 렌더링 | |

Python으로 직접 실행하려면 `ma_replan_devel/`에서 `python -m experiments.token_replan --help`처럼 하면 됩니다.

## 4. outputs 구조

새 실행 결과는 모두 `outputs/` 아래에 저장됩니다. 기본 경로가 절대경로라서 어디서 실행해도 같은 곳에 저장됩니다.

```
outputs/
├── multi_robot_baseline/<N>robot/<seed>/<method>/{csv, pkl, video}/
├── committed_start/{results.yaml, videos/, comparison/, replay/}
├── token_replan/<N>robot[_speed<S>]/
│   ├── results/<variant>_seed<k>.yaml   로봇별 outcome/time/replans/travel/min_dist, 사이클별 holder/bid, 예측 오차
│   ├── videos/<variant>_seed<k>.mp4     robot 0 시점, 다른 로봇과 그 경로도 표시
│   ├── token/<variant>_seed<k>_token.png 토큰 보유자, bid, 재계획 타임라인 (shared 변형만)
│   ├── grid/                            변형 3-4개를 나란히 놓은 영상
│   └── replay/                          시각화 도구용 pkl (git 제외)
├── sparse_path/{figures, videos, replay}/
├── dma_rrt_study/<step folder>/
└── hydra/                               Hydra 실행 로그 (git 제외)
```

## 5. 현재 결과 요약 (16 pillar 맵, seed 0 또는 2, 실행 1-2회)

**Baseline** (`multi_robot_baseline/4robot`, seed 0). when2replan의 방법을 그대로 쓰면 모든 방법에서 4대 중
2대가 중앙에서 충돌합니다. `no_replan`은 2대 충돌, 2대 timeout입니다.

| 방법 | 도착 | 충돌 | 재계획 (4대 합) | 최소 로봇 간 거리 [m] |
|---|---|---|---|---|
| rl_based_replan | 2/4 | 2 | 80 | 1.63 |
| time_based_replan | 2/4 | 2 | 87 | 1.57 |
| distance / stuck / random | 2/4 | 2 | 73 / 51 / 61 | 1.62-1.66 |

**Token과 계획 공유** (`token_replan`)

| 로봇 수 | time_current | 토큰만 (merit/rr, current/committed) | 토큰 + 공유 (`*_shared`) | 토큰 + 공유 + 속도 측정 (`*_measured`) |
|---|---|---|---|---|
| 4 | 2/4, 충돌 | 2-3/4, 충돌 | **4/4** (merit, rr 모두) | – |
| 6 | 4/6, 충돌 | – | **6/6** (seed 0, 2) | – |
| 8 | 8/8, 재계획 268회 | – | 5-6/8, timeout | **8/8**, 재계획 34-38회 |
| 8, `--speed 2.0` | – | – | 8/8 | – |

- 계획을 공유하면 충돌이 사라지고, 재계획 횟수가 time based의 약 1/7로 줄어듭니다.
- merit과 round-robin 사이에는 아직 뚜렷한 차이가 없습니다.

**Committed start** (단일 로봇, 이동 장애물 10개). 새 경로로 바꿀 때 로봇과 새 경로 사이의 거리가
약 0.2 m에서 0.12 m로 줄어듭니다. seed 4개로 짧게 확인한 값이고, 30 seed 결과는
`scripts/run_committed_start.sh`로 다시 만들어야 합니다.

**DMA-RRT 재현**은 `docs/dma_rrt_study_notes.md`에 정리되어 있습니다. 예를 들어 10대, open map에서
round_robin 대비 merit의 개선은 논문이 +21%, 우리 트리가 +16%입니다.

## 6. 정리 후 검증 (2026-11-26)

같은 seed로 다시 실행해 기존 결과와 비교했습니다.

- `token_replan`: 다음 결과 파일이 **바이트 단위로 같습니다.**
  - 4대: `time_current`, `merit_committed`, `rr_committed`
  - 8대: `merit_measured`, `rr_shared`
  - 6대 `--speed 2.0`: `merit_shared`
- 4대 `merit_shared`, `rr_shared`: 이전 파일에는 나중에 추가된 `prediction_errors` 필드가 없습니다.
  그 필드를 빼면 같습니다.
- `multi_robot_baseline`: 4대의 `time_based_replan`, `rl_based_replan` CSV 8개가 원본 `log/`와 같습니다.
- `committed_start`, `sparse_path`, `dma_rrt_study`의 데모(`demo_rrt`, `demo_team`, 논문 맵 포함), `replay.sh`가
  모두 정상 실행되고 출력이 생성됩니다.

## 7. 주의할 점과 남은 일

- **Dijkstra는 numpy 전역 난수 상태에 의존합니다.** 동점인 셀을 `np.random`으로 고르기 때문입니다.
  로봇마다 난수 상태를 따로 두므로(`RobotStateExchanger`), 스레드에서 `np.random`을 추가로 호출하면 경로가 바뀝니다.
  토큰은 자체 `default_rng`를 씁니다.
- **관측 차원을 바꾸면 `trained_model/`을 쓸 수 없습니다.** `config/rl_params/default.yaml`이 관측 차원을 정합니다.
- **env를 직접 고치지 않습니다.** 모든 아이디어는 `env._global_planner` / `env._local_planner`를 감싸거나
  `simulator.step`, `dwa._eval_trajectory`를 패치하는 방식으로 적용합니다.
  `navigation_stack_py`의 내부 이름이 바뀌면 함께 고쳐야 합니다.
- **남은 일:**
  - seed를 늘려 통계를 냅니다(현재는 seed 1-2개).
  - 30 seed로 committed_start 결과를 다시 만듭니다.
  - 8대, 고정 속도로 공유할 때 생기는 timeout: seed 0에서는 멈춘 로봇을 1.6 m/s로 움직인다고 예측해서 로봇 0, 3, 6이
    서로의 DWA penalty에 막혀 멈춘 것이 원인입니다(`video/explanation/dwa_explained.mp4` ⑦). 다른 seed는 확인하지 않았습니다.
  - RL(DQN)이 재계획 여부를 정하는 방식과 토큰, 공유 계획을 결합합니다.
