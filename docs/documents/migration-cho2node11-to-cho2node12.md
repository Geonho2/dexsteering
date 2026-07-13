# cho2node11 → cho2node12 이전 조사 (2026-07-03)

이 문서는 cho2node11의 `docker-kgh` 컨테이너(컨테이너 ID `8b8652535196`, 이 조사를
수행한 세션이 실제로 attach되어 있는 그 컨테이너) 내부에서 조사 가능한 정보를 최대한
긁어모은 결과다.

## ⚠️ 조사 방법의 한계 (먼저 읽을 것)

이 세션은 **컨테이너 내부**에서 실행되고 있고, 컨테이너에는 `docker` CLI나
`docker.sock`이 마운트되어 있지 않다 (`which docker` → 없음, `/var/run/docker.sock`
없음). 따라서 요청하신 항목 중 아래는 **호스트 쪽 터미널에서 직접 실행해야** 한다 —
이 문서에는 대신 무엇을 실행하면 되는지와, 컨테이너 내부에서 간접적으로 유추한 값을
적어뒀다.

- `docker inspect docker-kgh` (전체 마운트/환경변수/GPU 설정) — 아래 "간접 유추" 참고
- `docker images`, `docker ps -a`
- 호스트 쪽 `find / -maxdepth 4 -iname "dexter" -o -iname "isaacgym"` (컨테이너 안에서는
  컨테이너 자신의 루트만 보이고 호스트 파일시스템은 안 보임)
- `nvidia-smi`의 정상 출력 — 이 세션의 exec 컨텍스트에서는 `nvidia-smi`가
  `Unable to determine the device handle for GPU0000:18:00.0: Unknown Error`로 실패한다
  (커널 드라이버 정보는 `/proc/driver/nvidia/gpus/*/information`으로 우회 확인 가능했고
  아래 8번에 그 결과를 실었다). 컨테이너 안에서 직접 터미널을 열고 재시도해보길 권한다.
- `~/.bashrc`/`~/.bash_aliases`에 있는 "호스트에서 이 컨테이너를 어떻게 띄웠는지"에 대한
  기록은 못 찾음 (root의 `.bash_aliases`는 없고 `.bashrc`엔 docker 관련 alias 없음).
  대신 `/root/.bash_history`에서 단서를 하나 찾음 — 아래 5번 참고.

이 한계를 빼면 나머지는 컨테이너 안에서 직접 확인한 실측값이다.

---

## 0. 컨테이너 마운트 구조

`mount` / `df -h` / `findmnt`로 실측한 결과, `/workspace` 밑 6개 항목의 실제 성격이
**셋으로 갈린다** — 이게 이번 조사에서 가장 중요한 발견이다.

| 경로 | 실제 위치 | 비고 |
|---|---|---|
| `/workspace/CSDF` | **호스트 마운트** (`/dev/sdd1`, ext4, 916G 중 67% 사용) | `docker run -v`로 개별 마운트된 것으로 보임 |
| `/workspace/Grasp-as-You-Say` | **호스트 마운트** (`/dev/sdd1`, 위와 동일 파티션) | 〃 |
| `/workspace/PartField` | **호스트 마운트** (`/dev/sdd1`, 위와 동일 파티션) | 〃 |
| `/workspace/dexter` | **컨테이너 내부 overlay 레이어에만 존재** (`overlay` on `/`, 492G 중 52% 사용, 호스트 쪽은 `/var/lib/docker/overlay2/.../diff`) | ⚠️ 마운트 아님 |
| `/workspace/isaacgym` | **컨테이너 내부 overlay 레이어에만 존재** | ⚠️ 마운트 아님 |
| `/workspace/IsaacGym_Preview_4_Package.tar.gz` | **컨테이너 내부 overlay 레이어에만 존재** | ⚠️ 마운트 아님 |
| `/root/data` (dexgys_final, OakInk — 아래 3번 참고) | **컨테이너 내부 overlay 레이어에만 존재** | ⚠️ 마운트 아님, 16GB |

**결론: dexter, isaacgym, `IsaacGym_Preview_4_Package.tar.gz`, `/root/data`(실데이터셋)는
호스트 어디에도 원본이 없다.** 이 컨테이너를 지우면 같이 사라진다. 이전 시 반드시
`docker cp` 또는 컨테이너 안에서 tar로 묶어 scp/rsync로 **명시적으로 꺼내야** 한다.
CSDF/Grasp-as-You-Say/PartField는 호스트의 `/dev/sdd1` 파티션(아마 `docker-kgh`를 맨
처음 DexGYS용으로 세팅할 때 만든 마운트)에 실제로 존재하므로, 그 호스트 경로만 알면
새 서버에서도 같은 방식으로 마운트하거나 그대로 복사하면 된다 — 다만 이 컨테이너
안에서는 호스트 쪽 경로(`/dev/sdd1`가 호스트의 어느 디렉터리인지)를 알아낼 방법이 없다.
호스트에서 `docker inspect docker-kgh --format '{{json .Mounts}}'`로 확인 필요.

**호스트 쪽에서 실행해서 확인할 것:**
```bash
docker inspect docker-kgh --format '{{json .Mounts}}' | python3 -m json.tool
```

---

## 1. Git 저장소 상태

| 경로 | git repo? | remote | branch | 커밋 안 된 변경 | 최신 커밋 |
|---|---|---|---|---|---|
| `/workspace/dexter` | ✅ | `https://github.com/junha-l/dexter.git` | `main` | **있음** (5개, 아래 상세) | `17940b5` "initial code release" (2026-06-03) |
| `/workspace/isaacgym` | ❌ | — | — | — | git repo 아님 (예상대로 tar.gz 배포 패키지) |
| `/workspace/Grasp-as-You-Say` | ✅ | `https://github.com/iSEE-Laboratory/Grasp-as-You-Say.git` | `exp/clip-limitation` | 116개 파일 변경 (참고용, dexter 아님) | `4d11fc8` "add CLIP limitation experiment scripts and results" (2026-04-17) |
| `/workspace/PartField` | ✅ | `https://github.com/nv-tlabs/PartField.git` | `main` | 11개 파일 변경 | `50d56ce` "Update README.md" (2025-07-16) |
| `/workspace/CSDF` | ✅ | `https://github.com/wrc042/CSDF.git` | `main` | 1개 파일 변경 | `41ce605` "Update README.md" (2022-07-30) |

> 세 repo(Grasp-as-You-Say/PartField/CSDF)는 호스트 uid `1008`(다른 사용자) 소유라
> `git`이 처음엔 "dubious ownership" 에러를 냈다. 조사를 위해
> `git config --global --add safe.directory <path>`를 3개 추가했다 (읽기 전용 조사,
> 내용은 건드리지 않음 — 새 서버에서도 마찬가지로 이 설정이 필요할 수 있음).

### dexter의 커밋 안 된 변경사항 (`git status --porcelain`)
```
 M .gitignore
 M benchmark/dexgys/validator.py   ← Isaac Gym GPU PhysX 세그폴트 우회 패치, 아래 2번 참고
?? docs/                            ← 이번 연구 문서 (진행상황, 환경설정 노트 등)
?? scratch/                         ← 실험 스크립트/결과 스크래치 공간
?? uv.lock                          ← uv가 생성한 락파일 (아직 git add 안 됨)
```
**이전할 때 이 4가지가 가장 중요하다** — git clone만으로는 안 따라온다.
`docs/`, `scratch/`, `uv.lock`, 그리고 `validator.py` 패치.

---

## 2. IsaacGym 상세

- **원본 tar.gz**: `/workspace/IsaacGym_Preview_4_Package.tar.gz`, **192MB** (201,141,673 bytes,
  1215개 파일), 2026-06-19 13:48 생성.
- **`/workspace/isaacgym`가 이 tar.gz를 푼 것인지**: 확인됨. tar.gz 최상위 목록
  (`isaacgym/README.txt`, `isaacgym/python`, `isaacgym/docs`, `isaacgym/docker` 등)이
  `/workspace/isaacgym`의 실제 디렉터리 구조와 정확히 일치한다. `docs/documents/table-reproduce.md`에도
  "이 머신에서 (dexter 작업 이전) DexGYS 작업 때 이미 풀어놓은 걸 재사용"이라고
  적혀 있어 원래 `docker-kgh`를 DexGYS용으로 처음 세팅할 때 압축 해제된 것으로 보인다.
- **설치 방식**: `pip install -e .` (editable) 방식이며, **두 군데에 각각 설치돼 있다**:
  1. **시스템 레벨 Python 3.8** (`/usr/bin/python3.8`, `/usr/local/lib/python3.8/dist-packages/isaacgym.pth`
     → `/workspace/isaacgym/python`) — `torch 1.13.1+cu117`, `torchvision 0.14.1+cu117`,
     `pytorch3d 0.7.2` 등도 함께 설치돼 있음. **이게 원래 docker-kgh/DexGYS 때 만들어진
     레거시 환경으로 추정** (CUDA 11.7 시대 버전 조합).
  2. **`/workspace/dexter/.venv-isaacgym`** (uv로 만든 별도 venv, Python 3.8.20) —
     `benchmark/dexgys/README.md`의 Part B 안내를 따라 만든 **dexter 전용 환경**.
     `torch 2.4.1`, `numpy 1.24.4`, `open3d 0.19.0`, `scipy`, `trimesh`, `csdf`(editable),
     `pytorch_kinematics`(editable)가 설치돼 있고, isaacgym도 여기 별도로
     editable 설치됨 (`__editable__.isaacgym-1.0rc4.pth` → 역시 `/workspace/isaacgym/python`
     가리킴). **실제로 지금 쓰는 건 이쪽.**
  - 별도 conda env 아님 (isaacgym이 기본 제공하는 `create_conda_env_rlgpu.sh`는 안 씀).
- **버전**: Preview 4, `setup.py` 기준 `version='1.0.preview4'`,
  `python_requires='>=3.6,<3.9'` (그래서 Python 3.8 venv가 필요).
- **라이선스**: `setup.py`에 `license='Copyright (c) 2020-2022, NVIDIA CORPORATION.
  All rights reserved.'`로 명시. NVIDIA Isaac Gym Preview 시리즈는 NVIDIA Developer
  계정 로그인 + EULA 동의 후 다운로드해야 하는 패키지이고, **NVIDIA가 이미 Isaac
  Gym Preview를 deprecate하고 Isaac Sim/Isaac Lab으로 이전을 권장 중이라 재다운로드
  자체가 안 될 수도 있다.** → **`IsaacGym_Preview_4_Package.tar.gz` 원본(192MB)을
  그대로 복사해가는 걸 강력히 권장.** 압축 푼 `/workspace/isaacgym`(656MB)도 같이
  가져가면 재압축해제 수고를 덜 수 있음.
- **환경변수**: `.bashrc`에
  ```bash
  export LD_LIBRARY_PATH=/usr/local/lib/python3.8/dist-packages/torch/lib:$LD_LIBRARY_PATH
  ```
  가 추가돼 있음 (베이스 이미지가 이미 설정한 `LD_LIBRARY_PATH`에 시스템 Python
  3.8의 torch lib 경로를 앞에 붙이는 형태 — 아래 4번 env 덤프 참고). 이건 **시스템
  레벨 isaacgym 설치(위 1번)**를 겨냥한 설정으로 보이고, `.venv-isaacgym` 쪽은 venv
  자체의 site-packages 경로 해석으로 동작하므로 이 변수에 의존하지 않을 가능성이 큼
  — 다만 원 저자가 왜 넣었는지 정확한 이유는 확인 못 했으니, 새 서버에서
  isaacgym import가 안 되면 이 줄부터 의심.
- **Isaac Gym 관련 CUDA 우회 패치**: `benchmark/dexgys/validator.py`에 커밋 안 된
  로컬 패치가 있음 (GPU PhysX가 이 하드웨어에서 세그폴트해서 CPU PhysX로 강제).
  자세한 내용과 새 서버에서 다시 검증이 필요한 이유는 아래 6-A번 참고.

---

## 3. 용량

| 대상 | 용량 |
|---|---|
| `/workspace/dexter` (전체) | **21G** |
| ├─ `datasets/` (huggingface에서 받은 `dexgys.tar.gz` 원본, 4.3GB) | 4.1G |
| ├─ `checkpoints/dexter_repo/` (동료 제공 baseline 체크포인트, `model.safetensors` ~1.2GB) | 1.2G |
| ├─ `test_output/` (baseline 검증용 예측 결과 3세트) | 41M |
| ├─ `thirdparty/` (csdf, pytorch_kinematics editable 소스) | 24M |
| ├─ `assets/` (shadowhand 메시/xml 등) | 12M |
| ├─ `docs/` (진행보고/조사문서, ⚠️ git 미추적) | 11M |
| ├─ `scratch/` (실험 스크래치, ⚠️ git 미추적) | 5.7M |
| ├─ `.venv/` + `.venv-isaacgym/` | (du 별도 미측정, 재현 가능하므로 이전 시 스킵 권장) |
| `/workspace/isaacgym` | **656M** |
| `/workspace/IsaacGym_Preview_4_Package.tar.gz` | **192M** |
| `/workspace/Grasp-as-You-Say` | 175G (참고용, dexter 작업 아님) |
| `/workspace/PartField` | 1.5G |
| `/workspace/CSDF` | 26M |
| `/root/data` (실 데이터셋, ⚠️ 컨테이너 내부에만 존재) | **16G** (`OakInk/` 5.7G + `dexgys_final/` 9.6G) |

**이전이 실제로 필요한 총량은 대략 `dexter`(21G, 그중 `.venv*`는 재생성 가능하므로
소스만 치면 훨씬 작음) + `isaacgym`(656M) + `IsaacGym_Preview_4_Package.tar.gz`(192M)
+ `/root/data`(16G) ≈ **38G 안팎**. `.venv`/`.venv-isaacgym`는 새 서버에서
`uv sync` / README 절차로 재생성하는 게 낫다 (컴파일된 `.so`가 정확한 Python/torch
ABI에 묶여있어서 그대로 복사하면 아래 6-B번 문제가 재발할 수 있음).

---

## 4. Docker 빌드 설정

`/workspace`에는 `docker-kgh`라는 이름의 Dockerfile은 없다 (컨테이너 이름은 호스트
쪽 `docker run --name`으로 붙인 것이지 이미지/Dockerfile 이름이 아님). 대신
**dexter 저장소 자체가 자기 완결적인 Docker 빌드 설정을 갖고 있다**:
`docker/Dockerfile`, `docker/build.sh`, `docker/run.sh` (2026-06-03 initial commit에
포함, 즉 저장소 origin 그대로 — DexGYS 때 처음 만든 게 아니라 dexter repo 자체 제공분).

### `docker/Dockerfile` 핵심 내용
- Base: `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`
- `uv 0.6.14` 바이너리를 이미지에 복사해 패키지 관리
- `TORCH_CUDA_ARCH_LIST="9.0 8.6 8.0"` (H100/A6000/A100용 — **TITAN RTX(sm_75)엔 안
  맞음**, 아래 6-C번 참고)
- `uv python install 3.11` 후 `uv sync`로 `pyproject.toml` 의존성 설치 (torch 2.8.0
  기준, CUDA 확장은 `no-build-isolation`으로 2단계 설치)
- non-root user 생성 (`--build-arg UID/GID`로 호스트 사용자 uid/gid 맞춤)

### `docker/build.sh`
```bash
docker build --build-arg USERNAME=... --build-arg UID=$(id -u) --build-arg GID=$(id -g) \
  -t dexter:latest -f docker/Dockerfile .
```

### `docker/run.sh`
```bash
docker run --gpus all --shm-size=32g -itd --name=dexter --network=host \
  -v "$(pwd):/workspace" -v "${DATASET_PATH}:/datasets" \
  $NVIDIA_DEVICES "$DOCKER_IMAGE"
```
현재 컨테이너 이름이 `dexter`가 아니라 `docker-kgh`이고, `/datasets` 마운트도
존재하지 않는 것으로 보아 (아래 3-A) **실제로는 이 `build.sh`/`run.sh` 경로를 쓰지
않고, `docker-kgh`라는 기존 컨테이너 안에서 `uv sync`를 직접 실행하는 "native 설치"
방식을 택했다** — 이 경위는 `docs/documents/environment-setup.md`에 명시적으로
기록돼 있다: "No `docker` binary available [inside the container], so this is a
native `uv` install rather than the repo's `docker/Dockerfile` path." 즉 컨테이너
안에 nested docker가 없어서, 컨테이너를 새로 빌드하는 대신 기존 `docker-kgh`
컨테이너 위에 `uv`로 dexter용 Python 환경을 얹은 것.

**시사점**: 새 서버에서도 `docker/Dockerfile`로 이미지를 새로 빌드하기보다, 지금과
같은 방식(컨테이너를 하나 띄우고 그 안에서 native `uv sync`)을 반복하는 편이
검증된 경로다. 단, `TORCH_CUDA_ARCH_LIST`는 반드시 `7.5`로 override해야 한다
(Dockerfile 기본값이 아니라 `docs/documents/environment-setup.md`가 알려주는 값).

### `pyproject.toml` (requirements.txt 없음, uv/pyproject 기반)
핵심 의존성: `torch==2.8.0`, `transformers>=4.53.0,<5`, `mujoco==3.3.2`,
`point-e`(git), 소스빌드 확장(`pointops`, `torch-fpsample`, `chamferdist`,
`pytorch3d`, `csdf`, `pytorch-kinematics`) — 이들은 `[tool.uv] no-build-isolation-package`로
지정돼 torch 설치 후 2단계로 빌드됨. `torch-scatter`는 PyG의 flat 인덱스에서 받음.

### 이미지 생성일 vs Dockerfile 최종 수정일 비교
불가 — `docker inspect`가 없어 실제 이미지 태그/생성일을 못 봄. Dockerfile 자체는
git 저장소의 최초 커밋(2026-06-03)에 포함된 파일이라 파일 자체의 마지막 git 수정
이력은 그 커밋 하나뿐이다(이후 수정 없음). **호스트에서 확인:**
```bash
docker inspect docker-kgh --format '{{.Config.Image}} / Created: {{.Created}}'
docker images --format '{{.Repository}}:{{.Tag}}  {{.CreatedAt}}'
```

---

## 5. 컨테이너 실행 관련

- `docker inspect docker-kgh` (마운트/환경변수/GPU 설정 전체): **호스트에서 실행
  필요**, 컨테이너 안에서는 불가 (위 "조사 방법의 한계" 참고).
- `~/.bashrc`, `~/.bash_aliases`: docker 관련 alias/함수 없음. `.bashrc` 마지막
  두 줄만 dexter/isaacgym 관련:
  ```bash
  export LD_LIBRARY_PATH=/usr/local/lib/python3.8/dist-packages/torch/lib:$LD_LIBRARY_PATH
  . "$HOME/.local/bin/env"   # uv가 설치한 PATH 등록 스크립트
  ```
- 컨테이너 안 `find / -name "*.sh" | xargs grep -l "docker run"`: 컨테이너 내부
  파일시스템 안에서는 dexter 저장소 자체의 `docker/run.sh` 하나만 나옴 (위 4번에
  전문 실음) — 이건 "이 컨테이너를 실제로 어떻게 띄웠는가"의 기록이 아니라 dexter
  repo가 제공하는 *템플릿*이다 (실제로는 안 쓰인 것으로 보임, 위 4번 참고).
- **`/root/.bash_history`에서 찾은 단서**: 호스트 쪽 오퍼레이터가 이 컨테이너를
  대상으로 다음처럼 `docker cp`를 실행한 기록이 남아있다 (컨테이너 안에서 실행된
  명령이 아니라, 컨테이너 *안의 히스토리 파일에 로그가 우연히 섞여 들어간 것으로
  추정* — 셸이 컨테이너 밖 세션과 IPC로 연결돼 있었을 가능성):
  ```
  docker cp 8b8652535196:/tmp/claude-0/.../scratchpad/overlay_A01001.png .
  ```
  `8b8652535196`이 바로 이 컨테이너의 ID(= `docker-kgh`의 실제 컨테이너 ID)임을
  확인했다 (`hostname`, `/etc/hostname`과 일치). 이 컨테이너가 실제로 `docker-kgh`라는
  이름으로 호스트에 떠 있다는 근거는 이걸로 충분해 보인다. 다만 **이 컨테이너를 최초에
  `docker run`한 정확한 커맨드라인은 히스토리에서 못 찾음** — 호스트에서
  `docker inspect docker-kgh`로 재구성해야 함.
- `nvidia-smi` / GPU 매핑: 아래 8번 참고.

---

## 6. 하드코딩된 경로 (⚠️ 새 서버 이전 시 반드시 손볼 부분)

`grep -rn` 결과, dexter 소스 안에 host-specific 절대경로가 다수 있다:

| 파일 | 하드코딩된 경로 | 비고 |
|---|---|---|
| `configs/data/dexgys.yaml:4` | `path: /root/data/dexgys_final` | **학습 설정 기본값** |
| `configs/data/dexgys_partial_obs.yaml:4` | `path: /root/data/dexgys_final` | 〃 |
| `configs/data/dexgys_no_ecot.yaml:3` | `path: /root/data/dexgys_final` | 〃 |
| `configs/data/dexonomy.yaml:3` | `path: /root/data/dexonomy_final` | ⚠️ **현재 컨테이너에 이 경로 없음** (`/root/data`엔 `OakInk`, `dexgys_final`만 있고 `dexonomy_final` 없음 — dexonomy 데이터셋은 아직 안 받은 것으로 보임) |
| `configs/data/dexonomy_no_ecot.yaml:3` | `path: /root/data/dexonomy_final` | 〃 |
| `src/dexter/data/dexgys.py:153` | `data_path="/root/data/dexgys"` (`__main__` 테스트 블록) | 코드 기본 인자, 실제 실행 스크립트는 대부분 `--data-path`로 덮어씀 |
| `src/dexter/data/dexonomy.py:212` | `data_path="/root/data/dexonomy"` (〃) | 〃 |
| `benchmark/dexgys/chamfer.py` (3곳) | `data_path: str = "/root/data/dexgys"` | 함수 기본 인자 |
| `scripts/visualize_prediction.py:489` | `data_path: str = "/root/data/dexgys"` | 〃 |
| `benchmark/dexgys/q1.py` | `/datasets/dexgys/meshes` (docstring 예시 + 기본 인자) | **다른 컨벤션**(`/datasets/` prefix) — `docker/run.sh`가 원래 가정하는 마운트 방식과 일치, 지금 컨테이너엔 `/datasets` 자체가 없음 |
| `checkpoints/dexter_repo/config.yaml:61` | `path: /datasets/dexgys_final` | 동료가 만든 체크포인트에 박제된 **다른 컨테이너의** 마운트 경로. `docs/documents/table-reproduce.md`에 "여기 없는 경로니 `--data-dir /root/data/dexgys_final`로 override 필수, 안 하면 404"라고 명시돼 있음 |
| `outputs/2026-06-23/*/​.hydra/config.yaml` (3개) | `path: /root/data/dexgys_final` | 실제 이 컨테이너에서 돌린 학습 run들의 설정 스냅샷 — 이 경로가 그대로 살아있어야 재현 가능 |

**정리**: 이 저장소는 두 가지 경로 컨벤션이 섞여 있다 — (a) 원래 저자가 가정한
`docker run -v host:/datasets` 방식(`/datasets/...`), (b) 이 컨테이너에서 실제로
쓴 `/root/data/...` 방식(컨테이너 내부 직접 배치, native uv 설치와 짝을 이룸).
**새 서버에서 (b) 방식을 그대로 유지하려면 `/root/data/dexgys_final`,
`/root/data/OakInk`를 정확히 같은 경로로 복원해야 config 수정 없이 그대로 동작한다.**
경로를 바꾸고 싶다면 위 표의 `configs/data/*.yaml` 3개 파일의 `path:` 값만 고치면
된다 (코드 쪽 하드코딩은 대부분 CLI 인자로 덮어쓸 수 있는 기본값이라 급하지 않음).

isaacgym 소스(`/workspace/isaacgym`) 자체에는 host-specific 경로 하드코딩이 없음
(범용 배포 패키지라 예상대로).

---

## 7. 최근 작업 내역

`git log`는 커밋이 2개뿐(`initial commit`, `initial code release`, 2026-06-03)이라
실제 작업 이력은 대부분 **커밋 안 된 워킹트리 변경**(위 1번)과 `docs/`,
`scratch/`에 있다.

### 진행상황 문서 (`docs/progress_report/week01.md`, 2026-06-22~28)
- **1주차 목표**: (1) DextER를 로컬 GPU 환경에 올리고 baseline 체크포인트 검증,
  (2) "negation(회피 지시) steering"이라는 후속 연구가 실제로 풀 가치가 있는
  문제인지 사전 검증.
- **환경 구축·baseline 검증 (06-23~24)**: 이 문서의 원천인
  `docs/documents/environment-setup.md` + `docs/documents/table-reproduce.md`
  작성 시점. `hand_chamfer_loss 1.5642`, `cmap_loss 0.0366`, Isaac Gym 성공률
  **64.6%** (paper 67%)로 baseline 정상 확인.
- **좌표계 정합 확인 (06-25)**: OakBase part 라벨과 DextER contact 좌표가 별도
  변환 없이 동일 프레임임을 확인 (`docs/documents/oakbase-negation-steering.md`).
- **negation 처리 능력 probe (06-25~)**: knife/wineglass는 contact-action 일관성
  좋음, mug는 contact token이 엉뚱한 위치에 찍히는 문제 발견 — 모델 한계인지 평가
  스크립트 버그인지 아직 미해결.
- **데이터셋 전체 재검증 (06-26)**: DexGYS 전체 49,433개 guidance 중 진짜
  part-avoidance negation은 5건(0.01%)뿐 — 연구 동기의 데이터 근거 확보.
- **다음 주 계획**: mug 불일치 원인 규명, SMC steering 실제 구현, 재평가.

### 가장 최근 작업 (파일 mtime 기준, 오늘/어제)
- `scratch/smc/` (2026-07-03 05:32~05:46, **오늘 새벽**): SMC(Sequential Monte
  Carlo) steering 엔진(`smc_engine.py`) + phase0/1 파일럿 실행 결과·리포트
  (`report.md`, `phase1_pilot_summary.json` 등) — week01.md의 "다음 주 계획 2번"에
  해당하는 작업이 실제로 진행 중.
- `scratch/feasibility/` (2026-07-02 13:30~13:49): FRC/leak_rate 등 정량 지표
  샘플링·집계 스크립트와 결과.
- `scratch/screening/` (07-01까지, 지난 대화에서 이미 정리함).

즉 **지금 실제로 진행 중인 작업은 negation-probe → SMC steering 구현 단계**이며,
새 서버로 옮긴 뒤 재현/이어서 진행하려면 `scratch/smc/`, `scratch/feasibility/`,
`docs/` 전체가 반드시 따라가야 한다 (셋 다 git 미추적, 위 1번 참고).

---

## 8. 시스템/환경 추가 정보

### GPU (userspace `nvidia-smi`는 이 세션에서 에러 — 커널 드라이버 정보로 우회 확인)
```
nvidia-smi 실행 결과: "Unable to determine the device handle for GPU0000:18:00.0: Unknown Error"
```
이 세션(exec 컨텍스트)의 권한 제약으로 보임 — 컨테이너에 직접 attach해서 재시도
권장. 대신 `/proc/driver/nvidia/gpus/*/information`으로 GPU 4장 전부 확인됨:

| PCI 위치 | 모델 | GPU UUID |
|---|---|---|
| 0000:18:00.0 | NVIDIA TITAN RTX | GPU-e39b9dde-016d-e613-9e22-5089c6514e07 |
| 0000:5e:00.0 | NVIDIA TITAN RTX | GPU-484f3d06-1626-a91e-df95-dd6e9a67724f |
| 0000:86:00.0 | NVIDIA TITAN RTX | GPU-77536ca4-1972-a837-8fb7-97aede36f072 |
| 0000:d8:00.0 | NVIDIA TITAN RTX | GPU-73afa630-1228-ab5f-b453-c5a6ed4be7f2 |

**커널 드라이버: `535.288.01`** (마운트된 `libnvidia-*.so.535.288.01` 파일들과
`/usr/lib/firmware/nvidia/535.288.01/`로 확인). CPU: **96 코어** (`nproc`, `table-reproduce.md`의
"96-core box" 서술과 일치). `nvidia-container-toolkit` 방식 GPU 패스스루로 보임
(개별 `libnvidia-*.so` 파일들이 `/dev/sda3`에서 read-only bind-mount됨, `nvidia-ctk-hook` tmpfs 존재).

### ⚠️⚠️ 가장 중요한 리스크: 신규 서버 드라이버가 CUDA 12.x에 못 미칠 가능성이 매우 큼

사용자가 알려준 신규 서버(cho2node12) 스펙: **Driver 515.43.04 / CUDA 11.7 / TITAN
RTX 4장**. `515.43.04`는 NVIDIA 공식 호환표에서 **CUDA 11.7의 최소 요구 드라이버
버전 그 자체**다 (우연이 아니라 정확히 그 숫자). 반면 이 컨테이너에서 실제로 도는
두 환경은:

- **`.venv`(메인, dexter 학습/추론)**: `torch==2.8.0`, pip wheel이 `nvidia-cublas-cu12
  12.8.x` 등 **CUDA 12.8** 런타임을 번들. CUDA 12.8은 대략 **드라이버 570대**를
  요구한다 (12.x는 마이너 버전이 올라갈 때마다 최소 드라이버 요구치도 같이 올라감:
  12.0→525.60, 12.1→530.30, 12.4→550.54, 12.8→570대).
- **`.venv-isaacgym`**: `torch 2.4.1`(cu121 계열로 추정) — CUDA 12.1은 최소
  드라이버 **530.30** 요구.

**515.43.04는 이 둘 중 어느 쪽도 만족하지 못한다.** 즉 컨테이너 파일을 그대로
복사해가도, **신규 서버의 NVIDIA 드라이버가 515.43.04로 유지되는 한 `torch.cuda.is_available()`가
false가 되거나 CUDA 초기화 자체가 실패할 가능성이 매우 높다.**

**권장 조치 (우선순위 순):**
1. 이전 전에 cho2node12 쪽에서 **NVIDIA 드라이버를 550대 이상(가능하면 570대)으로
   업그레이드할 수 있는지부터 확인**하는 게 가장 깔끔한 해결책이다. (드라이버는
   보통 하위 호환이라 570 드라이버에서 CUDA 11.7/12.1/12.8 워크로드 전부 문제없이
   돈다.)
2. 드라이버 업그레이드가 정말 불가능하다면, `.venv`의 torch를 CUDA 11.7/11.8
   빌드로 낮춰야 하는데 `torch==2.8.0`엔 그런 빌드가 없다 — torch 자체를 훨씬 옛날
   버전(2.0.x대)으로 내려야 하고, 그러면 `pyproject.toml`이 요구하는
   `transformers>=4.53`이나 `pytorch3d`/`chamferdist` 등 소스빌드 확장들의 호환성이
   줄줄이 깨질 가능성이 크다 — 사실상 스택 전체 재검증이 필요한 큰 작업이라
   권장하지 않음.
3. 이전 직후 가장 먼저 할 일: 새 컨테이너에서
   ```bash
   nvidia-smi   # 드라이버 버전 재확인
   .venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   .venv-isaacgym/bin/python -c "import torch; print(torch.cuda.is_available())"
   ```
   로 즉시 확인 — 실패하면 1번으로 돌아가야 함을 바로 알 수 있다.

### 환경변수 (이 세션의 exec 컨텍스트 — 실제 인터랙티브 셸과 완전히 같다는 보장은 없음, 참고용)
- `CUDA_VERSION=11.7.1` 등 `NV_*` 계열 변수 다수 — 이건 **베이스 이미지가 원래
  `nvidia/cuda:11.7.1-...`였다는 화석**으로 보임 (dexter의 `docker/Dockerfile`은
  `12.8.1` 베이스인데, 이 컨테이너엔 11.7 시절 env가 남아있고 그 위에 CUDA 12.8
  툴킷이 `apt`로 나중에 추가된 상태 — `/usr/local/cuda-11`, `-11.7`, `-12`, `-12.8`
  네 개가 전부 공존). 즉 **이 컨테이너는 dexter의 Dockerfile로 새로 빌드된 게
  아니라, DexGYS용으로 처음 만들어진 CUDA-11.7 기반 이미지 위에 dexter 작업을 위해
  CUDA 12.8 툴킷과 uv 환경을 나중에 얹은 것** — 사용자가 말씀하신 히스토리
  ("docker-kgh는 DexGYS로 처음 세팅 → 지금은 dexter 작업 중")와 정확히 일치한다.
- `nvcc --version` → `release 12.8, V12.8.93` (활성 `nvcc`는 12.8).
- `LD_LIBRARY_PATH` (기본, `.bashrc` 적용 전): 
  `/usr/local/lib/python3.8/dist-packages/torch/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64`
- `TORCH_CUDA_ARCH_LIST=7.5` — 세션 환경에 이미 박혀 있음 (Turing 대응, 위 4번
  Dockerfile 기본값 9.0/8.6/8.0을 override한 값과 일치).

### pip 패키지 (uv 관리, `pip list`가 아니라 `uv pip list`로 확인 — uv venv엔 pip 자체가 기본 미설치)
- `.venv` (Python 3.11.15): **175개 패키지**. 주요: `torch 2.8.0`, `transformers`
  (버전은 위 목록 참고), `chamferdist 1.0.3`, `csdf 0.0.1`(editable,
  `/workspace/dexter/thirdparty/csdf`), `dexter 0.1.0`(editable,
  `/workspace/dexter` 자기 자신), `nvidia-cublas-cu12 12.8.4.1` 외 CUDA 12.8 런타임
  번들 패키지 다수, `mujoco 3.3.2`, `open3d 0.19.0` 등.
- `.venv-isaacgym` (Python 3.8.20): **256개 패키지**. 주요: `isaacgym 1.0rc4`(editable,
  `/workspace/isaacgym/python`), `torch 2.4.1`, `csdf 0.0.1`(editable),
  `pytorch_kinematics 0.3.0`(editable), `numpy 1.24.4`, `open3d 0.19.0`, `trimesh
  4.12.2`, `scipy 1.10.1`, `rich`, `fire`.
- 시스템 Python 3.8 (`/usr/local/lib/python3.8/dist-packages`, 170개 패키지):
  `isaacgym`(editable, 위와 동일 소스 `/workspace/isaacgym/python`을 이중으로
  가리킴), `torch 1.13.1+cu117`, `torchvision 0.14.1+cu117`, `pytorch3d 0.7.2`,
  `pytorch_kinematics 0.3.0`(editable) — **레거시 DexGYS 환경으로 추정, 현재
  dexter 작업엔 안 씀** (README·환경설정 문서 모두 `.venv-isaacgym` 기준으로
  쓰여 있음). 새 서버에선 이 시스템 레벨 환경은 굳이 재현할 필요 없어 보이지만,
  혹시 참고용 스크립트가 시스템 python3.8을 직접 호출하는 경우가 있는지는
  확인 필요.

### `docker images` / `docker ps -a`
컨테이너 안에서는 조회 불가 (위 "조사 방법의 한계" 참고). 호스트에서:
```bash
docker images
docker ps -a
```

---

## 요약: 이전 시 체크리스트

1. **호스트에서 실행** (컨테이너 안에선 불가):
   - `docker inspect docker-kgh` — 실제 마운트/env/GPU 옵션 전체 확보 (특히
     CSDF/Grasp-as-You-Say/PartField가 물려있는 `/dev/sdd1`의 호스트 쪽 실제 경로)
   - `docker images`, `docker ps -a`
2. **컨테이너 밖으로 명시적으로 꺼내야 하는 것** (호스트 마운트 아님, 컨테이너
   전용 overlay에만 존재):
   - `/workspace/dexter` — 특히 `docs/`, `scratch/`, `uv.lock`, `benchmark/dexgys/validator.py`의
     커밋 안 된 변경분은 **git clone으로 안 따라옴**, 파일 자체를 복사해야 함
   - `/workspace/isaacgym` (656M) + `/workspace/IsaacGym_Preview_4_Package.tar.gz`(192M,
     **재다운로드 어려울 수 있으니 원본 그대로 보존**)
   - `/root/data/dexgys_final` + `/root/data/OakInk` (16G, 실제 학습/평가 데이터셋)
   - `checkpoints/dexter_repo/`(1.2G, baseline 체크포인트)는 `/workspace/dexter` 하위라 같이 딸려감
3. **재현이 더 나은 것** (그대로 복사하지 말 것):
   - `.venv`, `.venv-isaacgym` — 컴파일된 `.so`가 Python/torch ABI에 정확히 묶여
     있어 그대로 복사하면 `csdf` 등에서 `undefined symbol` 에러 재발 가능
     (`docs/documents/environment-setup.md`에 이미 겪은 사례 기록됨). 새 서버에서
     `docs/documents/environment-setup.md` 절차대로 `uv sync` 재실행 권장.
4. **가장 먼저 검증할 것**: 신규 서버 드라이버 515.43.04가 CUDA 12.x(torch 2.8.0 /
   torch 2.4.1)를 못 받칠 가능성이 매우 높음 — 드라이버 업그레이드 여부부터 확인.
5. **하드코딩 경로**: `/root/data/dexgys_final`, `/root/data/OakInk` 경로를 그대로
   유지하는 게 `configs/data/*.yaml` 수정 없이 가장 간단. 경로를 바꾸려면 해당
   yaml 3개 파일만 고치면 됨.
6. **Isaac Gym GPU PhysX 패치 재검증**: `benchmark/dexgys/validator.py`의 현재
   패치(GPU PhysX off, CPU PhysX 강제)는 "Turing + driver 535.288.01" 조합에서
   나온 우회책. 신규 서버는 같은 Turing(TITAN RTX)이지만 드라이버가 다르므로
   (515.43.04, 그마저도 위 CUDA 호환성 이슈로 바뀔 수 있음) 그대로 둬도 안전하지만
   (CPU PhysX가 어차피 충분히 빠르다고 `table-reproduce.md`에 측정돼 있음), 여유가
   되면 GPU PhysX가 이번엔 되는지 재테스트해볼 가치는 있음 (필수는 아님).
