# 박스 편집기 (box_editor.py, box_editor_web.py)

Magnify crop의 목표 박스를 직접 고치는 GUI입니다. MolmoPoint가 찍은 박스에서 시작하며, 수정본은 별도 파일에 저장되어 MolmoPoint 결과는 그대로 남습니다.

편집기는 두 가지이고 같은 파일을 읽고 씁니다.

| 파일 | 언제 쓰나 |
|---|---|
| `box_editor_web.py` | VSCode Remote-SSH로 접속해 **내 컴퓨터 브라우저**에서 편집할 때 |
| `box_editor.py` | 데이터가 있는 PC의 **모니터 앞**에서 편집할 때 |

## 브라우저 버전 (Remote-SSH)

VSCode Remote-SSH 터미널에서 실행합니다. `DISPLAY`나 XQuartz가 필요 없습니다.

```bash
conda activate qdepth
cd /home/kist/Closer-VLA
python scripts/data/box_editor_web.py --suite libero_90
```

1. VSCode가 포트를 자동으로 연결합니다. 알림의 **Open in Browser**를 누르거나 브라우저에서 `http://localhost:8765`를 엽니다.
2. 안 열리면 VSCode의 **PORTS** 탭 → **Forward a Port** → `8765`. 다른 로컬 포트가 배정됐으면 그 주소로 엽니다.
3. 끝나면 터미널에서 `Ctrl+C`로 종료합니다.

옵션은 아래 표와 같습니다. 단, `--start`는 없고 `--port`(기본 `8765`)가 있습니다. 화면과 단축키도 거의 같으며 다른 점은 다음과 같습니다.

- **크기 조절:** 휠(트랙패드 스크롤) 외에 `+` / `-` 키도 됩니다.
- **박스 없음:** 맥의 `delete`(Backspace) 키도 됩니다.
- **한글 입력 상태**에서도 단축키가 됩니다.
- **Enter를 누르고 있으면** 프레임을 차례로 확정하며 넘어갑니다. 다음 이미지가 화면에 뜬 뒤에 확정하고, 마지막 프레임에서 멈춥니다. 키 반복 속도만큼 빠르게(초당 수십 장) 넘어가니 박스를 이미 확인한 구간에서만 쓰세요.
- **`A`(작업에 복사):** 같은 작업에 확정된 프레임이 있으면 덮어쓸지 묻습니다. 확인하면 확정된 것까지 덮어쓰고(상태는 `copied`가 됨), 이전 내용을 같은 폴더의 `manual_points.<시각>.bak.json`에 백업합니다.
- **`[점 없음]`인 목표**는 박스를 옮기거나 박스 없음으로 바꾸기 전까지 저장되지 않습니다.
- **종료 키(`q`)가 없습니다.** 탭을 닫으면 됩니다. 확정하지 않은 수정이 있으면 브라우저가 확인을 요청합니다.
- **저장에 실패하면** 빨간 메시지가 나오고 수정이 창에 남습니다. 연결이나 서버를 복구한 뒤 다시 Enter를 누르세요.

서버는 `localhost`에서만 열리므로 다른 컴퓨터에서 직접 접속할 수 없습니다. 인증은 없으니 포트를 외부에 공개하지 마세요.

## 모니터 앞에서 실행 (box_editor.py)

화면이 있는 컴퓨터에서, 저장소 루트(`Closer-VLA/`)에서 실행합니다.

```bash
conda activate qdepth
cd /home/kist/Closer-VLA

# 학습 데이터
python scripts/data/box_editor.py --suite libero_90
python scripts/data/box_editor.py --suite libero_90 --filter cabinet     # 지시문에 cabinet이 들어간 것만
python scripts/data/box_editor.py --suite libero_90 --per_instruction    # 지시문마다 1장씩

# 평가 데이터
python scripts/data/box_editor.py --eval --suite libero_10
```

SSH 터미널에서 `no display name and no $DISPLAY` 오류가 나면 브라우저 버전을 쓰세요. 그 PC의 모니터에 띄우려면 먼저 아래를 실행합니다.

```bash
export DISPLAY=:0 XAUTHORITY=/run/user/$(id -u)/gdm/Xauthority
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--suite` | `libero_90` | 학습: `libero_90`, `libero_goal`, `libero_object`, `libero_spatial`, `libero_10`. 평가: `libero_90`을 뺀 4개 |
| `--eval` | 꺼짐 | 학습 대신 평가 박스를 편집. `--suite`를 함께 지정해야 함 |
| `--filter` | 없음 | 지시문에 이 문구가 들어간 프레임만 표시 (대소문자 무시) |
| `--per_instruction` | 꺼짐 | 지시문마다 1장만 표시. Enter를 누르면 같은 지시문의 미확정 에피소드에도 복사 |
| `--start` | `0` | 시작할 프레임 번호 (0부터) |
| `--annot_dir` | `/home/kist/vla_data/annot` | 학습 프레임과 MolmoPoint 점이 있는 폴더 |
| `--eval_dir` | `/home/kist/vla_data/eval_frames` | 평가 프레임 폴더 |
| `--eval_targets` | `config/target_bbox/eval_molmo.json` | 평가용 MolmoPoint 박스 |

## 화면

- **왼쪽:** 작업 목록. 작업(지시문)을 펼치면 에피소드가 나오고, 클릭하면 그 프레임으로 이동합니다 (아래 "작업 목록" 참고).
- **가운데:** 프레임과 박스. 노란 점선은 모델이 실제로 잘라 보는 창(박스의 1.5배)입니다.
- **오른쪽:** 모델이 보게 될 crop 미리보기, 지시문, 목표 목록, 상태.
- **아래:** 현재 번호, 확정·복사한 개수, 저장 파일 경로.
- 박스 색은 첫 번째 목표가 빨강, 두 번째가 파랑, 세 번째가 초록입니다.
- MolmoPoint 점이 없는 목표는 `[no point]`로 표시되고, 박스가 가운데에 점선으로 나타납니다.

### 작업 목록

| 색 | 표시 | 의미 |
|---|---|---|
| 초록 | ● | 저장됨. 자동 복사된 것은 `(copied)`가 붙음 |
| 주황 | ◐ | 저장 안 됨. 열어봤거나 수정했지만 확정하지 않음. 수정 중이면 `(edited)`가 붙음 |
| 회색 | ○ | 안 열어봄 |

- 목록 위에 색별 프레임 수가 나옵니다.
- 작업 줄의 `[저장/전체]`는 에피소드 수입니다. 전부 저장되면 초록, 하나도 열거나 저장하지 않았으면 회색, 그 사이는 주황입니다.
- 작업 줄을 클릭하면 저장되지 않은 첫 프레임으로 이동합니다. 모두 저장됐으면 첫 프레임으로 갑니다.
- `--per_instruction`에서는 작업 줄만 나옵니다.
- 저장된 프레임을 다시 수정하면 확정할 때까지 주황이 됩니다.
- 열어본 기록은 `manual_points.json`과 같은 폴더의 `opened_frames.json`에 남아 다음 실행에도 유지됩니다. 지우면 열어본 표시만 초기화됩니다.

## 단축키

| 키 | 동작 |
|---|---|
| ← / → | 이전 / 다음 프레임 |
| 마우스 클릭·드래그 | 박스 중심을 그 위치로 이동 (다른 목표의 박스 안을 클릭하면 그 목표를 선택) |
| 휠 | 박스 크기 조절 |
| Enter | 확정·저장 후 다음 프레임으로 |
| Tab | 다음 목표 선택 |
| Delete | 현재 목표를 박스 없음으로 전환 (다시 누르면 복구) |
| r | MolmoPoint 박스로 되돌리기 (Enter로 확정해야 저장됨) |
| a | 같은 지시문의 미확정 에피소드에 현재 박스를 복사·저장 |
| n | 다음 미확정 프레임으로 이동 |
| q / Esc | 종료 |

## 저장

| 구분 | 파일 |
|---|---|
| 학습 | `/home/kist/vla_data/annot/<suite>/manual_points.json` |
| 평가 | `/home/kist/vla_data/eval_frames/manual_points.json` (모든 suite 공용) |

상태는 `confirmed`(Enter로 확정)와 `copied`(복사됨) 두 가지이며, `confirmed`는 복사로 덮어쓰지 않습니다 (브라우저 버전에서 덮어쓰기를 선택한 경우 제외).

## 주의

- **확정하지 않은 수정은 종료하면 사라집니다.** 프레임을 이동하는 동안은 메모리에 남아 있습니다.
- **같은 파일을 편집하는 창을 두 개 띄우지 마세요.** 저장할 때 파일 전체를 다시 쓰므로 다른 창의 수정이 사라집니다. 브라우저 버전은 저장할 때 파일을 다시 읽어 합치지만, `box_editor.py`와 동시에 쓰면 마찬가지로 사라질 수 있습니다. 평가는 suite가 달라도 파일이 같습니다.
- **`box_editor.py`에서는 `[no point]`인 프레임에서 그냥 Enter를 누르면 이미지 한가운데가 목표로 저장됩니다.** 박스를 옮기거나 Delete를 누른 뒤 확정하세요.
- **목표가 여러 개일 때 하나라도 박스 없음이면** 그 에피소드 전체가 crop off로 처리됩니다.
- **`a`는 현재 프레임 자체를 저장하지 않습니다.** 현재 프레임은 Enter로 따로 확정하세요.
- **물체 위치는 에피소드마다 다를 수 있습니다.** 캐비닛이나 스토브 같은 고정된 물체는 복사해도 대체로 괜찮지만, 바구니처럼 위치가 바뀌는 물체는 하나씩 확인하세요.

## 라벨에 반영

편집만으로는 학습·평가에 쓰는 json이 바뀌지 않습니다. 편집이 끝나면 아래를 실행합니다.

```bash
# 학습: suite마다 실행
SUITE=libero_90
python scripts/data/annotate_molmo_targets.py labels \
  --out_dir /home/kist/vla_data/annot/$SUITE \
  --camera_mats /home/kist/vla_data/annot/camera_mats.json \
  --out_path config/target_bbox/${SUITE}_molmo.json

# 평가: eval_molmo.json은 그대로 두고 새 파일을 생성
python scripts/data/precompute_eval_targets.py merge \
  --out_dir /home/kist/vla_data/eval_frames \
  --out_path config/target_bbox/eval_manual.json
```

- 학습 명령은 기존 `<suite>_molmo.json`을 덮어씁니다. `--no_manual`을 붙이면 수정본 없이 MolmoPoint 점만으로 만듭니다.
- 학습 라벨의 `source`에는 박스의 출처(`molmo`, `manual_confirmed`, `manual_copied`)가 기록됩니다. 평가 파일은 수정한 에피소드에만 기록됩니다.
- 수정한 평가 박스를 쓰려면 `eval_libero.py`에 `--args.target-points-path config/target_bbox/eval_manual.json`을 지정합니다.
- 손으로 고친 평가 박스의 결과는 사람이 목표 위치를 알려준 상한선입니다. MolmoPoint 자동 파이프라인의 결과와 따로 보고하세요.
