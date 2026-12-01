# 실험 재실행

[프로젝트 개요](../README.md)

Windows PowerShell에서 저장소 루트로 이동한 뒤 실행한다. 본실험은 Python 3.12.16, robosuite 1.5.1, MuJoCo 3.3.7, scikit-learn 1.6.1로 실행했다. 학습과 수치 평가는 CPU를 사용한다.

## 환경과 데이터 준비

```powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install -r requirements.txt
```

[공식 Can Paired 저차원 HDF5](https://huggingface.co/datasets/amandlek/robomimic/resolve/main/v1.5/can/paired/low_dim_v15.hdf5?download=true)를 내려받아 저장소 루트에 `can_low_dim_v15.hdf5`로 둔다.

```powershell
Get-FileHash -Algorithm SHA256 can_low_dim_v15.hdf5
```

기대 SHA-256은 `5ad06c3591d929eadddc8a7511200a08a58686bfbb22691e966398f0fa005d66`이다. Windows에서 MuJoCo 메시 경로 오류가 나거나 임시 경로에 한글이 있으면, 쓰기 가능한 ASCII 경로로 `TEMP`와 `TMP`를 지정한다. robosuite 메시와 MuJoCo DLL은 로더가 그 경로의 임시 캐시에 준비한다.

## 저장된 모델 하나 확인

저장소에 포함된 C의 시드 0 체크포인트를 본실험과 같은 50개 시작 상태에서 평가한다.

```powershell
& $py evaluate_can_bc.py --checkpoint can_main/C_seed0.npz --states can_main/initial_states.npz --count 50 --max-steps 400 --evaluation-seed 20261201 --output can_check/C_seed0_rollouts.csv
```

기록된 참조 결과는 **26/50회 성공**이다. [원본 평가 CSV](../can_main/C_seed0_rollouts.csv)

## 데이터 검증과 본실험 재실행

아래 명령은 시연 200개를 재생하고 분할을 다시 만든 뒤, 저장된 본실험과 같은 분할·시작 상태로 모델 15개를 학습하고 평가한다. 결과는 `can_reproduced/`에 저장된다.

```powershell
New-Item -ItemType Directory -Path can_reproduced -Force | Out-Null
& $py validate_can_paired.py --all --report can_reproduced/can_validation.json --video-dir can_reproduced/can_replays
& $py split_can_paired.py --validation can_reproduced/can_validation.json --output can_reproduced/can_split.json
Get-FileHash -Algorithm SHA256 can_split.json, can_reproduced/can_split.json
Copy-Item can_main/protocol.json, can_main/initial_states.npz -Destination can_reproduced
& $py run_can_experiment.py --directory can_reproduced --workers 6
& $py summarize_can_experiment.py --directory can_reproduced
```

분할 스크립트는 공식 검증 10쌍에 학습 쪽 10쌍을 시드 `42`로 추가해 80/20 분할을 만든다. 두 분할 파일의 SHA-256이 일치하는지 확인한다. 학습은 저장소 루트의 `can_split.json`을 쓰며, 실행 전에 데이터·분할·시작 상태 파일의 해시를 [실험 설정](../can_main/protocol.json)과 대조한다.

### 비교 영상과 라벨 변경 실험

```powershell
& $py compare_can_bc.py --directory can_reproduced --seed 0 --videos
& $py compare_can_bc.py --directory can_reproduced --seed 0 --video-state new_20261201_006
& $py run_can_experiment.py --directory can_reproduced --label-zero --workers 3
& $py summarize_can_experiment.py --directory can_reproduced --include-label-zero
```

비교 영상은 시드 0에서 결과 유형별 첫 시작 상태를 선택해 만든다. 재실행의 성공 판정과 종료 스텝을 CSV와 대조한다. 라벨 변경 실험은 학습된 C 체크포인트를 그대로 사용하고 평가 입력만 `0`으로 바꾼다.

### 시작 상태와 파일럿

기존 실험과 같은 50개 시작 상태를 쓰려면 저장된 [초기 상태 파일](../can_main/initial_states.npz)과 [설정](../can_main/protocol.json)을 함께 사용한다. `prepare_can_experiment.py`는 기본값으로 [파일럿의 10개 시작 상태](../can_pilot/initial_states.npz)를 읽고, 본실험용 상태가 파일럿이나 원본 시연의 캔 시작 위치와 겹치는지 확인한다.

파일럿 A를 처음부터 학습하고 10개 시작 상태에서 평가하는 명령이다.

```powershell
& $py train_can_bc.py --model A --seed 0 --output can_check/A_seed0.npz
& $py evaluate_can_bc.py --checkpoint can_check/A_seed0.npz --states can_pilot/initial_states.npz --output can_check/A_seed0_rollouts.csv --video can_check/A_seed0_representative.mp4
```

기록된 참조 결과는 **7/10회 성공**이다. [파일럿 A 평가 CSV](../can_pilot/A_seed0_rollouts.csv)
