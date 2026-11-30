# 성공·실패 시연 라벨이 로봇 팔 모방학습에 미치는 영향

MuJoCo의 `PickPlaceCan`에서 성공·실패 시연을 섞어 학습할 때 에피소드 결과 라벨이 캔 배치 성공률에 어떤 영향을 주는지 비교한다. 정책은 집게 위치·자세, 집게 관절값, 캔의 상대·절대 자세를 입력받아 7차원 제어 명령을 내는 2층 MLP다. 학습과 성공 판정은 CPU로 실행한다. 카메라는 영상 저장에 쓰인다.

## 데이터와 비교 조건

- 공식 Can Paired에는 같은 초기 상태에서 수집한 성공·실패 시연 100쌍이 있다. 공식 설명에 따르면 동일한 조작자가 좋은 시연에서 캔을 목표 칸에 놓고, 나쁜 시연에서 캔을 작업 공간 밖으로 던졌다. [robomimic Can Paired](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html#paired)
- HDF5의 희소 보상과 초기 물리 상태의 수치 일치(허용오차 `1e-12`), 200개 시연의 행동 재생으로 라벨과 쌍을 검증했다. 공식 검증 10쌍을 유지하고, 공식 학습 90쌍에서 10쌍을 시드 42로 옮겨 학습 80쌍과 검증 20쌍을 구성했다. 관측 정규화 통계는 모델별 학습 부분에서 계산했다.
- A는 성공 80개를 사용하며 입력 마지막 칸이 0이다. B는 성공 80개와 실패 80개를 모두 사용하며 마지막 칸이 0이다. C는 B와 동일한 관측, 행동, 미니배치 순서로 학습하며 마지막 칸이 시연 결과에 따라 0 또는 1이다. C의 최종 평가는 항상 1을 입력한다. A·B·C 모두 시드별로 같은 네트워크 형상과 초기화, Adam 6,000 업데이트, 배치 256을 사용한다.
- 별도 평가 상태 50개를 시드 `20261201`로 생성해 고정했다. 학습 시드 0–4와 세 모델에 같은 상태를 적용했다. 각 실행은 최초 성공 또는 최대 400스텝에서 종료한다. 성공은 목표 칸 안에 캔이 있고 집게가 충분히 떨어졌을 때의 환경 판정이다.
- 관련 연구는 오프라인 모방학습의 데이터 및 롤아웃 평가를 다룬 Mandlekar 외의 논문과 혼합 품질 데이터의 조건부 학습을 다룬 π₀.₇의 §IX-E다. π₀.₇은 작업 품질과 속도 등 여러 단서를 사용하는 대규모 정책이며, 여기서는 Can 과제의 성공·실패 이진 라벨 하나로 같은 아이디어를 살펴본다. [Mandlekar 외](https://arxiv.org/abs/2108.03298), [π₀.₇ §IX-E](https://arxiv.org/html/2604.15483v2#S9.SS5)

## 환경과 재실행

실제 사용 환경은 Windows, Python 3.12.16, robosuite 1.5.1, MuJoCo 3.3.7, h5py 3.13.0, NumPy 1.26.4, scikit-learn 1.6.1, Matplotlib 3.10.1이다. 프로젝트의 `.venv`에는 아래 실험에 필요한 패키지가 들어 있다. 별도 환경에서 재실행하는 경우 Python 3.12에 다음 패키지를 설치한다.

```powershell
python -m venv .venv
& .venv/Scripts/python.exe -m pip install robosuite==1.5.1 mujoco==3.3.7 h5py==3.13.0 numpy==1.26.4 scikit-learn==1.6.1 threadpoolctl==3.8.0 numba==0.68.1 scipy==1.17.1 matplotlib==3.10.1 imageio==2.37.0 imageio-ffmpeg==0.6.0 pillow==13.0.0 glfw==2.11.0 opencv-python==4.11.0.86 mink==1.1.0
```

공식 [Can Paired 저차원 HDF5](https://huggingface.co/datasets/amandlek/robomimic/resolve/main/v1.5/can/paired/low_dim_v15.hdf5?download=true)를 루트의 `can_low_dim_v15.hdf5`에 둔다. SHA-256은 `5ad06c3591d929eadddc8a7511200a08a58686bfbb22691e966398f0fa005d66`이다. Windows에서는 로더가 robosuite 메시와 MuJoCo DLL을 ASCII 경로의 임시 캐시에 준비한다. 임시 경로 이름에 한글이 있으면 쓰기 가능한 ASCII 경로로 `TEMP`와 `TMP`를 지정한다.

```powershell
$py = '.venv/Scripts/python.exe'
& $py validate_can_paired.py --all --video-dir can_replays
& $py split_can_paired.py
& $py train_can_bc.py --model A --seed 0 --output can_pilot/A_seed0.npz
& $py evaluate_can_bc.py --checkpoint can_pilot/A_seed0.npz --states can_pilot/initial_states.npz --output can_pilot/A_seed0_rollouts.csv --video can_pilot/A_seed0_representative.mp4
& $py prepare_can_experiment.py
& $py run_can_experiment.py --workers 6
& $py summarize_can_experiment.py
& $py compare_can_bc.py --directory can_main --seed 0 --videos
& $py compare_can_bc.py --directory can_main --seed 0 --video-state new_20261201_006
```

C의 체크포인트를 그대로 둔 상태에서 입력 라벨만 0으로 바꾸는 추가 실험도 동일한 시작 상태로 실행한다.

```powershell
& $py run_can_experiment.py --label-zero --workers 3
& $py summarize_can_experiment.py --include-label-zero
```

## 결과 파일

- [본실험 설정](can_main/protocol.json)에 데이터, 학습·검증 분할 및 초기 상태 파일의 해시와 시드를 기록했다. 다른 컴퓨터에서 같은 50개 초기 상태로 재평가하려면 저장된 `can_main/initial_states.npz`와 `can_main/protocol.json`을 함께 사용한다.
- [전체 실행 CSV](can_main/rollouts.csv), [B·C 짝비교 CSV](can_main/BC_paired.csv), [시드별 요약](can_main/by_seed.csv), [성공률 그래프](can_main/success_rates.png)에 주 평가 결과를 담았다.
- [단계별 진단](can_main/rollout_diagnostics.csv)은 집게 양쪽 접촉, 접촉을 유지하며 처음 높이 5cm 상승, 목표 칸 내부 최초 진입 스텝을 기록한다. 5cm는 진단을 위한 기준으로 환경 성공 판정에는 쓰이지 않는다.
- [상세 집계](can_main/summary.json)에 모델별 성공, 실패 단계, 시드별 학습·평가 시간을 기록했다. [C 라벨 변경 CSV](can_main/C_label_probe.csv)는 같은 모델의 입력 0과 1을 비교한다.
- 각 결과 유형에서 시드 0의 첫 번째 시작 상태를 영상으로 골랐다. 영상으로 재실행했을 때 성공 판정과 종료 스텝이 CSV와 일치하는지 확인한다.
- [한국어 결과 분석](can_main/report_ko.md)에 수치의 의미, 영상에서 확인한 사례, 결론을 적용할 수 있는 범위를 정리했다.
