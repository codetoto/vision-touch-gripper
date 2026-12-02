# Vision Touch Gripper Lab

시각 기반 촉각 물성 예측의 불확실성을 반영한 그리퍼 제어를 탐구하는 한국어 Streamlit 앱입니다.

## 실행

Python 3.11 이상 환경에서:

```sh
pip install -r requirements.txt
streamlit run streamlit_app.py
```

예시 입력과 제어 시뮬레이션은 가중치 없이 실행됩니다. 사이드바에서 조건을 조정하고 **예측과 계획 저장** 후 시뮬레이션을 실행합니다. 저장한 계획은 입력을 바꿔도 유지됩니다. JSON과 CSV로 내려받을 수 있습니다.

## 실제 이미지 추론

```sh
pip install -r requirements-inference.txt
```

기존 `com/img2T/runs_multi_pretrained/regression__fcn_resnet50/checkpoints/best_epoch012_val0.6905.pt`를 `checkpoints/`에 배치합니다. 또는 `GRIPPER_CHECKPOINT` 환경 변수로 서버의 경로를 지정합니다. 기존 RoboGrip 폴더에 있는 같은 파일도 사용할 수 있습니다. 약 133 MB의 가중치는 Git에 넣지 않았습니다. 이미지 추론은 `models.py`에서 `weights_only=True`로 읽고 구조를 엄격히 검사합니다.

이미지를 올리거나 촬영하고, 관심 영역을 정한 뒤 **이미지 분석**을 누릅니다. 출력은 z-score이며 N이나 마찰계수가 아닙니다. 밝기 섭동의 표준편차는 보정 전 민감도 지표입니다. 자세한 가정은 [RESEARCH.md](RESEARCH.md)를 참고하세요.

## Streamlit Community Cloud

저장소를 선택하고 entrypoint를 `streamlit_app.py`로 설정합니다. 기본 requirements로 예시 모드가 실행됩니다. 실제 추론 배포에는 torch/torchvision 설치와 서버에 가중치를 제공하는 별도 구성이 필요합니다. 비밀 접근 토큰은 코드에 넣지 마세요. 이 저장소 업로드만으로 웹 앱이 자동 배포되지는 않습니다.

## 실제 장치와의 관계

이 앱은 실제 모터를 구동하지 않습니다. 기존 로컬 RoboGrip은 각도 제어 장치입니다. 힘 센서와 각도-힘 보정이 없는 상태에서 뉴턴 단위 힘 제어가 가능하다고 표시하지 않습니다. 시뮬레이션 계획의 `hardware_command`는 항상 false입니다. 실제 장치 연동은 측정과 보정 이후 별도 로컬 제어기로 구현해야 합니다.

## 검증

```sh
python -m unittest discover -s tests -v
```

코어 제어 테스트는 numpy만으로 실행됩니다. Streamlit이 설치된 환경에서는 앱 초기 실행과 저장/시뮬레이션 흐름도 검사합니다.

원 논문과 코드의 성능, 이번 앱의 시뮬레이션, 실물 측정 결과를 구분합니다. 원본 논문 PDF, 개인정보, 대용량 데이터셋은 저장소에 포함하지 않았습니다.
