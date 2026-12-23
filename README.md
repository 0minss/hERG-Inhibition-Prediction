# 분자 구조 기반 hERG 저해율 예측

## 1. 연구 배경과 목적

신약 후보를 선별할 때는 약효와 함께 심장 안전성을 검토한다. 심장 박동 조절에 관여하는 hERG 채널을 약물이 얼마나 억제하는지는 이 과정에서 살펴보는 지표다. 이 프로젝트는 분자 구조에서 추출한 특징으로 **1 μM 농도에서 측정한 hERG 저해율**을 추정하는 회귀 문제를 다룬다.

분자의 물리화학적 성질을 요약한 수치와 특정 부분 구조의 존재 여부는 서로 다른 정보를 담는다. 여기에 SMILES 문자열에서 학습한 표현을 더하면 어떤 조합이 처음 보는 화합물에서도 오차를 줄일 수 있을까? 이 질문을 검토하기 위해 특징 묶음별 모델을 따로 학습하고, 동일한 검증 분할에서 얻은 예측을 결합했다.

[2026 제3회 MixUp AI Hackathon Track 2](https://dacon.io/competitions/official/236720/overview/description) · [프로젝트 기록 및 리더보드 화면](https://youngmin-data-portfolio.dataenginerring22.chatgpt.site/projects/herg-ai) · [실험 설정](config/config.yaml)

## 2. 데이터와 분자 표현

화합물 한 개가 하나의 관측 단위다. 대회에서 제공한 특징 테이블을 사용했으며, 정답 열인 `hERG_inhibition`과 식별자 `id`는 모델 입력에서 제외했다. ChemBERTa는 제공된 임베딩을 사용했다.

| 입력 | 분자에서 읽는 정보 | 실험에서의 역할 |
|---|---|---|
| SMILES 메타 특징 | 문자열 길이와 구성 | 간단한 구조 요약의 예측력 확인 |
| RDKit descriptor | 물리화학적 성질과 원자 간 연결 관계 | 전체 descriptor와 개별 특징군 비교 |
| Morgan fingerprint | 원자 주변 부분 구조의 존재 여부 | 국소적인 구조 차이 반영 |
| ChemBERTa 임베딩 | SMILES 문맥에서 학습한 벡터 | 수치형 descriptor와 다른 표현 제공 |
| 통합 특징 | 대회 제공 특징의 결합 | 개별 입력을 나눠 학습한 경우와 비교 |

RDKit 특징을 물리화학, 위상, 분자 조각, 표면적, E-State, 자기상관, 조각 제외 특징으로 다시 나눴다. 기본 설정에는 위 5개 입력과 이 7개를 합쳐 **12개 특징 조합**이 있다.

## 3. 실험 설계

```mermaid
flowchart TD
    A[화합물별 특징 테이블] --> B[저해율 분포를 맞춘 5겹 분할]
    B --> C[특징 조합별 부스팅 회귀]
    C --> D[검증 폴드 예측 행렬]
    D --> E[MAE 기반 가중 평균]
    D --> F[모델 간 예측 관계 학습]
    A --> G[전체 학습 자료로 재학습]
    E --> H[최종 예측 결합]
    F --> H
    G --> H
    H --> I[화합물별 저해율]
```

### 3.1 같은 분할에서 특징 조합 비교

저해율을 구간으로 나누고 각 구간의 비율이 폴드마다 비슷하도록 5겹 교차검증을 구성했다. 평가지표는 실제 저해율과 예측값 차이의 절댓값을 평균한 **MAE**다. 전체 평균과 함께 저해율 구간별 오차를 살펴보면 특정 구간에서 오차가 커지는지 확인할 수 있다.

### 3.2 모델 예측을 결합하는 방법

XGBoost와 LightGBM 계열의 회귀 모델을 학습한다. 각 화합물에는 해당 화합물을 학습에서 제외한 모델의 예측값을 기록한다. 이렇게 구성한 검증 예측(OOF) 행렬을 두 방식으로 활용한다.

1. **가중 평균** — MAE가 작아지도록 모델별 가중치를 구하고, 특정 모델에 가중치가 지나치게 몰리지 않게 조정한다.
2. **스태킹** — Ridge, HistGradientBoosting, ExtraTrees로 예측값 간 관계를 학습한다. 모델별 예측이 서로 엇갈리는 경우도 반영할 수 있다.

추론 단계에서는 검증 중 선택한 반복 횟수를 바탕으로 전체 학습 자료에 다시 적합한 모델도 결합한다. [세부 설정과 검증 시 유의점](docs/experiments.md)

## 4. 결과와 해석

| 대회 평가 | 팀 순위 |
|---|---:|
| Public 리더보드 | **3위** |
| 최종 Private 리더보드 | **4위** |

순위는 [개인 포트폴리오의 팀 성과 기록](https://youngmin-data-portfolio.dataenginerring22.chatgpt.site/projects/herg-ai)을 기준으로 기재했다. 특징 조합별 MAE와 최종 제출 파일의 대응이 확인되지 않아, 특정 특징을 추가해 몇 점 개선됐는지는 제시하지 않았다.

목표값의 분포를 맞춘 교차검증에서는 구조가 유사한 화합물이 서로 다른 폴드에 들어갈 수 있다. 새로운 골격을 가진 후보에 대한 일반화 성능은 분자 골격 단위로 분리한 검증에서 따로 확인해야 한다. 또한 모델 출력은 특정 농도에서의 채널 저해율이므로 환자의 부정맥 발생 확률로 해석할 수 없다.

## 5. 담당 역할

분자 특징 조합별 비교 실험과 검증 분할을 설계하고, MAE를 기준으로 모델 성능과 과적합 가능성을 점검했다. 학습 시 선택한 특징과 모델을 추론에서도 사용할 수 있도록 학습·추론 파이프라인 구성에 참여했다.

## 6. 실행 방법

[환경 및 입력 파일 구성](docs/run.md) · [특징 처리](src/dataset.py) · [교차검증](src/validation.py) · [부스팅 모델](src/gbdt.py) · [학습](train.py) · [추론](inference.py)

**대회 데이터 없이 검사하기** — Python 3.11 환경에서 가상 행으로 정답 열 제외, 상수·결측 열 제거, 희소 비트 처리, 출력 순서 및 유효성을 검사한다.

```bash
python -m pip install "numpy>=1.26,<3" "pandas>=2.2,<3"
python -m unittest -v test_pipeline
```

**대회 데이터로 학습하기** — 아래 경로를 정식으로 확보한 데이터 폴더로 변경한다.

```bash
python -m pip install -r env/requirements.txt
python train.py --config config/config.yaml --data-root /path/to/data
python inference.py --config config/config.yaml --model model/ensemble.joblib --data-root /path/to/data --output submission.csv
```

## 7. 코드 출처

[팀 원본 저장소의 기준 버전](https://github.com/dlalsgudcjswo-1/herg-simple-scaffold-gbdt-8-85186/tree/851d9db66d757658e2989d1abb62b99c12ea2580)에서 학습·추론 스크립트와 핵심 모듈, 설정을 선별했다. 팀 공동 구현이며 이 저장소에는 설명 문서와 테스트를 추가하고 설치 목록을 보완했다. 대회 데이터, 학습 가중치 및 제출 파일은 포함하지 않는다.
