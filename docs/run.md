# 학습 환경과 입력 파일

[README](../README.md) · [설치 목록](../env/requirements.txt)

새 Python 가상환경에서 저장소 루트를 작업 폴더로 사용한다. 원본의 난수 초기화 모듈이 torch를 직접 불러오므로 설치 목록에 PyTorch를 추가했다. 전체 학습은 대회 데이터 접근 권한이 필요하다.

| 데이터 루트 기준 | 파일 |
|---|---|
| train/ | train.csv, train_all_feature.csv, train_rdkit_descriptor.csv, train_rdkit_fingerprint.csv, train_chemberta_feature.csv |
| test/ | test.csv, test_all_feature.csv, test_rdkit_descriptor.csv, test_rdkit_fingerprint.csv, test_chemberta_feature.csv |
| 루트 | sample_submission.csv |

전체 학습 전에 소규모 실행으로 입력을 확인한다.

```bash
python train.py --config config/config.yaml --data-root /path/to/data --smoke
```

기본 소규모 설정은 학습 512행과 2개 폴드를 사용한다. 이때 생성된 모델을 최종 추론 자료로 사용하지 않는다. README의 전체 학습 명령을 실행한 뒤 생성된 모델로 추론한다.

| 파일 | 확인 사항 |
|---|---|
| model/ensemble.joblib | 직접 학습한 신뢰할 수 있는 모델만 로드 |
| outputs/train_metrics.json | 폴드별 오차와 가중치 확인 |
| submission.csv | sample_submission.csv와 ID 순서, 행 수, 열 이름 비교 및 결측 확인 |
