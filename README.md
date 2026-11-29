# Titanic 생존 예측 · 특성 공학 실험

Titanic 공개 자료로 결측치 대체, 범주 인코딩, 스케일링, 파생 변수, 변수 선택의 영향을 비교한다. Logistic Regression과 Random Forest를 같은 데이터 분할에서 학습한다.

## 실행

Python 3.11 이상이 필요하다. 실제 실험은 Python 3.14와 `requirements.txt`에 고정된 버전으로 실행했다.

```bash
python -m pip install -r requirements.txt
python analysis.py
```

첫 실행에서 [seaborn-data의 Titanic CSV](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)를 다운로드한다. 다운로드가 제한된 곳에서는 해당 파일을 직접 받아 다음과 같이 지정한다.

```bash
python analysis.py --data /path/to/titanic.csv --output results
```

원본의 Git blob SHA-1은 `5ca531f5d70ce01e61bd7cf8b9f02b016dad4cd0`이다. CSV는 891행 × 15열이며 생존 여부가 타겟이다. 원본 줄바꿈과 인코딩을 유지해야 해시가 일치한다.

## 실험 구성

| 실험 | 수치 결측 | 범주 인코딩 | 수치 스케일링 | 선택 |
| --- | --- | --- | --- | --- |
| Base | 없음 | 없음 | 없음 | 없음 |
| Exp-1 | 평균 | One-Hot | Standard | 없음 |
| Exp-2 | 중앙값 | 정수 레이블 | MinMax | ANOVA 상위 6열 |
| Exp-3 | 최빈값 | One-Hot | Robust | ANOVA 상위 6열 |

Base는 결측 없는 원본 수치 열 4개를 사용해 평가 행을 고정한다. Exp-1~3은 범주 결측을 최빈값으로 대체하고, 가족 인원수와 1인당 추정 요금을 추가한다. `alive`는 타겟의 문자 복제본이므로 제외한다. 추가 실험 8개는 Exp-1 기준으로 설정 하나만 변경한다.

시드 42로 계층 분할한 뒤 학습 713건에서 5-fold 교차검증을 수행하고 테스트 178건에서 Accuracy, Precision, Recall, F1, ROC-AUC를 계산한다. 예측 임계값은 0.5이고 양성 클래스는 생존이다. 별도 매개변수 격자 탐색도 동일한 교차검증 분할로 수행한다. Pipeline, 두 분류기, 격자 탐색은 NumPy/pandas로 구현했다.

## 코드와 결과

- `analysis.py`는 데이터 로드, EDA, Pipeline, 변수 선택, 교차검증, 평가를 수행한다.
- `models.py`는 L2 로지스틱 회귀와 부트스트랩·Gini 기반 랜덤 포레스트를 구현한다.
- `results/metrics.csv`는 12가지 고정 조합 × 2개 모델의 지표를 담는다.
- `results/results.json`은 폴드별 AUC, 선택된 열, EDA 수치, 격자 탐색 결과를 담는다.
- `results/eda.png`와 `results/selection.png`는 실행 시 생성된다.

참고 데이터는 [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data)과 [seaborn-data Titanic](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)이다. 본 실험에서는 후자의 CSV를 사용했다.
