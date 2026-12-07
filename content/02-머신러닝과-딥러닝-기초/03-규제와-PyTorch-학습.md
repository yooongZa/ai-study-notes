---
title: "03. 규제와 PyTorch 학습"
---

[[02-머신러닝과-딥러닝-기초/02-모델-평가와-회귀|← 이전 문서]] · [[02-머신러닝과-딥러닝-기초/index|02 단원 목차]] · [전체 목차](https://yooongza.github.io/ai-study-notes/) · [[02-머신러닝과-딥러닝-기초/04-딥러닝-레이어와-CNN|다음 문서 →]]

## 전체 흐름부터 이해하기

신경망에서는 여러 레이어의 가중치를 동시에 학습한다. 학습 데이터의 오차를 줄이는 것과 새로운 데이터에서도 잘 예측하는 것은 구분해서 관리해야 한다. 먼저 L1과 L2 규제로 모델의 가중치를 제어하는 방법을 이해한다. 이어 PyTorch에서 텐서의 형태를 확인하고, 순전파·손실·역전파·옵티마이저를 연결해 모델을 학습한다. 마지막으로 Dropout과 BatchNorm의 역할, 학습 및 평가 모드의 차이를 공부한다.

**전체 흐름:** 일반화와 규제 → 텐서 계산 → 신경망 구성 → 역전파와 가중치 갱신 → 정규화와 평가

- [[#과적합을 줄이는 L1과 L2 규제 이해하기]]
- [[#PyTorch의 텐서와 학습 흐름 이해하기]]
- [[#Dropout과 BatchNorm의 학습 원리 이해하기]]
- [[#이해 확인]]
- [[#핵심 정리]]

## 과적합을 줄이는 L1과 L2 규제 이해하기

먼저 학습 오차와 검증 오차의 관계를 살펴보고, 가중치의 크기를 제어하는 방법을 익힌다.

모델을 학습하는 목적은 학습 데이터의 정답을 잘 맞히는 것에서 출발하지만, 궁극적으로는 새로운 입력에서도 잘 예측하는 데 있다. 모델이 학습 데이터의 세부적인 특성이나 우연한 오류까지 반영하면 학습 손실은 작아져도 새로운 자료의 예측 성능은 떨어질 수 있다. 이를 Overfitting(과적합)이라고 한다.

과적합을 줄이기 위한 방법 중 하나는 모델이 사용하는 가중치의 크기에 제약을 두는 것이다. L1과 L2 규제는 예측 오차에 가중치의 크기를 반영한 벌점 항을 추가한다. 학습 과정에서는 예측 성능을 개선하면서 가중치가 과도하게 커지지 않는 방향으로 모델을 최적화한다.

| 개념 | 이해할 내용 |
|---|---|
| 과적합과 과소적합 | 학습 성능과 검증 성능의 차이 |
| 규제(Regularization) | 모델 학습에 제약을 추가하는 원리 |
| L1 | 절댓값 벌점과 일부 가중치의 0 수렴 |
| L2 | 제곱 벌점과 가중치 크기 축소 |
| 규제 강도 | 검증 결과를 활용한 하이퍼파라미터 선택 |

### 과적합과 규제를 배우는 이유

면적과 주택 가격의 관계를 학습한다고 가정한다. 단순한 직선 모델은 전체적인 변화 방향을 반영할 수 있다. 모델에 높은 차수의 다항식 특성을 추가하면 학습에 사용한 집의 가격을 더 세밀하게 표현할 수 있다. 그러나 학습 데이터의 일부 가격이 특수한 거래 조건이나 측정 오류로 인해 달랐다면, 지나치게 복잡한 모델은 그 차이까지 학습할 수 있다.

학습한 관계를 새로운 입력에도 적용하는 능력을 Generalization(일반화)이라고 한다. 모델의 복잡도를 적절히 조절하는 것은 일반화 성능을 높이는 방법이다.

반대로 모델이 지나치게 단순하거나 충분히 학습하지 못하면 학습 데이터의 관계도 제대로 표현하지 못한다. 이러한 상태를 Underfitting(과소적합)이라고 한다. 모델 구조, 학습량, 데이터의 품질과 규제 강도를 함께 고려해야 한다.

### 학습 손실과 검증 손실의 차이

| 모델 상태 | 학습 오차 | 검증 오차 |
|---|---|---|
| 과소적합 가능성 | 높음 | 높음 |
| 적절한 학습 | 낮음 | 상대적으로 낮음 |
| 과적합 가능성 | 매우 낮음 | 상대적으로 높음 |

학습 오차와 검증 오차의 차이가 커지는 것은 과적합의 신호일 수 있다. 다만 학습·검증의 데이터 분포가 다르거나 데이터가 잘못 분할된 경우에도 차이가 발생한다. 학습 곡선과 평가 데이터의 구성을 함께 확인한다.

### 스케일 조정과 규제의 역할

같은 주택 가격을 예측하더라도 면적을 m²로 표시할 때와 cm²로 표시할 때 필요한 가중치의 크기가 달라진다. 단위가 10,000배 커지면 같은 기여도를 갖는 가중치는 10,000분의 1로 작아진다. 따라서 원래 특성의 단위가 서로 다르면 동일한 규제 강도를 적용해도 벌점의 실제 영향이 특성마다 달라진다.

Lasso와 Ridge처럼 가중치의 크기를 제한하는 선형 모델에서는 일반적으로 입력 특성을 표준화한 뒤 규제를 적용한다. 표준화 기준은 학습 데이터로만 계산한다.

### 예측 오차와 가중치 벌점의 결합

규제를 사용하는 모델은 예측 손실과 벌점의 합을 최소화한다.

$$
L_{total}=L_{prediction}+\lambda R(w)
$$

R(w)는 가중치에 부여하는 벌점이고 λ(lambda)는 규제 강도다. λ가 0이면 벌점이 없고, 커질수록 가중치 크기를 줄이는 효과가 강해진다. 일반적으로 편향 또는 절편은 벌점에서 제외하는 경우가 많다. 실제 라이브러리나 설정에 따라 적용 대상과 손실의 정규화 방식은 달라질 수 있다.

학습에서는 전체 목적함수로 파라미터를 최적화하지만, 실제 예측 성능은 검증 데이터의 MSE 또는 RMSE 등 예측 지표로 비교할 수 있다.

### L1 규제와 Lasso의 가중치 선택

L1 규제는 각 가중치의 절댓값을 더해 벌점을 계산한다.

$$
R_{L1}(w)=\sum_j |w_j|
$$

가중치 2와 -3이 있다면 L1 벌점은 2+3=5다. 규제 강도를 적용하면 λ×5가 전체 목적함수에 추가된다.

L1이 중요한 이유는 일부 가중치를 정확히 0으로 만들 수 있기 때문이다. 예를 들어 가중치 하나에 대한 단순화된 목적함수를 보자.

$$
L(w)=\frac{1}{2}(w-a)^2+\lambda |w|
$$

a는 규제가 없을 때 손실을 최소화하는 가중치다. a=0.3, λ=0.5이면 최적 가중치는 0이다. a=2, λ=0.5이면 최적 가중치는 1.5다. 일반적으로 이 식의 최적해는 다음과 같다.

$$
w^*=\operatorname{sign}(a)\max(|a|-\lambda,0)
$$

원래 크기가 작았던 가중치는 0이 되고 큰 가중치는 크기가 줄어든다. 이러한 성질을 희소성(Sparsity)이라고 한다. 선형 회귀에 L1 규제를 적용한 대표적인 모델은 Lasso다. 다만 가중치가 0이 됐다는 것은 해당 조건에서 모델이 그 특성을 사용하지 않는다는 의미이며, 특성이 현실적으로 아무런 영향을 주지 않는지까지 확정할 수는 없다.

### L2 규제와 Ridge의 가중치 축소

L2 규제는 가중치의 제곱을 더해 벌점을 계산한다.

$$
R_{L2}(w)=\sum_j w_j^2
$$

가중치 2와 -3에 대한 L2 벌점은 4+9=13이다. 큰 가중치에 더 큰 벌점이 부과된다. 가중치에 대한 벌점의 미분은 2w이므로 가중치가 커질수록 크기를 줄이는 방향의 기울기도 커진다.

같은 단순화된 예에서 L2 벌점을 사용하면 다음과 같다.

$$
L(w)=\frac{1}{2}(w-a)^2+\lambda w^2
$$

미분이 0인 지점은 w*=a/(1+2λ)이다. a=0.3, λ=0.5라면 0.15가 된다. L1의 경우와 달리 작은 가중치도 보통 0에 가까워지면서 남는다. 선형 회귀에 L2 규제를 적용한 모델이 Ridge다.

| 비교 | L1 / Lasso | L2 / Ridge |
|---|---|---|
| 벌점 | 절댓값 합 | 제곱 합 |
| 가중치 변화 | 일부를 정확히 0으로 만들 수 있음 | 전체적으로 크기를 줄이는 경향 |
| 특성 해석 | 사용하지 않는 특성을 식별하기 쉬움 | 여러 특성을 함께 활용 |
| 상관된 특성 | 일부만 선택하는 경향이 있을 수 있음 | 가중치를 분산시키는 경향 |
| 활용 | 희소한 모델, 특성 선택 | 안정적인 회귀, 큰 가중치 억제 |

L1과 L2의 벌점을 함께 사용하는 Elastic Net도 있다. 두 종류의 벌점을 혼합해 일부 특성을 선택하면서 가중치 크기를 제어할 수 있다.

### Pipeline을 이용한 전처리와 모델 연결

스케일 조정과 규제 모델은 하나의 Pipeline으로 구성한다. 교차 검증에서는 각각의 학습 폴드로 표준화 기준을 구하고 모델을 학습한다. 해당 폴드의 검증 데이터에는 같은 변환을 적용한다.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso

ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
lasso = make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=10000))
```

scikit-learn에서 alpha는 규제 강도를 조절하는 하이퍼파라미터다. Ridge와 Lasso는 목적함수의 스케일이 서로 다르므로 alpha 숫자가 같다고 해서 규제의 효과도 같지는 않다. 각 모델에 적합한 후보 범위를 정해 검증한다.

### 규제 강도와 검증 성능의 해석

규제 강도가 작으면 모델이 데이터에 자유롭게 맞춰지고, 강하면 가중치가 크게 제한된다. 지나치게 강한 규제를 적용하면 필요한 관계까지 표현하지 못해 과소적합이 발생할 수 있다.

검증 오차가 가장 작은 규제 강도를 선택하되, 학습 오차와 검증 오차의 차이, 가중치의 크기, 특성 수 등을 함께 확인한다. 최종 테스트는 설정 선택을 마친 뒤 수행한다.

### 실습 — 과적합을 줄이는 L1과 L2 규제 이해하기

당뇨병 회귀 예제에서 Lasso와 Ridge의 규제 강도를 비교한다. 데이터를 동일하게 분할하고 각 모델에서 교차 검증으로 alpha를 선택한다.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error

X, y = load_diabetes(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in [("ridge", Ridge()),
                    ("lasso", Lasso(max_iter=10000))]:
    pipe = make_pipeline(StandardScaler(), model)
    search = GridSearchCV(
        pipe, {f"{name}__alpha": np.logspace(-3, 3, 13)},
        cv=cv, scoring="neg_mean_squared_error"
    )
    search.fit(X_dev, y_dev)
    pred = search.predict(X_test)
    coef = search.best_estimator_.named_steps[name].coef_
    print(name, search.best_params_)
    print("CV MSE:", -search.best_score_)
    print("test RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
    print("nonzero coefficients:", np.count_nonzero(coef))
```

Lasso에서 alpha에 따라 0인 가중치가 몇 개 생기는지 확인하고, Ridge에서 전체 가중치의 크기가 어떻게 변하는지 비교한다. 교차 검증 결과로 설정을 선택했으므로 테스트 성능은 최종 확인에 사용한다.

## PyTorch의 텐서와 학습 흐름 이해하기

가중치가 어떻게 학습되는지 이해한 뒤 이를 PyTorch의 텐서와 모델 코드로 연결한다.

앞에서 선형 회귀의 가중치와 편향을 직접 갱신했다. 신경망에서는 여러 레이어에 수천 개 이상의 가중치가 존재한다. 입력과 출력의 형태를 관리하고 모든 가중치에 대한 손실의 미분을 직접 구현하기는 어렵다. PyTorch는 이러한 계산을 텐서, 자동 미분, 모델 레이어, 옵티마이저로 연결해 주는 딥러닝 프레임워크다.

PyTorch 코드에서 가장 중요한 흐름은 입력 텐서를 모델에 전달하고, 예측값과 정답으로 손실을 계산한 뒤 역전파를 수행해 파라미터를 갱신하는 과정이다. 이번 문서에서는 각 단계에 어떤 값이 들어가고 어떤 결과가 생성되는지 알아본다.

```mermaid
flowchart TD
    A["Dataset과 DataLoader"] --> B["입력 X, 정답 y"]
    B --> C["model(X): 순전파"]
    C --> D["loss(pred, y): 손실"]
    D --> E["loss.backward(): 기울기"]
    E --> F["optimizer.step(): 가중치 갱신"]
    F --> B
    F --> G["검증: eval과 no_grad"]
```

| 주제 | 익힐 내용 |
|---|---|
| Tensor | shape, dtype, device와 축의 의미 |
| 텐서 연산 | 인덱싱, reshape, permute, cat, stack, broadcasting |
| 자동 미분 | 계산 그래프와 grad, backward |
| 신경망 | nn.Module, Linear, 활성화 함수 |
| 학습 | Dataset, DataLoader, 손실, optimizer |
| 평가와 저장 | train/eval, no_grad, state_dict |

### PyTorch와 텐서를 배우는 이유

PyTorch의 핵심 자료구조는 Tensor(텐서)다. 텐서는 숫자를 여러 축에 배치한 자료구조로, 행렬 곱과 원소별 연산을 CPU나 GPU에서 수행할 수 있다. 자동 미분 기능은 텐서가 어떤 계산을 거쳤는지 기록하고 손실에 대한 가중치의 기울기를 구한다. 신경망 레이어는 자주 사용하는 계산과 학습할 파라미터를 미리 구현해 제공한다.

### 텐서의 축·형태·자료형·장치

스칼라는 숫자 하나, 벡터는 한 축에 배치한 숫자, 행렬은 두 축을 가진 숫자 배열이다. 텐서는 이러한 표현을 여러 축으로 확장한다. 예를 들어 컬러 이미지 32장을 하나의 배치로 구성하면 (32,3,28,28) 형태가 될 수 있다.

| 축 | 값 | 의미 |
|---|---:|---|
| 0 | 32 | 배치 내 이미지 수 |
| 1 | 3 | 색상 채널 수 |
| 2 | 28 | 세로 픽셀 수 |
| 3 | 28 | 가로 픽셀 수 |

shape은 각 축의 길이, ndim은 축의 개수, dtype은 원소를 저장하는 자료형, device는 계산과 저장에 사용하는 장치다.

```python
import torch

# 두 관측소에서 세 시간 동안 기록한 온도
x = torch.tensor([[8, 11, 15], [4, 9, 13]], dtype=torch.float32)
print("관측소와 시간 축:", tuple(x.shape))
print("축 수와 자료형:", x.ndim, x.dtype)
print("계산 장치:", x.device)
```

정수 텐서는 일반적으로 정수형, 실수 텐서는 기본 설정에서 float32로 만들어진다. 모델 입력의 실수 특성에는 float32를 자주 사용하고, 분류의 클래스 번호는 보통 torch.long(int64)으로 전달한다.

### 텐서의 인덱싱과 기본 연산

텐서 x의 첫 번째 행은 x[0], 첫 번째 열의 모든 행은 x[:,0], 첫 번째 행의 두 번째 원소는 x[0,1]로 가져온다. x[0]은 배치 축이 사라져 shape이 (3,)이지만 x[0:1]은 shape이 (1,3)으로 배치 축을 유지한다.

```python
print(x[0])           # 첫 관측소의 기록은 8, 11, 15
print(x[:, 0])        # 첫 시각의 관측값은 8과 4
print(x.mean(dim=0))  # 시각별 평균은 6, 10, 14
print(x.sum(dim=1))   # 관측소별 합계는 34와 26
```

dim은 어느 축을 기준으로 계산할지 지정한다. 위의 mean(dim=0)은 0번 축에 있는 두 행을 평균 내므로 결과는 열의 수인 3개가 된다. keepdim=True를 지정하면 계산 후에도 길이 1인 축을 유지한다.

원소별 곱셈 x*y와 행렬 곱 x@y는 서로 다른 연산이다. 원소별 곱셈은 대응하는 위치의 값끼리 곱하고 행렬 곱은 한 행과 다른 행렬의 한 열을 곱해서 더한다.

### reshape·permute와 텐서 결합

신경망의 레이어는 정해진 형태의 입력을 요구하므로 텐서의 형태를 조정하는 일이 자주 발생한다.

```python
a = torch.arange(6)
print(a.reshape(2, 3))
print(a.reshape(3, 2))

images = torch.zeros(32, 3, 28, 28)
print(images.reshape(32, -1).shape)        # (32, 2352)
print(images.permute(0, 2, 3, 1).shape)    # (32, 28, 28, 3)
```

reshape는 원소 개수를 유지하며 새로운 형태로 배열한다. -1은 나머지 축의 길이를 기준으로 해당 축의 크기를 자동 계산하라는 의미다. permute는 기존 축의 순서를 바꾼다. 위 예제에서 이미지의 채널 축을 마지막으로 이동할 때 픽셀과 채널의 대응이 유지되는 이유는 permute를 사용했기 때문이다. reshape만으로 축 순서를 바꾸면 원소의 의미가 달라질 수 있다.

cat은 이미 존재하는 축을 따라 텐서를 이어 붙이고, stack은 새로운 축을 추가해 텐서를 묶는다.

```python
a = torch.ones(2, 3)
b = torch.zeros(2, 3)
print(torch.cat([a, b], dim=0).shape)     # (4, 3)
print(torch.cat([a, b], dim=1).shape)     # (2, 6)
print(torch.stack([a, b], dim=0).shape)   # (2, 2, 3)
```

cat에서는 이어 붙일 축을 제외한 나머지 축의 크기가 같아야 한다. stack에서는 모든 텐서의 형태가 같아야 한다.

### 브로드캐스팅과 자료형·장치 맞추기

Broadcasting(브로드캐스팅)은 형태가 다른 텐서끼리 연산할 때 크기가 1인 축을 확장한 것처럼 처리하는 규칙이다.

```python
# 모든 관측소에 같은 시각별 보정량을 적용한다.
bias = torch.tensor([0.5, -0.5, 1.0], dtype=x.dtype, device=x.device)
print(x + bias)
# 첫 행은 8.5, 10.5, 16.0이고 둘째 행은 4.5, 8.5, 14.0이다.
```

x의 형태는 (2,3), bias의 형태는 (3,)이다. bias는 두 행에 동일하게 더해진다. 일반적으로 마지막 축부터 비교하여 크기가 같거나 하나가 1이면 브로드캐스팅할 수 있다. 배치 전체에 같은 편향을 더하는 신경망 계산이 대표적인 활용 사례다.

텐서 연산을 수행할 때는 장치와 자료형의 호환성을 확인해야 한다. 예를 들어 모델이 CUDA GPU에 있고 입력이 CPU에 있다면 일반적인 순전파가 실행되지 않는다.

```python
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
x = x.to(device=device, dtype=torch.float32)
```

CUDA는 NVIDIA GPU, MPS는 지원되는 Apple Silicon 환경에서 가속 계산에 사용한다. 모델과 입력, 필요한 정답 텐서를 같은 장치로 이동한다.

### 자동 미분과 backward 메서드

requires_grad=True로 만든 실수 텐서는 미분의 대상이 될 수 있다. PyTorch는 이러한 텐서가 참여한 연산의 계산 그래프를 구성한다. 스칼라 손실에 backward()를 실행하면 계산 그래프를 거꾸로 따라가며 파라미터의 기울기를 구한다.

```python
w = torch.tensor(1., requires_grad=True)
x = torch.tensor(2.)
y = torch.tensor(5.)
pred = w * x
loss = (pred - y) ** 2
loss.backward()
print(w.grad)  # -12.
```

예측값은 2, 손실은 9, w의 기울기는 2×(2−5)×2=-12다. backward()는 기울기를 w.grad에 저장한다. 가중치를 바꾸는 역할은 옵티마이저가 담당한다.

기울기는 기본적으로 누적된다. 따라서 일반적인 학습 루프에서는 배치마다 optimizer.zero_grad()로 이전 기울기를 초기화한 뒤 새로운 기울기를 계산한다. 여러 배치에 걸쳐 일부러 누적하는 Gradient accumulation은 별도의 학습 전략이다.

### nn.Module과 레이어를 이용한 모델 구성

nn.Linear(in_features, out_features)는 마지막 입력 축에 가중치 행렬을 적용하고 편향을 더한다. Linear(3,2)는 특성 3개를 입력받아 출력 2개를 만든다.

```python
from torch import nn

layer = nn.Linear(3, 2)
print(layer.weight.shape)             # (2, 3)
print(layer.bias.shape)               # (2,)
print(layer(torch.ones(4, 3)).shape)  # (4, 2)
```

nn.Module은 레이어와 파라미터를 관리하는 모델의 기본 클래스다. __init__에서 레이어를 정의하고 forward에서 입력이 레이어를 통과하는 순서를 지정한다. 아래 모델은 입력 특성 4개를 16차원 은닉 표현으로 바꾸고 ReLU를 적용한 뒤 클래스 점수 3개를 계산한다.

```python
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 16)
        self.act = nn.ReLU()
        self.output = nn.Linear(16, 3)

    def forward(self, x):
        return self.output(self.act(self.hidden(x)))

model = Classifier()
print(model(torch.randn(8, 4)).shape)  # (8, 3)
```

forward를 직접 호출하기보다 model(x)를 사용한다. nn.Module이 제공하는 호출 과정에는 등록된 훅 등 추가 처리가 포함될 수 있기 때문이다. nn.Sequential은 레이어를 단순한 순서대로 연결할 때 사용할 수 있다.

ReLU는 입력의 양수 부분을 유지하고 음수 부분을 0으로 바꾸는 활성화 함수다. Linear만 여러 개 연결하면 전체 계산도 하나의 선형 또는 아핀 변환으로 표현할 수 있다. 활성화 함수를 사용하면 비선형 관계를 학습할 수 있다.

### 로짓·정답·손실 함수의 관계

분류 모델의 마지막 출력은 일반적으로 클래스별 로짓(Logit)이다. 배치 크기가 B, 클래스 수가 C이면 로짓은 (B,C) 형태다.

| 문제 | 모델 출력 | 정답 | 손실 함수 |
|---|---|---|---|
| 다중 분류 | (B,C) 로짓 | (B,) 클래스 번호(long) | CrossEntropyLoss |
| 이진 분류 | (B,1) 로짓 | 같은 형태의 0/1 실수 | BCEWithLogitsLoss |
| 회귀 | 예측 수치 | 대응하는 실제 수치 | MSELoss, L1Loss 등 |

CrossEntropyLoss는 내부적으로 LogSoftmax와 음의 로그우도 계산을 결합한다. 따라서 학습할 때 모델 출력에 Softmax를 먼저 적용하지 않는다. 예측 클래스는 logits.argmax(dim=1)로 구하고, 확률이 필요한 경우에만 torch.softmax(logits, dim=1)을 적용한다.

이진 분류에서 BCEWithLogitsLoss를 사용하면 Sigmoid가 손실 계산에 포함된다. 예측 확률을 구할 때는 출력 로짓에 Sigmoid를 적용한다.

### Dataset·DataLoader와 배치 구성

Dataset은 개별 입력과 정답을 제공하고 DataLoader는 여러 샘플을 배치로 묶어서 모델에 전달한다. TensorDataset은 이미 텐서로 준비된 입력과 정답을 하나의 Dataset으로 구성할 때 편리하다.

```python
from torch.utils.data import TensorDataset, DataLoader

X = torch.randn(100, 4)
y = torch.randint(0, 3, (100,))
dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
xb, yb = next(iter(loader))
print(xb.shape, yb.shape)  # (16, 4), (16,)
```

배치 크기는 한 번에 순전파와 역전파를 계산하는 샘플의 수다. 100개 샘플과 배치 크기 16을 사용하면 기본 설정에서 한 에포크는 7개 배치로 구성되며 마지막 배치에는 4개 샘플이 들어간다. drop_last=True이면 마지막 불완전 배치를 제외한다.

### 손실 계산부터 가중치 갱신까지의 흐름

학습 루프에서 각 줄은 다음과 같은 역할을 한다.

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

optimizer.zero_grad()
logits = model(xb)
loss = criterion(logits, yb)
loss.backward()
optimizer.step()
```

zero_grad는 이전에 저장된 기울기를 초기화한다. model(xb)는 현재 파라미터로 예측을 계산하고 criterion은 예측과 정답을 비교한다. backward는 각 파라미터가 손실에 미치는 기울기를 구하며, step은 기울기와 학습률 등 옵티마이저의 규칙에 따라 파라미터를 갱신한다.

### train·eval 모드와 미분 기록 설정

model.train()은 모델을 학습 모드로 설정하고 model.eval()은 평가 모드로 설정한다. Dropout과 BatchNorm은 모드에 따라 계산 방식이 달라진다. eval을 호출하더라도 자동 미분 기록이 자동으로 꺼지지는 않는다.

평가나 추론에서는 일반적으로 torch.no_grad() 또는 torch.inference_mode()를 사용한다. 기울기를 계산할 필요가 없어 메모리 사용량을 줄일 수 있다.

```python
model.eval()
with torch.no_grad():
    logits = model(xb)
    pred = logits.argmax(dim=1)
    accuracy = (pred == yb).float().mean()
```

다시 학습할 때는 model.train()을 호출한다. 검증 루프 안에서는 optimizer.step을 실행하지 않는다.

### 모델 구조와 state_dict의 역할

state_dict는 모델의 파라미터와 등록된 버퍼를 이름과 텐서의 대응으로 보관한다. BatchNorm의 누적 평균과 분산도 버퍼로 저장될 수 있다. 모델 구조를 만드는 Python 코드와 가중치 파일을 함께 관리하면 학습한 모델을 다시 불러올 수 있다.

```python
torch.save(model.state_dict(), "classifier.pt")
restored = Classifier()
restored.load_state_dict(
    torch.load("classifier.pt", map_location="cpu", weights_only=True)
)
restored.eval()
```

학습을 중단했던 지점에서 이어서 학습하려면 모델 외에도 옵티마이저, 학습률 스케줄러, 에포크 등 필요한 학습 상태를 함께 저장한다.

### 실습 — 붓꽃 분류 모델의 전체 학습

입력은 꽃의 특성 4개, 출력은 3개 클래스의 로짓이다. 학습 자료의 표준화 기준을 검증 및 테스트 자료에 적용하고 DataLoader로 배치를 구성한다. 클래스 번호는 정수형 텐서로 전달한다.

```python
import copy
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
X, y = load_iris(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

def make_loader(X, y, shuffle=False):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=16, shuffle=shuffle)

train_loader = make_loader(X_train, y_train, True)
val_loader = make_loader(X_val, y_val)
test_loader = make_loader(X_test, y_test)

model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

def evaluate(loader):
    model.eval()
    loss_sum, correct, n = 0., 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss_sum += criterion(logits, yb).item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return loss_sum / n, correct / n

best_loss, best_state = float("inf"), None
for epoch in range(50):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    val_loss, val_acc = evaluate(val_loader)
    if val_loss < best_loss:
        best_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
    if (epoch + 1) % 10 == 0:
        print(epoch + 1, val_loss, val_acc)

model.load_state_dict(best_state)
print("test loss, accuracy:", evaluate(test_loader))
```

검증 함수에서는 배치별 평균 손실에 샘플 수를 곱해 전체 손실의 합을 계산한다. 마지막 배치의 크기가 다를 수 있기 때문에 배치별 평균을 그대로 평균 내는 것과 구분해야 한다. 검증 손실이 가장 낮은 모델을 깊은 복사로 저장한 뒤 최종 테스트에서 평가한다.

## Dropout과 BatchNorm의 학습 원리 이해하기

기본 학습 루프를 이해했다면 모델의 내부 활성값을 조정하는 레이어가 어떤 영향을 주는지 확인한다.

신경망이 깊어지면 더 복잡한 관계를 표현할 수 있지만 학습 데이터에 지나치게 맞춰지거나 내부 활성값의 크기가 변하면서 학습이 불안정해질 수 있다. Dropout은 학습 중 일부 활성값을 무작위로 제거해 모델이 특정 활성값에 지나치게 의존하는 것을 줄인다. Batch Normalization은 배치의 통계를 사용해 활성값을 정규화한다.

두 기능은 학습 중과 평가 중에 계산하는 방식이 다르다. 따라서 PyTorch에서 모델을 학습할 때는 train(), 평가할 때는 eval()을 사용해야 한다.

### Dropout과 BatchNorm을 배우는 이유

Linear 레이어와 활성화 함수를 여러 번 연결하면 모델이 다양한 비선형 관계를 학습할 수 있다. 이때 모델의 학습을 개선하기 위해 중간 활성값의 표현이나 분포를 조정하는 레이어를 추가할 수 있다.

| 기능 | 주된 목적 | 학습 중 | 평가 중 |
|---|---|---|---|
| Dropout | 과적합 완화 | 활성값 일부를 무작위로 0 처리 | 전체 활성값 사용 |
| BatchNorm | 학습 안정화와 최적화 | 현재 배치 통계로 정규화 | 보통 누적 통계로 정규화 |

두 기능은 서로 다른 문제를 다루며 함께 사용할 수 있다. 추가했을 때 검증 성능이 좋아지는지는 모델과 데이터에 따라 확인해야 한다.

### Dropout의 무작위 제거와 출력 크기 조정

Dropout은 학습할 때 활성값의 일부를 무작위로 0으로 만든다. PyTorch의 nn.Dropout(p=0.5)는 각 원소를 확률 0.5로 제거한다. 각 배치에서 동일한 위치가 계속 제거되는 구조는 아니며 순전파를 할 때마다 새로운 마스크를 사용한다.

살아남은 값은 1/(1−p)를 곱해 조정한다. 이를 Inverted Dropout이라고 한다.

입력 활성값이 [2,4,6,8]이고 p=0.5일 때 한 번의 가능한 마스크가 [1,0,1,0]이라고 하자. 결과는 [4,0,12,0]이다. 유지된 값의 크기를 2배로 조정한 것이다. 여러 무작위 실행을 평균 내면 각 원소의 기대 출력은 원래 활성값과 같다.

```mermaid
flowchart LR
    A["활성값 2, 4, 6, 8"] --> B["무작위 마스크 1, 0, 1, 0"]
    B --> C["유지한 값의 크기 조정"]
    C --> D["출력 4, 0, 12, 0"]
```

평가 단계에서는 무작위 제거와 학습 중의 크기 조정을 사용하지 않고 활성값을 그대로 전달한다. Dropout은 가중치 자체를 삭제하는 것이 아니라 순전파 중 활성값을 일시적으로 제거하는 기능이다. 제거된 활성값의 해당 경로에는 역전파 기울기도 전달되지 않는다.

```python
import torch
from torch import nn

drop = nn.Dropout(p=0.5)
x = torch.tensor([2., 4., 6., 8.])

drop.train()
print(drop(x))
print(drop(x))  # 무작위 마스크에 따라 달라질 수 있음
drop.eval()
print(drop(x))  # 원래 값
```

p를 너무 높게 설정하면 학습에 필요한 정보까지 많이 제거해 학습이 어려워질 수 있다. 검증 결과를 기준으로 조절한다.

### BatchNorm의 평균·분산과 정규화

Batch Normalization(BatchNorm)은 특정 특성 또는 채널에 대한 배치의 평균과 분산을 계산한 뒤 각 활성값의 크기를 조정한다.

$$
\hat x=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}
$$

μ_B는 배치 평균, σ²_B는 배치 분산, ε은 분모가 0에 가까워지는 문제를 방지하는 작은 값이다.

예를 들어 한 특성의 활성값이 [1,3,5]라면 평균은 3이다. 배치 분산을 8/3으로 계산하면 정규화한 값은 약 [-1.225,0,1.225]가 된다. 정규화 이후 활성값은 평균 0, 분산 1에 가까워진다.

다만 신경망이 항상 평균 0, 분산 1의 출력만 사용해야 할 이유는 없다. BatchNorm은 학습 가능한 스케일 γ(gamma)와 이동 β(beta)를 추가한다.

$$
y=\gamma\hat x+\beta
$$

γ와 β는 모델의 다른 가중치처럼 역전파를 통해 학습한다. 이를 통해 정규화한 값을 필요한 범위로 다시 조정할 수 있다. BatchNorm은 입력의 스케일과 학습 중 활성값 분포를 관리하면서 최적화에 도움이 될 수 있다.

### BatchNorm1d·BatchNorm2d의 계산 축

BatchNorm의 동작을 이해하려면 어떤 축의 값을 평균 내는지 확인해야 한다.

| 레이어 | 입력 형태 | 통계를 구하는 범위 |
|---|---|---|
| BatchNorm1d(C) | (N,C) | 각 특성의 N개 값 |
| BatchNorm1d(C) | (N,C,L) | 각 채널의 N과 L 위치 |
| BatchNorm2d(C) | (N,C,H,W) | 각 채널의 N, H, W 위치 |

예를 들어 CNN의 입력 형태가 (32,64,28,28)이라면 BatchNorm2d(64)는 64개 채널 각각에 대해 배치 32장과 공간 위치 28×28에 걸친 통계를 구한다. 서로 다른 채널을 하나로 합쳐 평균을 계산하는 방식과 구분한다.

```python
bn = nn.BatchNorm1d(3)
x = torch.tensor([[1., 2., 3.],
                  [3., 4., 5.],
                  [5., 6., 7.]])

bn.train()
y = bn(x)
print(y)
print(y.mean(dim=0))
print(bn.weight.shape, bn.bias.shape)
```

이 예제에서 각 특성의 배치 평균은 서로 다르지만 정규화 결과의 평균은 초기 γ=1, β=0일 때 각각 0에 가깝다.

### 학습 중 통계와 평가 시 통계의 사용

학습 시에는 현재 배치의 평균과 분산을 사용해 정규화한다. 배치가 변경될 때마다 통계가 달라질 수 있다. 동시에 일반적인 PyTorch BatchNorm은 여러 학습 배치에서 계산한 통계를 누적해 running_mean과 running_var에 보관한다.

평가 모드에서는 보통 저장된 누적 평균과 분산으로 정규화한다. 따라서 한 건의 입력을 처리할 때도 학습 과정에서 확보한 통계를 사용할 수 있고 같은 샘플의 결과가 평가 배치 구성에 과도하게 의존하는 문제를 줄인다. track_running_stats=False로 설정하면 평가 시에도 배치 통계를 사용하는 등 동작이 달라진다.

PyTorch의 기본 BatchNorm에서 momentum은 누적 통계의 갱신 비율을 의미한다.

$$
running_{new}=(1-m)\cdot running_{old}+m\cdot statistic_{batch}
$$

m=0.1이면 기존 누적 통계의 90%와 현재 배치 통계의 10%를 결합한다. 옵티마이저의 Momentum과 같은 이름을 사용하지만 역할과 계산 방식은 다르다. PyTorch는 순전파 정규화에 편향 분산 추정량을 사용하고 running_var에는 불편 분산 추정량을 반영한다는 세부 차이도 있다.

```python
bn = nn.BatchNorm1d(3, momentum=0.1)
bn.train()
_ = bn(torch.tensor([[1., 2., 3.],
                     [3., 4., 5.],
                     [5., 6., 7.]]))
print(bn.running_mean)
print(bn.running_var)

bn.eval()
print(bn(torch.tensor([[3., 4., 5.]])))
```

배치 크기가 매우 작으면 현재 배치 통계가 불안정할 수 있다. BatchNorm1d에 (1,C) 형태를 학습 모드로 입력하면 통계 계산에 필요한 값이 부족해 오류가 발생할 수 있다. LayerNorm이나 GroupNorm처럼 배치의 다른 샘플에 의존하지 않는 정규화 방식도 검토할 수 있다.

### Linear·BatchNorm·ReLU·Dropout의 연결

일반적인 다층 퍼셉트론(MLP)에서 Linear가 입력을 새로운 차원으로 변환하고 BatchNorm이 활성값을 정규화한다. ReLU는 비선형성을 추가하고 Dropout은 학습 중 일부 활성값을 제거한다.

```python
model = nn.Sequential(
    nn.Linear(784, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(128, 10),
)
```

MNIST 이미지를 Flatten하면 입력 특성은 784개다. 첫 Linear가 128차원 은닉 표현을 만들고 BatchNorm과 ReLU, Dropout을 차례로 적용한다. 마지막 Linear는 10개 클래스의 로짓을 계산한다. CrossEntropyLoss를 사용하므로 마지막에 Softmax를 별도로 연결하지 않는다.

BatchNorm과 Dropout의 배치 순서에는 여러 설계 방식이 있다. Dropout이 BatchNorm 앞에 오면 학습 중의 무작위 제거가 누적 통계에 영향을 줄 수 있으므로, 평가 모드와의 분포 차이를 고려해 구성한다.

### 학습 곡선으로 확인하는 효과

Dropout을 추가하면 학습 손실이 더 높게 나타날 수 있다. 학습 중 일부 정보를 무작위로 제거하기 때문이다. 검증 손실이 줄거나 검증 정확도가 높아지면 일반화에 도움이 됐을 수 있다.

BatchNorm을 추가하면 특정 모델에서 학습이 더 빠르거나 안정적으로 진행될 수 있다. 학습률과 배치 크기, 모델 구조에 따라 효과가 달라질 수 있으므로 조건을 통일한 비교가 필요하다.

### 실습 — Dropout과 BatchNorm의 학습 원리 이해하기

동일한 은닉층을 사용한 MLP 네 가지를 비교할 수 있다. 모델 구조를 만드는 함수는 BatchNorm과 Dropout의 사용 여부에 따라 레이어를 추가한다.

```python
import torch
from torch import nn

def build_model(use_bn=False, use_dropout=False):
    layers = [nn.Flatten(), nn.Linear(784, 128)]
    if use_bn:
        layers.append(nn.BatchNorm1d(128))
    layers.append(nn.ReLU())
    if use_dropout:
        layers.append(nn.Dropout(0.2))
    layers.append(nn.Linear(128, 10))
    return nn.Sequential(*layers)

configs = {
    "baseline": (False, False),
    "dropout": (False, True),
    "batchnorm": (True, False),
    "both": (True, True),
}
for name, (bn, drop) in configs.items():
    torch.manual_seed(42)
    model = build_model(bn, drop)
    print(name, model(torch.zeros(16, 1, 28, 28)).shape)
```

MNIST 실습에서 네 모델을 동일한 데이터 분할, 에포크, 배치 크기와 평가 방식으로 학습한다. 각 학습에서 train(), 검증과 테스트에서 eval()을 사용한다. BatchNorm 유무에 따라 추가 파라미터가 존재한다는 점과 Dropout의 확률 설정을 실험 조건에 함께 기록한다. 결과는 학습 곡선과 검증 성능을 비교해 해석한다.

행렬 곱, 연쇄 법칙, 옵티마이저의 세부 계산은 [[02-머신러닝과-딥러닝-기초/보충-수학과-학습-원리|보충 수학과 학습 원리]]에서 연결해 공부할 수 있다.

## 이해 확인

### 과적합을 줄이는 L1과 L2 규제 이해하기 — 복습

- 학습 오차는 작지만 검증 오차가 커질 때 무엇을 조사해야 하는가?
- L1과 L2는 각각 어떤 값을 벌점으로 계산하는가?
- Lasso에서 일부 가중치가 0이 되는 이유는 무엇인가?
- 입력 스케일과 규제 강도는 어떤 관계가 있으며, alpha는 어떤 자료에서 선택해야 하는가?

### PyTorch의 텐서와 학습 흐름 이해하기 — 복습

- shape이 (32,3,28,28)인 텐서의 각 축은 무엇을 의미하는가?
- reshape와 permute, cat과 stack은 각각 어떤 차이가 있는가?
- 로짓, 손실, 기울기, 가중치는 각각 언제 만들어지거나 변경되는가?
- CrossEntropyLoss를 사용하기 전에 Softmax를 적용하지 않는 이유는 무엇인가?
- model.eval()과 torch.no_grad()는 각각 어떤 역할을 하는가?

### Dropout과 BatchNorm의 학습 원리 이해하기 — 복습

- Dropout이 학습 중 값을 0으로 만든 뒤 남은 값의 크기를 조정하는 이유는 무엇인가?
- BatchNorm에서 평균과 분산은 어떤 축을 기준으로 계산하는가?
- γ와 β는 왜 학습 가능한 파라미터인가?
- train()과 eval()을 잘못 사용하면 Dropout과 BatchNorm에 어떤 문제가 발생하는가?
- 두 기능을 추가했을 때의 효과를 비교하기 위해 어떤 조건을 고정해야 하는가?

## 핵심 정리

규제는 가중치 또는 학습 중 활성값에 제약을 적용해 일반화 성능을 개선하는 데 사용한다. PyTorch에서는 텐서의 각 축과 자료형을 이해하고 순전파, 손실, backward, optimizer.step을 구분해야 한다. BatchNorm과 Dropout은 train과 eval 모드에서 동작이 달라진다. 행렬 곱과 연쇄 법칙, 옵티마이저별 갱신식은 보충 문서에 모아 두었다.

[[02-머신러닝과-딥러닝-기초/02-모델-평가와-회귀|← 이전 문서]] · [[02-머신러닝과-딥러닝-기초/index|02 단원 목차]] · [전체 목차](https://yooongza.github.io/ai-study-notes/) · [[02-머신러닝과-딥러닝-기초/04-딥러닝-레이어와-CNN|다음 문서 →]]

## 공개 참고 자료

- <https://scikit-learn.org/stable/modules/linear_model.html>
- <https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html>
- <https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html>
