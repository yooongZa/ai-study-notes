---
title: "04. 딥러닝 레이어와 CNN"
---

[[02-머신러닝과-딥러닝-기초/03-규제와-PyTorch-학습|← 이전 문서]] · [[02-머신러닝과-딥러닝-기초/index|02 단원 목차]] · [전체 목차](https://yooongza.github.io/ai-study-notes/) · [[03-자연어처리-기초/01-텍스트-전처리와-토큰화|다음 단원: 자연어처리 기초 →]] · [[02-머신러닝과-딥러닝-기초/보충-수학과-학습-원리|보충 학습]]

## 전체 흐름부터 이해하기

딥러닝 모델을 구성할 때는 각 레이어가 어떤 계산을 수행하며 출력 텐서의 형태가 어떻게 바뀌는지 알아야 한다. Linear 레이어는 입력의 가중합을 계산한다. Conv2d는 이미지의 공간 구조를 유지하면서 작은 커널을 여러 위치에 반복 적용한다. 여러 합성곱 블록을 깊게 쌓으면 더 넓은 영역의 정보를 이용할 수 있고, VGG와 ResNet은 이러한 깊은 모델을 구성하는 대표적인 구조다.

**전체 흐름:** 입력 텐서 → Linear와 Conv2d → 특징 맵과 풀링 → 깊은 CNN → 잔차 연결과 전이학습

- [[#Linear와 합성곱 레이어의 계산 이해하기]]
- [[#깊은 CNN과 VGG와 ResNet의 구조 이해하기]]
- [[#이해 확인]]
- [[#핵심 정리]]

## Linear와 합성곱 레이어의 계산 이해하기

이미지가 레이어를 통과할 때의 실제 계산과 텐서 크기부터 확인한다.

이미지를 분류하는 신경망은 픽셀의 숫자 배열을 입력받아 클래스별 점수를 계산한다. Linear 레이어는 입력 특성 전체를 사용해 출력마다 가중합을 계산한다. Conv2d(합성곱 레이어)는 이미지에서 서로 가까운 픽셀의 관계를 계산하고, 동일한 필터를 여러 위치에 반복 적용한다.

합성곱으로 이미지의 특징을 추출한 뒤 활성화 함수와 풀링을 거쳐 최종 분류기에 전달하면 CNN(Convolutional Neural Network, 합성곱 신경망)이 된다. 레이어마다 텐서의 형태가 어떻게 변하는지 알면 실제 CNN 구조를 읽을 수 있다.

```mermaid
flowchart LR
    A["이미지 N×1×28×28"] --> B["Conv2d N×16×28×28"]
    B --> C["ReLU"]
    C --> D["MaxPool N×16×14×14"]
    D --> E["Flatten N×3136"]
    E --> F["Linear N×10"]
```

### 레이어의 계산 원리를 배우는 이유

Layer(레이어)는 입력 텐서에 특정 계산을 적용해 출력 텐서를 만드는 신경망의 구성 요소다. 레이어 중에는 학습 가능한 가중치를 포함한 Linear와 Conv2d가 있고, 정해진 규칙을 사용하는 ReLU와 Pooling도 있다. 모델을 구성할 때 각 레이어의 입력 형태와 출력 형태가 일치하도록 연결해야 한다.

### 입력 텐서의 배치·채널·공간 축

PyTorch의 Conv2d는 일반적으로 (N,C,H,W) 형태를 입력받는다. N은 배치 크기, C는 채널 수, H와 W는 이미지의 높이와 너비다. 흑백 MNIST 이미지 32장은 (32,1,28,28), 같은 크기의 RGB 이미지 32장은 (32,3,28,28)로 표현할 수 있다.

한 이미지를 Linear에 전달하려면 공간과 채널 축을 하나의 특성 축으로 펼칠 수 있다. Flatten은 (32,1,28,28)을 (32,784)로 바꾼다. 이때 배치 축은 유지된다.

Conv2d에는 이미지의 공간 구조를 유지한 텐서를 사용한다. 그 이유는 가로와 세로에 인접한 픽셀을 함께 계산하기 위해서다.

### Linear 레이어의 가중합과 출력 크기

Linear 레이어에서 k번째 출력은 다음과 같이 계산한다.

$$
y_k=\sum_{j=1}^{D}w_{kj}x_j+b_k
$$

D는 입력 특성 수다. nn.Linear(784,128)은 입력 784개를 사용해 출력 128개를 만든다. 가중치의 형태는 (128,784), 편향의 형태는 (128,)이므로 파라미터 수는 784×128+128=100,480개다.

```python
import torch
from torch import nn

x = torch.randn(32, 1, 28, 28)
flat = nn.Flatten()(x)
linear = nn.Linear(784, 128)

print(flat.shape)
print(linear(flat).shape)
print(sum(p.numel() for p in linear.parameters()))
```

Linear의 출력은 모든 입력 특성의 가중합이다. 입력 픽셀의 위치마다 별도의 가중치를 사용할 수 있지만 이미지 내 동일한 특징이 다른 위치에서 나타날 때도 같은 가중치를 공유하도록 구조적으로 지정하지는 않는다.

### 이미지의 가까운 픽셀과 공간 관계

이미지에서 물체의 모서리, 윤곽, 질감은 인접한 여러 픽셀의 조합으로 나타난다. 이미지를 Flatten하면 각 픽셀이 어떤 위치였는지 배열의 순서로 남지만, Linear 레이어는 가까운 위치를 특별히 우선해서 계산하도록 제한되지 않는다.

Conv2d는 작은 영역을 반복해서 처리하도록 설계되어 있다. 이 작은 영역에서 픽셀들의 관계를 계산해 특징을 추출하고, 이미지의 다른 위치에서도 같은 종류의 특징을 찾을 수 있게 가중치를 공유한다.

### 합성곱의 커널 이동과 가중치 공유

Kernel(커널)은 입력의 일정한 공간 영역에 적용하는 작은 가중치 배열이다. 아래처럼 입력의 3×3 영역에 2×2 커널을 적용한다고 하자.

$$
X=\begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix},
\quad K=\begin{bmatrix}1&0\\0&-1\end{bmatrix}
$$

첫 번째 영역 `[[1,2],[4,5]]`에 커널을 적용하면 1×1+2×0+4×0+5×(-1)=-4가 된다. 한 칸 오른쪽으로 이동해 `[[2,3],[5,6]]`에 적용해도 동일한 방식으로 계산한다. Stride=1, Padding=0일 때 결과는 2×2의 특징 맵(Feature map)이다.

$$
Y=\begin{bmatrix}-4&-4\\-4&-4\end{bmatrix}
$$

딥러닝에서 Conv2d라고 부르는 연산은 보통 커널을 뒤집지 않는 상호상관(Cross-correlation) 형태로 구현된다. 모델이 커널 값을 학습하므로 일반적인 CNN 설명에서는 합성곱이라는 용어를 사용한다.

RGB 입력이라면 한 출력 필터가 세 입력 채널에 대한 커널을 각각 포함한다. 채널별 계산 결과를 합해 출력 채널 하나를 만든다. 필터가 여러 개라면 서로 다른 출력 채널이 만들어진다.

### 커널·스트라이드·패딩과 출력 크기

| 설정 | 역할 |
|---|---|
| Kernel size | 한 번에 계산할 공간 영역의 크기 |
| Stride | 커널이 이동하는 간격 |
| Padding | 입력 가장자리의 여분 공간 |
| Dilation | 커널 원소 사이의 간격 |
| in_channels | 입력 채널 수 |
| out_channels | 출력 필터 또는 채널 수 |

일반적인 합성곱에서 한 공간 축의 출력 크기는 다음 식으로 계산한다.

$$
H_{out}=\left\lfloor\frac{H+2P-D(K-1)-1}{S}\right\rfloor+1
$$

H는 입력 크기, P는 패딩, D는 dilation, K는 커널 크기, S는 stride다. D=1이면 (H+2P−K)/S의 내림값에 1을 더한 형태가 된다. 너비도 같은 방식으로 계산한다.

| 입력 크기 | 커널 | 패딩 | 스트라이드 | 출력 크기 |
|---:|---:|---:|---:|---:|
| 28 | 3 | 0 | 1 | 26 |
| 28 | 3 | 1 | 1 | 28 |
| 28 | 3 | 1 | 2 | 14 |
| 28 | 5 | 0 | 1 | 24 |

nn.Conv2d(1,16,kernel_size=3,padding=1)은 입력 채널 하나를 출력 채널 16개로 바꾸며 높이와 너비를 유지한다. groups=1이고 편향이 있다면 파라미터 수는 16×1×3×3+16=160개다.

```python
conv = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
x = torch.randn(32, 1, 28, 28)
y = conv(x)
print(y.shape)          # (32, 16, 28, 28)
print(conv.weight.shape)  # (16, 1, 3, 3)
print(sum(p.numel() for p in conv.parameters()))
```

합성곱의 파라미터 수는 입력 이미지의 공간 크기와 무관하다. 동일한 커널을 공간 전체에 공유하기 때문이다. 다만 이미지가 크면 더 많은 위치에서 연산을 수행하므로 계산량과 활성값 메모리는 증가한다.

### 풀링·Flatten·분류기의 연결

Pooling(풀링)은 여러 공간 위치의 특징을 요약해 특징 맵의 높이와 너비를 줄인다. MaxPooling은 지정한 영역의 가장 큰 값을, AveragePooling은 평균값을 사용한다.

MaxPool2d(kernel_size=2,stride=2)를 28×28 특징 맵에 적용하면 출력 크기는 14×14가 된다. 출력 채널 수는 그대로 유지된다. 풀링은 보통 학습할 가중치를 포함하지 않는다.

Flatten은 배치 이외의 축을 하나의 특성 축으로 합친다. (32,16,14,14)는 (32,3136)으로 변환된다. 마지막 Linear(3136,10)은 MNIST의 숫자 0~9에 대한 로짓 10개를 계산한다.

### 입력에서 출력까지 레이어 해석

| 레이어 | 출력 형태 | 파라미터 |
|---|---|---:|
| 입력 | (32,1,28,28) | 0 |
| Conv2d(1,16,3,padding=1) | (32,16,28,28) | 160 |
| ReLU | (32,16,28,28) | 0 |
| MaxPool2d(2) | (32,16,14,14) | 0 |
| Flatten | (32,3136) | 0 |
| Linear(3136,10) | (32,10) | 31,370 |

이 모델의 학습 가능한 파라미터 수는 총 31,530개다. 배치 크기가 달라져도 파라미터 수는 변하지 않는다.

### 실습 — Linear와 합성곱 레이어의 계산 이해하기

입력부터 마지막 로짓까지 각 레이어의 출력 형태와 파라미터 수를 출력한다.

```python
import torch
from torch import nn

model = nn.Sequential()
model.add_module("local_features", nn.Conv2d(1, 16, kernel_size=3, padding=1))
model.add_module("positive_features", nn.ReLU())
model.add_module("half_resolution", nn.MaxPool2d(kernel_size=2))
model.add_module("feature_vector", nn.Flatten())
model.add_module("class_scores", nn.Linear(16 * 14 * 14, 10))
x = torch.randn(32, 1, 28, 28)
for layer in model:
    x = layer(x)
    params = sum(p.numel() for p in layer.parameters())
    print(type(layer).__name__, tuple(x.shape), params)

labels = torch.randint(0, 10, (32,))
loss = nn.CrossEntropyLoss()(x, labels)
loss.backward()
print("loss:", loss.item())
```

이 코드는 무작위 입력과 정답을 사용해 텐서의 형태와 손실 계산이 연결되는지 확인하는 예제다. 실제 분류 성능은 MNIST 학습·평가 데이터로 학습한 뒤 별도로 측정한다.

## 깊은 CNN과 VGG와 ResNet의 구조 이해하기

개별 합성곱의 계산을 이해했다면 여러 레이어를 깊게 연결하는 구조와 학습 문제를 살펴본다.

CNN은 합성곱 레이어를 여러 층으로 쌓아 이미지의 특징을 학습한다. 앞쪽 레이어는 비교적 국소적인 패턴을 계산하고 뒤쪽 레이어는 앞선 특징들을 결합해 더 복잡한 표현을 만든다. 레이어가 깊어지면 표현력은 커질 수 있지만 최적화가 어려워질 수도 있다.

VGG는 작은 합성곱을 반복해서 쌓는 구조를 사용한다. ResNet은 레이어 블록의 입력을 출력에 더하는 잔차 연결을 도입해 깊은 모델의 학습을 개선한다. 이 문서에서는 두 모델의 설계 목적과 텐서의 크기 변화, 사전학습 모델을 활용하는 방법을 배운다.

### 깊은 CNN의 연결 구조를 배우는 이유

이미지에 같은 물체가 여러 크기와 위치에서 나타날 수 있다. 한 합성곱 레이어는 작은 영역을 처리하지만 여러 층을 연결하면 앞쪽에서 계산한 특징들을 다시 조합할 수 있다. 연속된 합성곱의 출력은 원본 이미지의 더 넓은 범위에 영향을 받는다. 출력 하나가 영향을 받는 입력 범위를 Receptive field(수용 영역)라고 한다.

Stride=1, dilation=1인 3×3 합성곱을 두 번 쌓으면 내부 위치에서 원본 입력의 5×5 범위에 영향을 받을 수 있다. 세 번 쌓으면 7×7이다. 작은 커널을 반복해서 사용하면 중간에 활성화 함수를 적용할 수도 있다.

### 이미지 분류 모델의 전체 흐름

```mermaid
flowchart LR
    A["이미지"] --> B["초기 합성곱"]
    B --> C["여러 특징 추출 블록"]
    C --> D["공간 축 요약"]
    D --> E["분류 레이어"]
    E --> F["클래스별 로짓"]
```

초기 합성곱은 입력 이미지의 채널과 공간 구조를 처리한다. 뒤쪽 블록으로 이동하면서 보통 공간 크기를 점차 줄이고 채널 수를 늘린다. 최종적으로 특징 맵을 벡터로 요약하고 클래스별 점수를 계산한다.

공간 크기가 감소하면 연산량이 줄어들 수 있고, 채널을 늘리면 더 많은 종류의 특징을 표현할 수 있다. 실제 계산량은 각 단계의 공간 크기, 채널 수, 커널 크기, 블록 수에 의해 결정된다.

### VGG의 합성곱 블록

VGG는 주로 3×3 합성곱과 ReLU를 반복하고 일정 구간마다 2×2 MaxPooling을 사용한다. 이 패턴을 여러 번 쌓아 깊은 CNN을 구성한다.

예를 들어 RGB 이미지 8장을 넣고 첫 합성곱이 채널을 64개로 늘린다고 하자. 한 변이 224픽셀인 입력에 패딩 1, 보폭 1로 3×3 합성곱을 두 번 적용하면 공간 크기는 그대로다. 각 합성곱 뒤에 ReLU를 적용하고 마지막에 2×2 영역에서 최댓값을 고르면 출력은 (8, 64, 112, 112)가 된다.

합성곱은 padding=1, stride=1이므로 공간 크기를 유지한다. MaxPooling에서 공간 크기가 절반으로 감소한다. 이후 블록에서 채널 수를 128, 256, 512 등으로 늘리면서 특징을 학습할 수 있다.

VGG-16은 13개의 합성곱층과 3개의 완전연결층을 포함한다. 실제 모델에는 풀링과 활성화 함수도 포함되지만 일반적으로 모델 이름의 깊이는 가중치가 있는 층을 기준으로 센다.

### 깊이가 늘어날 때의 학습 문제

신경망에서는 앞쪽 레이어의 기울기를 구하기 위해 여러 레이어의 미분값을 연결한다. 기울기가 반복해서 매우 작은 값과 곱해지면 앞쪽 레이어로 전달되는 값이 작아질 수 있다. 이를 Gradient vanishing(기울기 소실)이라고 한다. 반대로 지나치게 커질 수 있는 기울기 폭발도 학습을 불안정하게 만든다.

적절한 초기화, 활성화 함수, 정규화는 이러한 문제를 줄이는 데 도움이 된다. 하지만 단순히 레이어를 많이 쌓으면 훈련 오차 자체가 더 높아지는 성능 저하(Degradation) 문제도 발생할 수 있다. 이는 과적합과 달리 학습 데이터의 오차까지 커지는 최적화 문제다.

### ResNet의 잔차 연결과 입력 더하기

ResNet(Residual Network)은 하나의 블록에서 입력 x를 여러 레이어에 전달해 F(x)를 계산한 뒤 원래 입력을 더한다.

$$
y=F(x)+x
$$

F(x)는 블록이 학습한 변화이며 x는 지름길 연결(Shortcut)을 통해 그대로 전달된다. F(x)가 0에 가까우면 출력은 원래 입력에 가까워진다. 복잡한 변환 전체를 학습하는 대신 입력에서 추가하거나 수정할 부분을 학습하는 구조로 해석할 수 있다.

```mermaid
flowchart LR
    A["입력 x"] --> B["Conv + BN + ReLU"]
    B --> C["Conv + BN"]
    C --> D["F(x) + x"]
    A --> D
    D --> E["ReLU 및 다음 블록"]
```

역전파에서 y의 x에 대한 미분은 F의 미분에 항등 변환의 미분이 더해진 형태다. 따라서 잔차 분기의 미분값 외에도 지름길 연결을 통해 기울기가 전달되는 경로가 존재한다. 이 구조는 깊은 네트워크를 최적화하는 데 도움이 된다.

### 지름길 변환과 텐서 크기 맞추기

F(x)와 x를 원소별로 더하려면 일반적인 잔차 블록에서 두 텐서의 형태를 일치시켜야 한다. 입력과 출력의 채널 수 또는 공간 크기가 다르면 지름길에 1×1 Conv2d 등을 적용해 크기를 맞출 수 있다.

예를 들어 입력이 (N,64,56,56)이고 잔차 분기의 출력이 (N,128,28,28)이라면 지름길에 Conv2d(64,128,kernel_size=1,stride=2)를 사용해 같은 형태로 변환할 수 있다.

```python
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3,
                      stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.branch(x) + self.shortcut(x))

block = ResidualBlock(64, 128, stride=2)
print(block(torch.randn(4, 64, 56, 56)).shape)
# (4, 128, 28, 28)
```

nn.Identity는 입력을 그대로 반환하는 레이어다. stride=1이고 채널 수가 같으면 별도의 지름길 변환 없이 입력을 더한다.

### ResNet50의 병목 블록과 전역 평균 풀링

ResNet-18과 ResNet-34는 대표적으로 3×3 합성곱 두 개를 사용하는 BasicBlock을 사용한다. ResNet-50 이상에서는 일반적으로 1×1, 3×3, 1×1 합성곱을 연결한 Bottleneck block(병목 블록)을 사용한다.

| 단계 예시 | 채널 변화 | 역할 |
|---|---|---|
| 1×1 Conv | 256 → 64 | 내부 채널 차원 축소 |
| 3×3 Conv | 64 → 64 | 공간적 특징 계산 |
| 1×1 Conv | 64 → 256 | 출력 채널 차원 복원 |

3×3 합성곱을 낮은 내부 채널 수에서 수행해 연산량과 파라미터를 조절할 수 있다. 1×1 합성곱도 각 공간 위치에서 입력 채널들의 가중합을 계산하는 학습 가능한 변환이다.

ResNet의 마지막에는 일반적으로 Global average pooling(전역 평균 풀링)을 사용한다. 특징 맵의 각 채널에 있는 공간 위치 전체를 평균 내어 채널마다 값 하나를 만든다.

```python
pool = nn.AdaptiveAvgPool2d((1, 1))
x = torch.randn(4, 2048, 7, 7)
print(pool(x).shape)                 # (4, 2048, 1, 1)
print(torch.flatten(pool(x), 1).shape)  # (4, 2048)
```

AdaptiveAvgPool2d((1,1))은 입력 공간 크기에 맞춰 채널별 하나의 값을 출력한다. 최종 Linear 레이어에는 2048차원의 벡터가 전달된다.

### 모델 구조와 사전학습 가중치

torchvision은 ResNet 등 이미지 분류 모델을 제공한다. weights=None은 모델 구조를 생성하고 새 가중치로 초기화한다. 사전학습 가중치를 지정하면 기존 이미지 데이터에서 학습한 파라미터를 불러온다.

```python
from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights=None)
print(model.fc.in_features)  # 2048
print(model.fc.out_features) # 1000

# 사전학습 가중치를 사용할 경우
weights = ResNet50_Weights.DEFAULT
# pretrained = resnet50(weights=weights)
# preprocess = weights.transforms()
```

사전학습 가중치를 처음 불러오면 다운로드가 필요할 수 있다. 사전학습 모델의 입력 전처리도 함께 확인한다. 가중치가 ImageNet 입력 조건에서 학습되었다면 권장 변환으로 이미지의 크기와 픽셀 스케일, 평균·표준편차 정규화 등을 맞춘다.

새로운 10개 클래스 분류 문제를 풀려면 마지막 분류기를 변경할 수 있다.

```python
model.fc = nn.Linear(model.fc.in_features, 10)
```

전이학습(Transfer learning)에서는 사전학습된 특징 추출 부분을 고정하고 새 분류기만 학습하거나, 일부 또는 전체 레이어를 작은 학습률로 추가 학습할 수 있다. 어떤 파라미터를 동결했는지, 어떤 가중치로 시작했는지 기록한다.

### CNN 구조를 해석하는 순서

모델을 읽을 때는 입력의 배치·채널·공간 크기를 확인하고 각 레이어의 출력 크기를 계산한다. 다음으로 블록 안에 합성곱, 활성화 함수, 정규화, 지름길 연결이 어떻게 배치되어 있는지 확인한다. 마지막에 공간을 어떤 방식으로 요약하고 클래스별 로짓을 만드는지 파악한다.

| 구분 | VGG | ResNet |
|---|---|---|
| 특징 추출 | 반복된 3×3 합성곱 | 잔차 블록 |
| 주요 연결 | 레이어를 순서대로 연결 | 입력과 잔차 분기 출력 더하기 |
| 공간 요약 | 원래 VGG는 마지막에 Flatten 및 FC | 전역 평균 풀링 |
| 주요 설계 의도 | 작은 커널의 반복으로 깊이 확장 | 깊은 모델의 최적화 개선 |

### 실습 — 깊은 CNN과 VGG와 ResNet의 구조 이해하기

ResNet50의 주요 단계별 출력 크기를 확인한다. 무작위 이미지 한 배치를 사용해 구조를 관찰하는 예제이며 실제 분류 성능을 측정하는 실험은 아니다.

```python
import torch
from torchvision.models import resnet50

model = resnet50(weights=None).eval()
x = torch.randn(2, 3, 224, 224)

with torch.no_grad():
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    print("stem", x.shape)
    for name in ["layer1", "layer2", "layer3", "layer4"]:
        x = getattr(model, name)(x)
        print(name, x.shape)
    x = model.avgpool(x)
    x = torch.flatten(x, 1)
    print("features", x.shape)
    print("logits", model.fc(x).shape)
```

일반적인 torchvision ResNet50의 입력 224×224 기준 공간 크기는 stem에서 56×56, layer1에서 56×56, layer2에서 28×28, layer3에서 14×14, layer4에서 7×7이 된다. 채널 수는 각 단계에서 256, 512, 1024, 2048로 변화한다. 분류기는 2048개 입력 특성으로 1000개 클래스의 로짓을 출력한다.

## 이해 확인

### Linear와 합성곱 레이어의 계산 이해하기 — 복습

- Conv2d와 Linear는 가중치를 어떤 방식으로 사용하는가?
- 입력 형태가 (16,3,32,32)일 때 각 축의 의미는 무엇인가?
- Conv2d(3,32,3,padding=1)의 출력 형태와 파라미터 수는 어떻게 계산하는가?
- 풀링 이후 Flatten의 특성 수는 어떻게 결정되는가?
- 마지막 Linear 레이어의 출력이 10개인 이유는 무엇인가?

### 깊은 CNN과 VGG와 ResNet의 구조 이해하기 — 복습

- 작은 합성곱을 반복하면 원본 입력에서 어느 범위의 정보를 활용하는가?
- 기울기 소실과 깊은 모델의 훈련 오차 증가 문제는 어떻게 다른가?
- 잔차 연결에서 입력과 출력의 형태가 다르면 어떻게 처리하는가?
- 1×1 합성곱은 병목 블록에서 어떤 역할을 하는가?
- 사전학습된 모델을 다른 클래스 분류에 사용하려면 어떤 부분을 확인하고 변경하는가?

## 핵심 정리

Linear와 합성곱 레이어의 입력·출력 형태 및 파라미터 수를 직접 계산하면 CNN 구조를 읽을 수 있다. VGG는 작은 합성곱을 반복하고, ResNet은 잔차 연결로 입력 정보와 기울기가 전달되는 경로를 추가한다. 이후 자연어처리에서도 여러 층의 변환과 잔차 연결을 다시 만나게 된다.

[[02-머신러닝과-딥러닝-기초/03-규제와-PyTorch-학습|← 이전 문서]] · [[02-머신러닝과-딥러닝-기초/index|02 단원 목차]] · [전체 목차](https://yooongza.github.io/ai-study-notes/) · [[03-자연어처리-기초/01-텍스트-전처리와-토큰화|다음 단원: 자연어처리 기초 →]] · [[02-머신러닝과-딥러닝-기초/보충-수학과-학습-원리|보충 학습]]

## 공개 참고 자료

- <https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html>
- <https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg16.html>
