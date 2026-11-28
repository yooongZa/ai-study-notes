---
title: "02. Hugging Face와 미세조정 (Fine Tuning)"
---

[[04-LLM-기초/01-사전학습과-BERT|← 이전 문서]] · [[04-LLM-기초/index|04 단원 목차]] · [전체 목차](https://yooongza.github.io/ai-study-notes/) · [[04-LLM-기초/03-LLM의-지시학습과-정렬|다음 문서 →]]

사전학습된 모델을 특정 작업에 활용하려면 모델에 맞는 토크나이저와 출력층을 선택하고, 학습 데이터와 정답을 모델의 입력 형식에 맞게 구성해야 한다. Hugging Face의 구성 요소부터 한국어 텍스트 분류 모델의 미세조정, 학습 설정, 평가까지 하나의 과정으로 공부한다.

[[#1. Hugging Face의 구성과 모델 입출력|1. Hugging Face의 구성과 모델 입출력]] · [[#2. 텍스트 분류의 학습과 평가|2. 텍스트 분류의 학습과 평가]] · [[#이해 확인|이해 확인]]

## 1. Hugging Face의 구성과 모델 입출력

사전학습 모델을 직접 활용하려면 모델의 가중치뿐 아니라 토크나이저, 모델의 구조, 입력 형식과 출력의 의미를 함께 알아야 한다. BERT를 불러와 문장 분류에 사용할 경우에는 문장을 토큰 ID로 변환한 뒤, 인코더의 문맥 표현을 분류 헤드에 전달하고 클래스 점수를 계산한다.

Hugging Face는 이러한 과정을 공통된 인터페이스로 구현할 수 있도록 여러 라이브러리와 모델 저장소를 제공한다. 여기서는 `transformers`를 중심으로 모델을 불러오는 방법과 입력·출력 텐서의 구조를 학습한다.

```mermaid
flowchart LR
    A[텍스트] --> B[Tokenizer]
    B --> C[토큰 ID와 마스크]
    C --> D[Model]
    D --> E[은닉 상태]
    E --> F[작업별 Head]
    F --> G[로짓 또는 생성 결과]
```

### 1.1. 모델을 사용하는 데 필요한 구성 요소

Hugging Face Hub에는 모델의 가중치와 설정, 토크나이저 등의 파일을 저장할 수 있다. `transformers` 라이브러리는 이 파일을 불러와 모델의 구조를 구성하고 계산을 실행한다. 데이터셋은 별도의 `datasets` 라이브러리로 준비할 수 있다.

| 구성 요소 | 역할 |
| --- | --- |
| Tokenizer | 텍스트를 토큰 ID와 마스크로 변환하고, ID를 텍스트로 복원한다. |
| Config | 어휘 크기, 층 수, 은닉 차원, Attention 헤드 수 등 구조를 지정한다. |
| Model | 저장된 가중치를 이용해 입력을 계산한다. |
| Head | 은닉 상태를 작업에 필요한 로짓으로 변환한다. |
| TrainingArguments | 학습률, 배치 크기, 평가 주기 등 학습 설정을 담는다. |
| Trainer | 배치 구성, 학습 반복, 평가, 저장 등의 과정을 관리한다. |

체크포인트(Checkpoint)는 특정 시점에 학습된 가중치와 관련 설정을 저장한 것이다. 체크포인트에서 모델을 가져올 때 해당 모델의 토크나이저도 함께 불러와야 한다.

예를 들어 모델 A가 토큰 ID 10을 '영화'로 학습했다면, 토큰 ID 10이 '음악'인 토크나이저 B를 사용했을 때 입력의 의미가 달라진다. 모델이 사용하는 임베딩 표의 각 행은 학습 당시의 토큰 ID와 대응한다. 토크나이저와 가중치를 일치시키는 이유다.

#### 모델과 토크나이저 불러오기

```python
from transformers import AutoModel, AutoTokenizer

checkpoint = "klue/bert-base"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModel.from_pretrained(checkpoint)
```

`AutoTokenizer`와 `AutoModel`은 모델의 설정을 확인해 적절한 클래스를 선택한다. `from_pretrained()`는 지정한 모델 ID나 로컬 디렉터리에서 필요한 파일을 불러오는 메서드다. 원격 저장소의 ID를 사용하면 로컬 캐시를 확인하고 필요한 파일을 다운로드한다.

### 1.2. 작업에 따라 다른 모델 클래스를 사용하는 이유

같은 BERT 인코더를 사용하더라도 토큰마다 벡터를 얻는 작업과 문장 전체의 감정을 분류하는 작업은 필요한 출력이 다르다. 기본 모델 위에 어떤 헤드를 연결할지를 모델 클래스로 지정할 수 있다.

| 클래스 | 결과 | 활용 |
| --- | --- | --- |
| `AutoModel` | 기본 모델의 은닉 상태 등 | 문맥 표현 분석 |
| `AutoModelForSequenceClassification` | 입력당 클래스 점수 | 감정·문장 쌍 분류 |
| `AutoModelForTokenClassification` | 위치마다 클래스 점수 | 개체명 인식 |
| `AutoModelForMaskedLM` | 위치마다 어휘 점수 | 빈칸 복원 |
| `AutoModelForCausalLM` | 다음 토큰 예측 점수 | 이어 쓰기, 대화 생성 |
| `AutoModelForSeq2SeqLM` | 출력 위치마다 어휘 점수 | 번역·요약 |

`Auto`는 구조에 맞는 구체적인 모델 클래스를 선택하며, 클래스 이름 뒤의 작업명은 어떤 출력을 필요로 하는지 지정한다.

사전학습된 기본 모델에서 분류용 모델을 새로 구성하면 분류 헤드가 초기화될 수 있다. 이 헤드는 감정 분류처럼 해당 작업의 라벨을 사용해 학습해야 한다. 반면 이미 그 작업으로 학습된 체크포인트를 불러오면 저장된 작업용 가중치도 사용할 수 있다.

### 1.3. 토크나이저가 모델의 입력을 만드는 과정

토크나이저는 텍스트를 토큰 조각으로 나누고 어휘 사전을 사용해 정수 ID로 변환한다. BERT의 입력에는 특수 토큰과 문장 구분 번호가 추가될 수 있으며, 여러 입력을 한 배치로 묶을 때는 길이를 맞추는 과정도 필요하다.

```python
batch = tokenizer(
    ["영화가 재미있다.", "다시 보고 싶다."],
    padding=True,
    truncation=True,
    max_length=32,
    return_tensors="pt",
)
```

| 인자 | 의미 |
| --- | --- |
| `padding=True` | 현재 묶음에서 가장 긴 입력에 맞춰 패딩한다. |
| `truncation=True` | 최대 길이를 넘는 토큰을 자른다. |
| `max_length=32` | 특수 토큰을 포함한 길이의 상한을 32로 정한다. |
| `return_tensors="pt"` | 결과를 PyTorch 텐서로 반환한다. |

`tokenizer(...)`는 객체를 함수처럼 호출하는 문법으로, 내부에서 `__call__()`이 실행된다. 반환한 배치에는 보통 `input_ids`, `attention_mask`, BERT 계열의 경우 `token_type_ids` 등이 들어 있다. 각각 토큰 번호, 실제 입력과 패딩의 구분, 소속 문장의 구분을 뜻한다.

문장 두 개를 별개 입력으로 처리하려면 리스트로 전달한다. 문장 쌍 하나의 관계를 분류할 때는 `tokenizer(문장_A, 문장_B)` 형태를 사용한다.

#### 입력이 어떤 토큰으로 나뉘었는지 확인하기

```python
pieces = tokenizer.tokenize("영화가 재미있다.")
text = tokenizer.decode(
    batch["input_ids"][0],
    skip_special_tokens=True,
)
```

`tokenize()`는 토큰 조각을 문자열로 보여준다. `decode()`는 토큰 ID를 다시 텍스트로 바꾸고, `skip_special_tokens=True`는 표시할 때 특수 토큰을 제외한다.

```python
text = "영화가 재미있다."
ids = tokenizer.encode(text, add_special_tokens=False)
restored = tokenizer.decode(
    ids, skip_special_tokens=True
)
```

`encode()`는 텍스트를 토큰 ID 목록으로 바꾼다. `add_special_tokens=False`를 지정하면 문장 시작과 끝 등을 나타내는 특수 토큰을 추가하지 않는다. 복원된 텍스트의 공백이나 대소문자는 토크나이저의 정규화 규칙에 따라 원문과 달라질 수 있다.

토큰화를 미리 수행해 ID를 저장한 상태에서 토크나이저가 변경되면, 저장한 ID도 새 규칙에 맞게 다시 만들어야 한다.

### 1.4. 모델을 호출하면 어떤 결과가 반환되는가

```python
import torch

model.eval()
with torch.no_grad():
    outputs = model(**batch)

hidden = outputs.last_hidden_state
```

`batch`는 키와 값으로 구성된 입력 객체다. `model(**batch)`에서 `**`는 딕셔너리의 각 항목을 이름 있는 함수 인자로 전달하는 Python 문법이다. 따라서 `input_ids` 등의 값을 따로 적지 않아도 모델의 입력으로 전달할 수 있다.

`model.eval()`은 드롭아웃과 같은 일부 연산을 평가 모드로 전환한다. `torch.no_grad()`는 해당 범위의 연산에서 기울기 계산을 위한 기록을 생략한다. 모델의 가중치를 수정할 필요가 없는 추론 과정에서는 두 기능을 함께 사용하는 경우가 많다.

`outputs.last_hidden_state`에는 마지막 층의 토큰별 문맥 벡터가 들어 있다. 형태가 (B, T, H)일 때 B는 입력 수, T는 패딩을 포함한 토큰 길이, H는 모델의 은닉 차원이다. 예를 들어 문장 2개, 토큰 길이 10, 은닉 차원 768이면 출력은 (2, 10, 768)이다.

분류 모델은 `outputs.logits`로 (B, 클래스 수)의 점수를 반환한다. 학습 정답 `labels`를 함께 전달하면 해당 모델의 학습 목표에 따라 `outputs.loss`도 계산한다. 생성 모델의 경우 `generate()`가 다음 토큰 예측과 선택을 반복해 결과 토큰열을 만든다.

### 1.5. 모델 구조와 학습된 가중치를 구분하기

모델 설정은 각 레이어가 어떤 크기의 입력을 받아 어떤 형태로 계산하는지 결정한다. 같은 구조라도 어떤 데이터로 학습했는지에 따라 가중치가 달라질 수 있다.

```python
from transformers import BertConfig, BertModel

config = BertConfig(
    vocab_size=100,
    hidden_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    intermediate_size=32,
)
small_model = BertModel(config)
```

위의 `BertConfig`는 어휘 수 100, 은닉 차원 16, 인코더 2층, Attention 헤드 2개, FFN 중간 차원 32인 작은 BERT를 정의한다. 헤드 하나의 차원은 16 ÷ 2 = 8이다.

`BertModel(config)`는 지정한 구조에 맞는 새 가중치를 초기화한다. 이 모델은 아직 사전학습을 수행하지 않은 상태다. `from_pretrained()`는 저장된 설정과 학습 가중치를 함께 사용한다는 차이가 있다.

### 1.6. 실습과 실제 서비스에서 자주 사용하는 메서드

| 메서드 | 수행하는 기능 |
| --- | --- |
| `model.save_pretrained()` | 모델 설정과 가중치를 저장한다. |
| `tokenizer.save_pretrained()` | 어휘와 토큰화 설정을 저장한다. |
| `Trainer.train()` | 학습을 시작한다. |
| `Trainer.evaluate()` | 평가용 데이터로 손실과 지표를 계산한다. |
| `model.generate()` | 생성 모델로 출력 토큰열을 만든다. |
| `transformers.pipeline()` | 토크나이저, 모델 호출, 결과 해석을 작업별로 연결한다. |

`pipeline("text-classification", ...)`은 텍스트 분류를, `pipeline("text-generation", ...)`은 텍스트 생성을 처리한다. 간단한 추론을 수행할 때 편리하지만, 실제 학습과 서비스 구현에서는 내부적으로 전달되는 입력과 출력 형태를 알아야 문제를 진단할 수 있다.

이어서 토크나이저와 분류 모델을 학습 데이터에 연결해 실제 미세조정과 평가를 수행하는 과정을 학습한다.

## 2. 텍스트 분류의 학습과 평가

사전학습된 BERT로 영화 리뷰의 감정을 분류하려면, 문장과 정답 라벨을 준비하고 모델이 예상한 분류 결과와 실제 정답의 차이를 학습해야 한다. 좋은 분류 모델을 얻기 위해서는 데이터를 어떻게 나누는지, 학습을 얼마나 진행하는지, 결과를 어떤 지표로 비교하는지까지 정해야 한다.

Hugging Face의 Trainer는 학습 반복을 관리한다. 그러나 학습을 시작하기 전에 데이터와 토크나이저, 헤드의 출력, 손실 함수가 어떤 관계인지 이해해야 한다.

```mermaid
flowchart TD
    A[문장과 라벨] --> B[중복 및 라벨 검사]
    B --> C[학습, 검증, 테스트 분리]
    C --> D[토큰화]
    D --> E[배치별 패딩]
    E --> F[BERT와 분류 헤드]
    F --> G[로짓 및 손실]
    G --> H[역전파 및 가중치 갱신]
    H --> I[검증 지표 비교]
    I --> J[최종 테스트]
```

### 2.1. 분류 문제에 맞는 데이터와 정답을 정의하기

텍스트 분류는 하나 이상의 문장을 입력하고 정해진 클래스 중 하나를 예측하는 작업이다. 단일 문장 감정 분류에서는 리뷰의 감정이 정답이고, 문장 쌍 분류에서는 두 문장의 관계가 정답이다.

| 데이터·벤치마크 | 학습하거나 평가하는 내용 |
| --- | --- |
| NSMC | 한국어 영화 리뷰의 긍정(1)·부정(0) |
| MRPC | 영어 문장 쌍이 동일한 의미를 나타내는지 판별 |
| CoLA | 영어 문장의 문법적 수용 가능성 판별 |
| GLUE | MRPC, CoLA 등을 포함하는 영어 언어 이해 평가 모음 |

라벨 번호와 그 의미는 데이터에 따라 달라질 수 있다. 데이터를 준비하는 단계에서 0과 1이 각각 무엇을 뜻하는지 정의하고 모델의 출력도 같은 기준으로 해석한다.

```python
from datasets import Dataset

data = Dataset.from_dict({
    "text": ["다시 보고 싶다.", "내용이 지루하다."],
    "label": [1, 0],
})
```

`Dataset.from_dict()`는 열 이름과 값의 목록으로 데이터셋을 만든다. 위 코드에서는 `text`와 `label`이 같은 순서로 저장되며, `data[0]`으로 첫 번째 문장과 라벨을 함께 확인할 수 있다. `data.column_names`는 열 이름 목록을 반환한다.

### 2.2. 학습과 평가에 사용하는 데이터를 분리하기

훈련 데이터에서 높은 정확도를 얻었어도 처음 보는 문장을 잘 분류하는지는 별도로 확인해야 한다. 이를 위해 데이터의 목적을 세 가지로 분리한다.

| 구분 | 역할 |
| --- | --- |
| Train | 손실을 계산하고 가중치를 갱신한다. |
| Validation | 학습률, 에포크, 체크포인트 등 모델을 선택할 기준을 제공한다. |
| Test | 모든 선택을 마친 뒤 최종 성능을 확인한다. |

동일한 문장이나 원문에서 나온 비슷한 데이터가 학습과 평가에 동시에 들어가면 실제 일반화 능력보다 평가 점수가 높게 나올 수 있다. 완전히 같은 문장, 빈 데이터, 라벨 충돌 등을 검사하고 관련 예제는 가능한 한 같은 분할에 배치한다.

데이터를 변경한 경우 이전 실험과의 성능 차이가 학습 설정 때문인지 평가 데이터 때문인지 구분해야 한다. 공정한 비교에는 동일한 평가 데이터와 라벨 기준이 필요하다.

### 2.3. 원본 문장을 모델에 전달할 텐서로 바꾸기

토크나이저는 데이터셋의 텍스트 열을 모델이 읽을 토큰 ID와 마스크로 변환한다. 정답 라벨은 토큰화 전후에도 같은 행과 대응해야 한다.

```python
def tokenize_batch(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=64,
    )

tokenized = data.map(tokenize_batch, batched=True)
```

`data.map()`은 데이터셋의 행마다 또는 행 묶음마다 지정된 함수를 실행한다. `batched=True`를 사용하면 `examples["text"]`에 여러 문장이 목록으로 전달된다. 반환한 `input_ids`, `attention_mask` 등의 항목이 데이터셋에 추가된다. 토큰화 함수가 한 번에 처리하는 행 수와 실제 모델 학습의 배치 크기는 별개의 설정이다.

문장 쌍 분류는 두 텍스트 열을 각각 토크나이저의 첫 번째와 두 번째 인자로 전달한다. 최대 길이는 모델이 처리할 수 있는 길이와 실제 데이터의 길이 분포를 함께 고려해 정한다. 너무 짧게 설정하면 분류에 필요한 정보가 잘리고, 지나치게 길면 계산 부담이 늘어난다.

### 2.4. 배치 구성과 패딩: 같은 데이터라도 학습 속도가 달라지는 이유

신경망은 일반적으로 여러 문장을 직사각형 텐서로 묶어 계산한다. 문장 길이가 다르면 짧은 문장에 패딩을 붙인다. 패딩은 Attention 마스크로 처리에서 제외하지만, 구현에 따라 패딩 위치에 대한 계산이나 메모리 사용이 발생할 수 있다.

동적 패딩(Dynamic Padding)은 전체 데이터의 최대 길이 대신 현재 배치의 최대 길이를 사용한다. 데이터 길이가 3, 4, 20이라면 3과 4를 함께 처리할 때 길이를 4로 맞출 수 있다. 3과 20을 같은 배치에 두면 짧은 입력에 패딩 17개가 필요하다.

```text
길이가 비슷한 배치
토큰 토큰 토큰 PAD
토큰 토큰 토큰 토큰

길이 차이가 큰 배치
토큰 토큰 토큰 PAD PAD PAD ... PAD
토큰 토큰 토큰 토큰 토큰 ... 토큰
```

```python
from transformers import DataCollatorWithPadding

collator = DataCollatorWithPadding(tokenizer=tokenizer)
```

Data Collator(배치 구성기)는 여러 데이터 행을 받아 모델 입력 텐서로 묶는 역할을 한다. `DataCollatorWithPadding`은 현재 배치의 길이에 맞춰 입력을 패딩하고 `label`을 모델이 사용할 `labels` 텐서로 묶는다.

Bucketing은 토큰 길이가 비슷한 입력을 같은 배치로 구성하는 방식이다. 동적 패딩과 함께 사용하면 불필요한 패딩을 줄일 수 있다. Transformers의 길이별 샘플링 설정은 버전에 따라 `group_by_length=True` 또는 `train_sampling_strategy="group_by_length"` 등으로 제공될 수 있으므로 실습 환경의 버전에 맞는 인자를 확인한다. 성능이 개선되는지는 정확도와 시간 지표를 따로 비교한다.

### 2.5. 분류 모델은 어떻게 가중치를 학습하는가

입력 리뷰에 대해 BERT가 문맥 벡터를 만든다. 분류 헤드는 그 벡터를 클래스별 로짓으로 변환한다. 긍정·부정 분류라면 문장마다 두 개의 점수가 나온다.

```python
import torch

logits = torch.tensor([[0.2, 1.8], [2.1, -0.3]])
predictions = torch.argmax(logits, dim=-1)
```

`torch.argmax(logits, dim=-1)`은 마지막 축에서 가장 큰 점수의 위치를 반환한다. 위 예시의 결과는 [1, 0]이다. 라벨 1을 긍정, 0을 부정으로 정했다면 첫 번째 문장은 긍정, 두 번째 문장은 부정으로 분류한다. 확률로 표시할 때는 `torch.softmax(logits, dim=-1)`를 사용한다.

학습에는 일반적으로 Cross Entropy Loss를 사용한다. 정답 클래스에 부여한 확률이 낮을수록 손실이 커진다. 손실을 역전파하면 분류 헤드와 학습 대상으로 설정한 기본 모델의 가중치에 기울기가 계산되고 옵티마이저가 가중치를 수정한다.

### 2.6. Trainer로 미세조정을 실행하기

Trainer는 배치 가져오기, 순전파, 손실 계산, 역전파, 가중치 갱신과 검증을 관리한다. 실제 연산 원리는 직접 작성한 PyTorch 학습 루프와 같다.

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    eval_strategy="epoch",
    report_to="none",
)
```

| 인자 | 역할 |
| --- | --- |
| output_dir | 체크포인트 등 결과 저장 위치 |
| learning_rate | 옵티마이저의 업데이트 크기를 조절하는 학습률 |
| per_device_train_batch_size | 장치 한 개가 한 번에 처리하는 데이터 수 |
| num_train_epochs | 전체 학습 데이터의 반복 횟수 |
| eval_strategy | 검증을 실행할 주기 |
| report_to | 외부 실험 기록 서비스 연동 설정 |

`TrainingArguments`는 학습 설정 객체를 만든다. 이 설정과 학습·검증 데이터, 분류 모델, 배치 구성기, 평가 함수를 `Trainer`에 전달한 후 `train()`을 호출해야 실제 가중치 갱신이 시작된다.

### 2.7. 정확도와 학습 시간을 함께 평가하는 이유

정확도는 전체 정답 중 맞힌 비율이다. 그러나 클래스의 비율이 크게 차이 나면 정확도만으로 모델의 특성을 파악하기 어렵다. 특정 클래스를 기준으로 정밀도, 재현율, F1을 확인할 수 있다.

| 지표 | 계산 | 확인할 내용 |
| --- | --- | --- |
| Accuracy | (TP + TN) / 전체 | 전체 분류의 정확성 |
| Precision | TP / (TP + FP) | 긍정으로 판단한 것 중 실제 긍정의 비율 |
| Recall | TP / (TP + FN) | 실제 긍정 중 찾아낸 비율 |
| F1 | 2PR / (P + R) | 정밀도와 재현율의 조화평균 |

여기서 TP는 긍정을 긍정으로, TN은 부정을 부정으로 분류한 수다. FP는 부정을 긍정으로 잘못 분류한 수이고, FN은 긍정을 부정으로 잘못 분류한 수다.

```python
import numpy as np

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predicted = np.argmax(logits, axis=-1)
    accuracy = (predicted == labels).mean()
    return {"accuracy": float(accuracy)}
```

`compute_metrics()`는 평가 중 얻은 로짓과 정답을 받아 지표를 반환하는 함수다. `np.argmax()`로 클래스 번호를 선택하고 비교한 결과의 평균을 계산하면 정확도가 나온다. 네 개의 예측 중 세 개가 맞았다면 0.75다.

아래는 연결 구조를 보여주는 예시다. 모델, 검증 데이터 등은 먼저 준비해야 한다.

```python
from transformers import Trainer

trainer = Trainer(
    model=classification_model,
    args=args,
    train_dataset=train_tokenized,
    eval_dataset=valid_tokenized,
    data_collator=collator,
    compute_metrics=compute_metrics,
)
trainer.train()
```

학습률이나 에포크를 변경하면 검증 성능이 달라질 수 있다. 배치 길이를 조절하면 학습 시간과 메모리가 달라질 수 있다. 따라서 동일한 조건에서 하나의 변수를 변경하고 정확도와 실행 시간을 각각 기록해야 효과를 구분할 수 있다.

다음 과제 기록은 실제 한국어 영화 리뷰 분류에서 학습률과 버케팅을 조정한 결과다. 검증 정확도와 실행 시간을 비교하며 설정 변경의 효과를 확인한다.

## 이해 확인

### Hugging Face의 구성과 모델 입출력

- 모델의 체크포인트와 토크나이저가 일치해야 하는 이유는 무엇인가?
- AutoModel과 AutoModelForSequenceClassification의 출력은 어떻게 다른가?
- 패딩과 Truncation은 각각 어떤 문제를 해결하는가?
- (B, T, H) 형태의 텐서는 무엇을 의미하는가?
- Config로 새 모델을 생성하는 것과 from_pretrained()로 불러오는 것은 어떻게 다른가?

### 텍스트 분류의 학습과 평가

- 검증 데이터와 테스트 데이터를 분리하는 이유는 무엇인가?
- 토큰화와 동적 패딩은 각각 어떤 단계에서 수행하는가?
- 버케팅이 학습 속도를 높일 수 있는 이유는 무엇인가?
- 분류 로짓과 정답 라벨로 어떤 방식의 손실을 계산하는가?
- 학습 시간이 줄어들면서 정확도가 소폭 낮아지면 무엇을 기준으로 설정을 선택할 것인가?

[[04-LLM-기초/index|04 단원 목차]] · [전체 목차](https://yooongza.github.io/ai-study-notes/)

- 이전: [[04-LLM-기초/01-사전학습과-BERT|01. 사전학습과 BERT (Pretrain)]]
- 다음: [[04-LLM-기초/03-LLM의-지시학습과-정렬|03. LLM의 지시 학습과 정렬 (Human Alignment)]]

## 공개 참고 자료

- <https://huggingface.co/docs/transformers/main_classes/tokenizer>
- <https://huggingface.co/docs/transformers/model_doc/auto>
- <https://huggingface.co/docs/transformers/model_doc/bert>
- <https://huggingface.co/klue/bert-base>
- <https://huggingface.co/docs/datasets/en/process>
- <https://huggingface.co/docs/transformers/main_classes/data_collator>
- <https://huggingface.co/docs/transformers/main_classes/trainer>
- <https://github.com/e9t/nsmc>
