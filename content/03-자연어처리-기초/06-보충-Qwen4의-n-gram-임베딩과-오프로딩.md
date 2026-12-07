---
title: "GPT는 문맥을 읽는데, Qwen4는 왜 다시 n-gram을 쓸까?"
---

GPT에서 다음 토큰을 예측하는 흐름은 `토큰 ID → 임베딩 → 여러 디코더 블록 → 출력층`이다. Qwen4-35B-A3B에서 n-gram이 들어가는 곳은 두 번째 디코더 블록의 입구다. 첫 블록을 거친 토큰 벡터에 ‘바로 앞 토큰들과 함께 나타날 때의 특징’을 더한다. 이후 블록들은 그 특징과 앞 문맥을 함께 사용해 다음 토큰을 예측한다. [Qwen4 모델 카드](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [두 번째 블록의 연산 순서](https://github.com/huggingface/transformers/blob/de0b9ea10c6c6f15c4930a55f7649c9cec1cae87/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1522-L1573)

![[03-자연어처리-기초/assets/고전-3gram과-Qwen4-비교.png]]

## 1. 고전 n-gram은 앞에 같은 토큰이 나왔을 때 무엇이 뒤따랐는지 센다

다음 토큰을 예측하는 간단한 방법은 학습 자료에서 같은 문맥을 찾아 그다음에 나온 토큰의 비율을 세는 것이다. Trigram(3-gram)에서는 직전 두 토큰을 고정하고 세 번째 토큰을 예측한다. 토큰열을 A, B, C로 쓰면, 빈도로 추정한 확률은 다음과 같다.

$$
P(C\mid A,B) \approx \frac{\text{A, B, C가 연속해서 나온 횟수}}{\text{A, B가 연속해서 나온 횟수}}
$$

문장 앞부분의 주어나 주제가 달라도 끝의 두 토큰이 같으면 이 모델은 같은 확률을 낸다. 더 멀리 보려고 $n$을 키우면 정확히 같은 긴 토큰열을 학습 자료에서 다시 만나는 일이 드물어진다. 긴 조합의 빈도를 믿기 어려워 짧은 조합의 통계를 함께 쓰기도 한다. 여기서 해결하고 싶은 문제는 중요한 단서가 몇 토큰 앞에 있을지 미리 알 수 없다는 점이다. [Jurafsky·Martin, N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf)

## 2. Transformer의 Attention은 현재 위치에서 참고할 문맥을 계산한다

GPT의 causal self-attention(인과적 자기 어텐션)은 현재 토큰이 자기 위치와 그 앞의 위치들을 참고하도록 한다. 현재 위치의 벡터로 query(질의)를 만들고, 이를 각 위치의 key(키)와 비교해 가중치를 구한다. 그런 다음 각 위치의 value(값 벡터)에 그 가중치를 곱해 더한다. 멀리 있는 주어도 현재 위치에서 중요한 단서라면 큰 가중치를 받을 수 있다. 미래 토큰은 마스크로 가린다. [Attention Is All You Need, §3.2](https://arxiv.org/abs/1706.03762)

수업에서 만든 GPT의 연산 순서는 다음과 같다. `x`는 각 위치에서 지금까지 계산한 토큰 벡터다.

```text
token_embedding(ID) + position_embedding(위치) → x
x → GPTBlock [Self-Attention → 피드포워드 신경망] → 다음 블록들
  → lm_head(출력층) → 다음 토큰별 점수
```

Attention 덕분에 모델은 멀리 떨어진 단서를 연결할 수 있다. 자주 나오는 짧은 표현의 특징도 블록 안에서 학습할 수 있다. 여기서 다른 선택지가 생긴다. 짧은 표현에 대해서는 학습한 벡터를 바로 꺼내 주고, 블록은 그 벡터가 이번 문맥에서 어떤 의미인지 계산할 수 있다. [[03-자연어처리-기초/06-GPT와-다음-토큰-예측|GPT와 다음 토큰 예측]] · [Engram 논문, §2](https://arxiv.org/abs/2601.07372)

## 3. 오늘날의 n-gram은 학습한 벡터를 꺼내는 열쇠다

Embedding table(임베딩 표)의 각 행에는 학습으로 값을 정한 벡터가 들어 있다. 일반 토큰 임베딩과 n-gram 임베딩은 모두 행을 읽는다. 차이는 행 번호를 정하는 입력이다.

```text
일반 임베딩   현재 토큰 ID 하나 → 그 번호의 행 조회 → 토큰 벡터 → 모델 계산
n-gram 임베딩  연속한 토큰 ID 조합 → 해시로 행 번호 계산 → 행 조회 → 조합의 벡터 → 모델 계산
```

가령 ‘비밀번호 재설정’이 두 토큰 ID `(17, 42)`로 나뉜다고 하자. 일반 임베딩은 ‘재설정’ 자리에서 42번 행을 읽는다. Bigram(2-gram) 임베딩은 `(17, 42)`로 행 번호를 계산해 두 토큰이 함께 쓰일 때의 벡터를 읽는다. 반면 벡터 유사도 검색은 질문의 벡터와 문서 벡터가 얼마나 가까운지 비교하므로, 표현이 다른 ‘암호 초기화’ 안내문도 찾을 수 있다. 행 조회에서는 ID가 정해지는 순간 읽을 주소도 정해진다. 위 번호는 설명을 위해 정한 값이다. [Qwen4 행 조회 구현](https://github.com/huggingface/transformers/blob/de0b9ea10c6c6f15c4930a55f7649c9cec1cae87/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L865-L908) · [RAG 논문, §2](https://arxiv.org/abs/2005.11401)

네 모델이 공유하는 아이디어는 짧은 토큰 조합에 학습 가능한 벡터를 배정하는 것이다. 벡터를 어디서 더하고 문맥에 따라 얼마나 반영하는지가 다르다.

| 연구·모델 | 어떤 벡터를 어디에 넣는가 |
|---|---|
| ByteDance의 Over-Tokenized Transformer | Over-Encoding(입력 표현 확장)은 여러 길이의 토큰 조합으로 표를 조회한다. 각 벡터를 모델의 입력 차원으로 변환해 일반 토큰 임베딩과 합친 뒤 첫 블록에 넣는다. 토큰을 더 긴 한 단위로 합쳐 입력 길이를 줄일 필요가 없다. [논문 §3, 부록 알고리즘 1](https://arxiv.org/abs/2501.16975) |
| DeepSeek의 Engram | 표기에 따라 나뉜 토큰 ID를 정규화한 뒤, 짧은 조합마다 여러 해시로 행을 찾아 벡터를 이어 붙인다. 지정한 블록에서는 gate(게이트)가 현재 문맥과 조회한 벡터를 보고 반영할 양을 정한다. 저자들의 Engram-27B는 2층과 15층에 이 모듈을 배치했다. [논문 §2, §6.5](https://arxiv.org/abs/2601.07372) |
| Qwen3.8-Flash-Next | 현재 위치에서 끝나는 2-gram과 3-gram을 두 번째 블록 한 곳에 넣었다. 본체는 1,250억 파라미터이고 n-gram 표는 별도로 약 510억이다. Qwen 팀은 첫 블록이 계산하는 동안 필요한 행을 호스트 RAM에서 미리 가져올 수 있어 이 위치를 선택했다고 설명한다. [공식 저장소](https://github.com/QwenLM/Qwen3.8-Flash-Next) · [기술 보고서 §2.3](https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf) · [모델 카드](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| Qwen4-35B-A3B | 두 번째 블록에 2-gram과 3-gram 표를 쓰는 설계를 이어받았다. 본체는 약 350억, n-gram 표는 별도로 약 200억 파라미터다. 한 위치에서 2-gram으로 8개 행, 3-gram으로 8개 행을 읽는다. 각 행의 128개 값을 이어 붙이면 2,048차원 벡터가 된다. [공식 모델 카드](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [모델 설정](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) |

Qwen 팀은 Qwen3.8-Flash-Next의 설계 실험에서 MoE 전문가 수를 유지하고 n-gram 표만 키웠다. 표가 없을 때 1.585였던 손실은 표 크기를 기본 어휘의 20배에서 200배로 키우면서 1.553에서 1.526으로 낮아졌다. 지식·수학 등 개별 평가 점수는 표 크기에 따라 오르내렸다. 이 실험은 짧은 조합에 더 많은 가중치를 배정했을 때의 효과를 측정했다. [Qwen 팀 기술 보고서, 표 9](https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf)

### 내가 아는 GPT에 Qwen4의 표를 넣으면 어디인가?

![[03-자연어처리-기초/assets/GPT와-Qwen4의-블록-구조.png]]

수업에서 만든 GPT는 1층 출력을 그대로 2층에 보낸다. Qwen4는 같은 시점에 두 가지 정보를 모은다. 하나는 1층이 앞 문맥을 반영해 만든 현재 토큰의 벡터이고, 다른 하나는 현재 위치에서 끝나는 토큰 조합으로 표에서 꺼낸 벡터다. 그림의 초록색 화살표가 이 두 번째 경로다.

```text
현재 ID → 일반 임베딩 → 첫 번째 블록 → x
직전 두 ID와 현재 ID → 2·3-gram 행 조회 → 조합 벡터

두 번째 블록 입구에서 x에 조합 벡터의 정보를 더함
  ↓
두 번째 블록의 Attention → MoE → 나머지 블록들 → 출력층
```

고전 3-gram에서 세 번째 토큰은 예측할 대상이었다. Qwen4에서 3-gram의 세 토큰은 모두 이미 읽은 입력이다. 첫 블록의 출력과 조회한 벡터로 게이트 값을 구해 그 조합을 이번 문맥에 얼마나 반영할지 정한다. 그런 다음 가까운 위치의 신호를 섞는 짧은 합성곱을 거쳐 얻은 성분과 함께 `x`에 더한다. [게이트와 합성곱 구현](https://github.com/huggingface/transformers/blob/de0b9ea10c6c6f15c4930a55f7649c9cec1cae87/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L912-L990)

n-gram 표는 짧은 표현의 특징을 공급하고, Attention은 현재 입력의 문맥을 처리한다. Qwen4에서는 Gated DeltaNet이 앞 문맥을 상태에 누적하고, Qwen Sparse Attention이 현재 위치에서 참고할 과거 구간을 골라 읽는다. 마지막 출력층이 이렇게 모인 정보로 다음 토큰별 점수를 계산한다. [Qwen4 블록 구성](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## 4. n-gram 표는 일부 행을 읽고, MoE는 일부 전문가를 실행한다

Qwen4에서 모델을 크게 만드는 두 가지 방법은 토큰 하나를 처리할 때 서로 다른 비용을 낸다. Mixture of Experts(전문가 혼합, MoE)에서 전문가 하나는 입력 벡터를 변환하는 신경망이다. n-gram 표의 행 하나에는 이미 학습한 숫자가 들어 있다. [Qwen4 모델 카드](https://huggingface.co/Qwen/Qwen4-35B-A3B)

| 비용 | n-gram 임베딩 표 | MoE 전문가 |
|---|---|---|
| 토큰당 계산량 | 정해진 16개 행을 읽고 벡터를 결합한다. 행을 더 많이 저장해도 매번 읽는 행 수와 벡터 폭이 같으면 결합 계산은 거의 그대로다. | 라우터가 현재 토큰의 은닉 벡터를 보고 전문가 256개 중 8개를 고른다. 선택된 8개와 공유 전문가 1개가 실제로 행렬 곱셈을 수행한다. |
| 가중치 저장 공간 | 학습한 모든 행을 파일에 저장한다. 같은 정밀도에서 행 수를 늘리면 파일도 커진다. | 나중에 어떤 전문가가 선택될지 모르므로 전문가 전체의 가중치를 저장한다. |
| 실행 중 메모리 | 표 전체를 메모리에 올릴 수도 있고, 다른 곳에 둔 뒤 필요한 행만 가져올 수도 있다. 후자는 읽기 버퍼와 캐시를 쓴다. | 일반적인 GPU 배치에서는 다음 요청에도 바로 쓸 수 있게 전문가 가중치를 장치에 보관한다. 전문가를 오프로딩하면 선택 뒤에 해당 가중치를 가져오는 비용이 생긴다. |

따라서 모델 이름의 ‘A3B’는 토큰당 본체에서 활성화되는 약 30억 파라미터를 뜻한다. 모델 파일 전체의 크기나 실행에 필요한 메모리 용량을 뜻하는 숫자와는 단위부터 다르다. [Qwen4 공식 사양](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 오프로딩할 때 무엇이 어디로 이동하는가?

입력 ID가 정해지면 첫 블록을 실행하기 전에도 n-gram 행 번호를 계산할 수 있다. 이 성질을 이용하면 표 전체를 연산 장치에 두는 비용을 줄일 수 있다.

- 서버에서 Qwen 팀이 설명한 방식은 `호스트 RAM에 둔 표 → 필요한 행만 GPU로 전송 → 두 번째 블록에서 사용`이다. 비동기로 미리 읽으면 전송 시간과 첫 블록의 계산 시간이 겹친다. 이때 절약하는 자원은 GPU 메모리이고, 표를 담을 서버 RAM은 필요하다. [Qwen 공식 저장소](https://github.com/QwenLM/Qwen3.8-Flash-Next) · [기술 보고서 §2.3.1](https://github.com/QwenLM/Qwen4/blob/main/tech_report.pdf)
- Apple Silicon용 oMLX의 SSD 방식은 `SSD의 가중치 파일 → 필요한 행이 있는 페이지 → 통합 메모리의 버퍼 → 두 번째 블록`이다. oMLX는 가중치 파일을 읽기 전용으로 메모리에 매핑하고, 행 번호를 파일 안의 위치로 바꿔 해당 부분을 읽는다. 이미 메모리에 있는 페이지는 재사용한다. 양자화한 표는 선택한 행만 연산에 쓸 값으로 복원한다. 긴 입력을 나눠 처리할 때는 다음 구간의 행도 미리 읽을 수 있다. [oMLX의 파일 매핑·행 조회 구현](https://github.com/jundot/omlx/blob/3cd3ec7c1d8fa3ab833a22b1be8cc2b0b028db76/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py#L3628-L3749) · [미리 읽기와 복원 구현](https://github.com/jundot/omlx/blob/3cd3ec7c1d8fa3ab833a22b1be8cc2b0b028db76/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py#L4274-L4353)

oMLX용 oQ4e 양자화 모델 카드가 제시한 수치로 보면, SSD 오프로딩을 켰을 때 메모리에 상주시킬 가중치는 35.2 GB에서 22.4 GB로 줄어든다. 차이인 12.8 GB가 n-gram 표다. SSD에는 여전히 전체 모델 파일을 저장하며, 실행 중에는 여기에 문맥 캐시와 작업 버퍼용 메모리가 더 필요하다. 읽을 페이지가 캐시에 없으면 SSD에서 가져오는 시간도 든다. [mlx-community의 oQ4e 모델 카드](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e)

## 5. 지식 편집에서 ‘사실 하나를 추가한다’는 것은 무엇을 바꾸는가?

Qwen 모델을 공개한 뒤 별도 팀인 MubitLabs는 기본 모델이 답하지 못했던 기업 보안·정책 관련 사실 512개를 대상으로 지식 편집을 실험했다. 편집은 이미 존재하는 행의 벡터에 변화량을 더하는 방식이다. 같은 행을 다시 읽으면 달라진 벡터가 모델 안으로 들어가고, 출력층에서 목표 답의 점수가 달라질 수 있다. [MubitLabs 실험 카드](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512)

MubitLabs가 배포한 패치에는 기존 행 6,144개에 적용할 128차원 변화량과 해당 행 번호가 들어 있다. 또한 뒤쪽 네 층의 가중치 변화량(`tail_readout`)도 들어 있다. 따라서 아래 수치는 이 두 종류의 변경을 포함한 모델에서 측정한 결과다. [공개 패치 파일](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512/blob/393bac34f6563c453e3edd755ce9660a24c4ea2e/mubit_ngram_512_sparse_patch.safetensors)

| 사실 512개를 묻는 방법 | 기본 Qwen4 | MubitLabs 편집 후 |
|---|---:|---:|
| 기준 질문으로 물었을 때 | 0.0% | 100.0% (512/512) |
| 같은 사실을 학습 때 보지 않은 표현으로 물었을 때 | 0.0% | 90.5% |

표현을 바꿔 물으면 편집 후에도 회상률이 9.5%p 낮았다. 기존 답변에 미친 영향도 따로 볼 수 있다. MubitLabs가 점검한 무관한 질문 64개에서는 팀이 집계한 충돌이 0건이었지만, 다음 토큰의 점수는 최대 3.425만큼 달라졌다. 답변이 유지되는 것과 내부 점수가 그대로인 것은 서로 다른 측정 항목이다. [MubitLabs의 512개 사실 평가표](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512)

| 방식 | 무엇을 바꾸는가 | 답변 근거를 확인할 수 있는가 | 기존 답변에는 어떤 영향이 생기는가 |
|---|---|---|---|
| RAG(검색 증강 생성) | 외부 문서와 검색 색인을 갱신한다. 질문할 때 찾은 문단을 모델 입력에 붙인다. | 검색 기록이나 인용을 남기면 원문과 답을 대조할 수 있다. | 새 문서가 검색 결과에 들어오면 기존 질문에도 다른 문단이 제공되어 답이 달라질 수 있다. 기본 모델 가중치는 그대로다. [RAG 논문](https://arxiv.org/abs/2005.11401) |
| LoRA(저랭크 적응) | 기본 가중치를 고정하고, 지정한 층의 계산에 더할 작은 행렬들을 학습한다. | 어댑터 버전은 확인할 수 있다. 어느 문장이 답의 근거인지는 가중치에서 직접 읽을 수 없다. | 어댑터를 켜면 같은 층을 지나는 다른 질문의 출력도 달라질 수 있다. [LoRA 논문](https://arxiv.org/abs/2106.09685) |
| n-gram 편집 | 특정 ID 조합이 읽는 기존 행의 값을 수정한다. MubitLabs 패치에는 뒤쪽 층의 변경도 포함된다. | 바꾼 행과 수치는 추적할 수 있다. 행에 든 벡터에서 근거 문서를 읽을 수는 없다. | 같은 조합을 쓰거나 해시가 겹쳐 같은 행을 읽는 다른 표현에도 변경이 전달될 수 있다. 뒤쪽 층의 변경은 다른 입력에도 작용할 수 있다. [MubitLabs 실험과 패치](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512) |

MubitLabs가 공개한 표에는 같은 512개 사실로 RAG와 LoRA를 각각 평가한 결과가 없다. 세 방식에서 직접 비교할 수 있는 것은 변경 대상과 근거 추적 방식이고, 위의 100.0%와 90.5%는 MubitLabs 편집 모델의 질문 유형별 회상률이다.

## 세 줄 요약

고전 n-gram은 직전 토큰 조합 뒤에 무엇이 몇 번 나왔는지 세어 다음 토큰의 확률을 구했다.\
Qwen4의 n-gram은 현재 위치에서 끝나는 짧은 조합을 열쇠로 써서, 학습한 벡터를 두 번째 블록에 공급한다.\
Qwen4는 그 벡터와 앞 문맥을 함께 사용해 예측하며, 행 주소를 미리 알 수 있어 큰 표를 RAM이나 SSD에 두고 필요한 부분만 읽을 수 있다.
