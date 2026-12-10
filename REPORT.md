# REPORT — mini GPT LLM 구현

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| (작성 필요) | (작성 필요) | (작성 필요) | (작성 필요) 예: 각자 구현 후 테스트 통과 코드를 서로 리뷰 |

---

## 1. 전체 흐름

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

문장을 UTF-8 byte로 바꾸고(byte 값 + 4가 token ID, 0~3은 특수 token), BPE로 자주 붙어 나오는 byte 쌍을 하나의 token으로 합칩니다. 예를 들어 '한글'은 6 byte(token 6개)였다가 BPE 후 `[296, 238, 188, 132]` 4개가 되었습니다. 이 token 열을 길이 T 창으로 잘라, input은 `[i : i+T]`, target은 한 칸 밀린 `[i+1 : i+1+T]`로 만듭니다.

모델 안에서는 token embedding과 position embedding을 더해 (B, T, C)를 만들고, TransformerBlock을 N번 통과시킵니다. Block 안의 causal multi-head attention은 head마다 (T, T) weight를 만들어 **과거 token끼리만** 정보를 섞고, FeedForward는 각 위치를 독립적으로 변환합니다. 마지막에 final_norm과 out_head를 지나 위치마다 vocab 크기(V)의 logits가 나옵니다.

사전 학습에서는 이 logits와 target으로 cross entropy를 계산하고, 생성할 때는 마지막 위치 logits에서 다음 token을 골라 이어 붙입니다. 감성 분류에서는 out_head를 (C → 2) Linear로 바꾸고, padding이 아닌 마지막 위치의 logits (B, 2)만 사용합니다.

Smoke 설정의 실제 shape trace(batch=2, seq_len=8)는 다음과 같았습니다.

```text
input ids (2, 8) -> tok_emb (2, 8, 64) + pos_emb (8, 64) -> trf_blocks[0..1] (2, 8, 64)
-> final_norm (2, 8, 64) -> out_head(logits) (2, 8, 300)    파라미터 수 140,160
```

---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts`: `zip(ids, ids[1:])`로 인접 쌍을 돌며 dict에 횟수를 셉니다.
- `merge_pair`: 왼쪽부터 훑다가 쌍이 맞으면 `new_id`를 넣고 **두 칸** 건너뜁니다. `i+1 < len(ids)` 검사로 마지막 원소에서 범위를 넘지 않게 했고, 입력을 직접 고치지 않고 새 리스트를 반환합니다. `[1,1,1]`처럼 겹치는 경우 앞의 쌍만 합쳐져야 해서, 한 칸씩 이동하면 틀립니다.
- `train` 병합 루프에서 판단한 점
  - 가장 많이 나온 쌍을 고를 때 **횟수가 같으면 결과가 실행마다 달라지지 않도록** `max(counts, key=lambda p: (counts[p], -p[0], -p[1]))`로 ID가 작은 쌍을 우선했습니다.
  - 더 셀 쌍이 없거나 최다 횟수가 2 미만이면 멈춥니다. 한 번만 나온 쌍은 합쳐도 압축 효과가 없기 때문입니다.
  - 새 token의 bytes는 두 token의 bytes를 이어 붙인 것이고, `id_to_token`, `token_to_id`, `merges`에 모두 기록해야 encode/decode가 같은 규칙을 씁니다.
- 틀리기 쉬운 부분: merge token이 '한' 같은 글자 경계와 맞지 않을 수 있습니다(`b'\xec\x9d'`처럼 글자 중간에서 끊긴 token). 그래도 decode는 byte를 모두 이은 뒤 UTF-8로 풀기 때문에 원문이 복원됩니다(round-trip OK).

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- 루프 범위를 `range(0, len(token_ids) - max_length, stride)`로 잡았습니다. target이 input보다 한 칸 더 필요하므로, 마지막 시작 위치 i에서도 `i + max_length` 위치의 token이 있어야 하기 때문입니다.
- 첫 batch에서 `input[1:] == target[:-1]`가 True인 것을 확인했습니다.
- position embedding을 더하면 같은 token(ID 7)이라도 위치가 다르면 벡터가 달라지는 것도 확인했습니다(False가 정상).

### 2.3 Attention (single-head, causal multi-head)

- `scaled_dot_product_attention`
  - score는 `queries @ keys.transpose(-2, -1)`로, **뒤에서부터 축을 지정**해서 (B, T, D)와 Day 5의 (B, H, T, D) 입력 모두에 그대로 쓸 수 있게 했습니다.
  - mask는 **True가 미래(가릴 위치)** 라는 규칙으로 `masked_fill(mask, -inf)`를 softmax 전에 적용합니다. True/False를 반대로 쓰면 미래만 보게 됩니다.
  - `sqrt(D)`로 나누고 softmax는 마지막 축(dim=-1)에 적용해 행 합이 1이 됩니다. D=64 실험에서 scaling이 없으면 softmax가 `[0, 0, 0.873, 0, 0.127]`처럼 한쪽으로 쏠리고, scaling하면 `[0.129, 0.102, 0.365, 0.117, 0.287]`로 고르게 퍼졌습니다.
  - dropout은 weight에만 적용하고, 반환하는 attn_weights는 dropout 전 값입니다.
- `MultiHeadAttention.forward`
  - (B, T, d_out)을 바로 (B, H, T, D)로 view하면 서로 다른 token의 feature가 섞이므로, `view(B, T, H, D)` 후 `transpose(1, 2)`로 head 축을 앞으로 옮겼습니다.
  - 생성자의 mask buffer는 context_length 크기이므로 `[:T, :T]`로 잘라 bool로 넘깁니다.
  - 합칠 때는 `transpose(1, 2)` 후 `contiguous()`를 거쳐 view했습니다. 노트북 실험에서 transpose한 tensor는 `is_contiguous: False`였고, 바로 view하면 RuntimeError가 났습니다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- `LayerNorm`: batch가 아니라 **마지막 feature 축**(dim=-1)으로 평균·분산을 구합니다. `nn.LayerNorm`과 값을 맞추기 위해 `unbiased=False`를 썼고, 결과가 일치(True)했습니다.
- `FeedForward`: `Linear(C, 4C) -> GELU -> Linear(4C, C)`. GELU를 빼면 두 Linear가 하나의 선형 변환이 되어 버립니다.
- `TransformerBlock`: pre-LN 구조로 `norm -> att -> dropout -> + shortcut`, `norm -> ff -> dropout -> + shortcut`을 두 번 합니다. shortcut은 각 경로에 들어가기 **직전**의 x로 보관해야 합니다.
  - 노트북 실험: FFN은 위치 1~3의 출력이 같았고(True), MHA는 달랐습니다(False). token 사이 정보를 섞는 건 attention뿐이라는 것을 확인했습니다.
- `GPTModel.forward`: `torch.arange(T, device=in_idx.device)`로 position index를 **입력과 같은 device**에 만들었습니다(MPS에서 실행).
- `calc_loss_batch`: logits (B, T, V)를 `flatten(0, 1)`로 (B·T, V), target을 (B·T,)로 펼쳐 `cross_entropy`에 넘겼습니다. 펼치는 순서가 다르면 token과 정답이 어긋납니다.
- `generate_text_simple`: 매 step마다 `idx[:, -context_size:]`로 context window만 잘라 넣고, 마지막 위치 logits에서 argmax로 다음 token을 골라 이어 붙입니다. `torch.no_grad()`로 감쌌습니다. Smoke에서 길이 4 → 44로 늘어나는 것을 확인했습니다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- `prepare_for_classification`: 모든 parameter를 먼저 얼린 뒤 out_head를 `Linear(C, 2)`로 교체하고(새 Linear는 기본으로 학습 가능), 마지막 TransformerBlock과 final_norm만 다시 학습 가능하게 열었습니다. Light 기준 학습 parameter는 198,402 / 전체 532,482개였습니다.
- `last_token_logits`: 샘플마다 non-pad token 수를 세서 `-1`한 위치를 마지막 유효 위치로 씁니다. padding이 오른쪽에 붙어 있다는 전제에 의존하고, 전부 pad인 샘플은 `clamp(min=0)`으로 위치 0을 씁니다.
  - 교재처럼 `[:, -1, :]`를 쓰면 padding 자리를 읽게 됩니다. 같은 문장에 pad를 2개/8개 붙여 비교했더니 내 구현은 결과가 같았고(True), `[:, -1, :]`는 달랐습니다(False).

---

## 3. 검증 결과

- 전체 테스트 결과 (`selfcheck()` 전체): **84 passed**
  - Day별: BPE 17, Dataset 6, attention_practice 10, attention 12, model+train 28, finetune 11
- 초기 loss와 `ln(vocab_size)` 비교: **5.741 vs 5.704** (Smoke, vocab 300). 학습 전에는 모든 token을 거의 같은 확률로 예측하므로 `-ln(1/300)`과 비슷해야 합니다.
- causal mask 확인:
  - `causal_mask=True`의 head 0 attention matrix는 상삼각이 모두 0이었고, `False`일 때는 미래 위치에도 weight가 있었습니다.
  - 입력 x의 5번 이후 token만 바꿨을 때 0~4번 위치의 MHA 출력이 그대로였습니다(`allclose` True).
- tiny-batch overfit: 초기 loss **5.850 -> 최종 loss 0.0030 (200 step)**, Smoke 설정, batch (2, 8), AdamW lr 3e-3

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | 완료 (BPE 직접 학습, 5,000자) | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch × 160) | 완료 (제공 vocab, 100,000자) | 7.094 -> 5.458 | 7.063 -> 5.633 |
| Basic | 3000 | 128 | - | - | 실행하지 않음 (`RUN_BASIC = False`) | - | - |

- Basic을 실행하지 않은 이유: (작성 필요) 예: 시간/환경 문제 등
- 실행 환경: 로컬 Mac, Apple GPU(MPS), Python 3.12, PyTorch 2.15. Light 사전 학습은 약 6초 걸렸습니다.
- loss curve: `data/loss_smoke.png`, `data/loss_light.png` (작성 필요) 이미지 첨부
- 완료한 가장 큰 규모(Light)의 생성 예시
  - prompt: `이 영화는`, greedy
  - 1 epoch 후: `이 영화는이는이는이이는이는이는...` (같은 token 반복)
  - 5 epoch 후: `이 영화는건가 있는 ㅇ� 정말 개도 아쉬이 없는거지않는 OOO�이 있는 ...`
  - 관찰: 반복만 하던 출력이 '정말', 'ㅋㅋ', '아깝다'처럼 리뷰에 자주 나오는 표현으로 바뀌었습니다. 문법은 아직 맞지 않고, `�`는 BPE token이 한글 글자 중간에서 끊겨서 생성된 byte가 UTF-8로 완성되지 않은 경우입니다.
  - (선택 심화) temperature 0.4 / top-k 10으로도 생성해 비교했습니다.
- 감성 분류 실행 조건: Light backbone(`light_ckpt.pth`), train 4,000개 / val 800개, max_length = context_length 64, 3 epoch, AdamW lr 5e-4
- 감성 분류 loss, 관찰 정확도, 예측 예시
  - loss: train 0.865 -> 0.549, val 0.812 -> 0.690
  - 정확도 (epoch 3): train 77.50%, val 59.69%
  - 비교: 같은 루프를 Smoke backbone(2,000개, 2 epoch)으로 돌리면 val 49.69%로 거의 찍는 수준이었습니다. 사전 학습을 더 한 backbone에서 분류 성능이 나아졌습니다.
  - 예측 예시
    - 정답 긍정 / 예측 긍정: "이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!!"
    - 정답 부정 / 예측 부정: "블랙 코미디가 싫어요."
    - 정답 부정 / 예측 긍정: "개재미없다. 감독의 연출력의 한계"
  - train 정확도는 오르는데 val loss는 0.68~0.74 사이에서 오르내려서, 데이터가 적어 과적합이 시작된 것으로 봤습니다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| 예) `RuntimeError: view size is not compatible with input tensor's size and stride` | (2, 3, 4, 5) tensor를 `transpose(1, 2)` 후 `view` | `is_contiguous: False` | transpose는 stride만 바꾸고 메모리를 다시 배치하지 않음 | `contiguous()` 후 view → (2, 4, 15), test_attention 12 passed |
| (작성 필요) | | | | |

---

## 6. 참고와 AI 사용

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 | 2~5장 구조와 변수 이름(`attn_scores`, `context_vec` 등)을 따라 구현 | 각 Day의 TODO 설명과 테스트 실패 메시지부터 확인 | Day별 pytest와 selfcheck 통과 |
| AI (Claude) | 개념 질문(attention scaling, LayerNorm 축, padding 위치 등)과 REPORT 문장 정리 | 코드는 직접 구현하고 노트북을 직접 실행 | 설명을 노트북 실험(mask 전후 비교, overfit, padding 비교)으로 확인하고, 보고서의 숫자를 노트북 출력과 대조 |
| (작성 필요) HINTS.md / 동료 | | | |

---

## 7. 회고

- 이해한 개념: (예: selfcheck 질문 중 코드 없이 설명할 수 있게 된 것)
- 남은 질문: (예: Light val loss가 왜 이 정도에서 멈췄는지, 분류 정확도를 더 올리려면?)
- 다시 구현할 때 확인할 것: (예: mask True/False 규칙, flatten 순서, padding 위치)
