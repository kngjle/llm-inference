# ADR-0010: LLaMA Model Approach

**Status:** Accepted

## Context

GPT-2(ADR-0002) 이후 두 번째 모델로 LLaMA 계열을 지원해야 합니다.
LLaMA는 GPT-2와 다른 현대 트랜스포머 개념(RMSNorm, RoPE, GQA, SwiGLU)을 사용하며,
토크나이저 형식이 tiktoken(GPT-2 전용)과 호환되지 않습니다.

이를 지원하기 위해 다음을 결정해야 합니다:

- LLaMA 아키텍처를 어디에 어떻게 추가할 것인가
- GPT-2와 공통 부분(모델 로딩, 디스패치)을 어떻게 구조화할 것인가
- 토크나이저를 어떻게 처리할 것인가

## Decision

### 첫 LLaMA 모델: Llama 3.2 1B (Base)

`meta-llama/Llama-3.2-1B`를 첫 LLaMA 모델로 지원합니다.

- 16 layers, hidden 2048, 32 heads, GQA(8 kv-heads), head_dim 64, intermediate 8192
- RoPE (llama3 스케일링, theta 500000, factor 32), RMSNorm, SwiGLU, tie_word_embeddings
- vocab 128256, max_position_embeddings 131072, 단일 `model.safetensors`

### 모델 레지스트리 도입

`models/` 디렉토리에 아키텍처별 모델 클래스를 두고,
`config.json`의 `model_type`으로 디스패치하는 레지스트리를 사용합니다.

```
src/llm_inference/models/
├── __init__.py   # MODEL_REGISTRY = {"gpt2": ..., "llama": ...}
├── gpt2.py       # GPT2Model (기존 model.py에서 이동)
└── llama.py      # LLaMAModel
```

- `LLM.__init__`에서 `config_dict["model_type"]`로 레지스트리 조회 후 모델 클래스 선택
- 기존 `model.py`, `weight_loader.py`는 제거하고 가중치 로딩을 각 모델의
  `load_weights(self, repo_id)` 메서드로 이동
- GPT-2 레지스트리 등록 유지 → 기존 동작 보존

### LLaMA 구현 포인트

- **RMSNorm**: GPT-2의 LayerNorm과 다른 정규화, `rms_norm_eps` 사용
- **RoPE**: Llama 3 스케일링을 transformers `_compute_llama3_parameters` 수식과 동일하게 구현
  (freq 도메인, smooth 전환)
- **RoPE 회전 관례**: complex interleaved가 아니라 transformers `rotate_half`(half-split) 관례 사용
- **GQA**: kv-heads를 반복 확장하여 attention 계산
- **Tied embedding**: 별도 `lm_head` 없이 `logits = h @ embed_tokens.weight.T`

### 토크나이저: transformers AutoTokenizer

LLaMA는 tiktoken이 지원하지 않는 토크나이저 형식(`tokenizer.json`, BPE)을 사용하므로,
`transformers.AutoTokenizer.from_pretrained(repo_id)`로 교체합니다.

- GPT-2와 LLaMA 모두 동일한 AutoTokenizer 인터페이스로 처리
- `tokenizer.py`(tiktoken 래퍼) 삭제
- `transformers>=4.50.0`를 runtime 의존성으로 승격 (토크나이저 용도로만 사용, 모델 구현은 자체 유지)

## Consequences

### 장점

- `model_type` 기반 레지스트리로 새 아키텍처 추가가 용이해짐
- AutoTokenizer로 GPT-2/LLaMA 등 다양한 토크나이저 형식을 코드 변경 없이 처리
- ADR-0002의 단점("tiktoken은 GPT-2 계열 이외 모델에서 사용 불가") 해소
- correctness: LLaMA 5/5 (100%), GPT-2 5/5 (100%) 유지

### 단점

- `transformers`가 runtime 의존성으로 추가됨 (토크나이저에만 사용하므로 모델 forward의 자체 구현 원칙은 유지)
- LLaMA 가중치(약 2.4GB) 로드로 GPT-2 대비 메모리/시간 증가
- RoPE 스케일링 등 구현이 transformers와 수치적으로 일치해야 correctness 보장 (버전 변경 시 golden 재생성 필요 가능성)

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| LLaMA를 별도 로딩 경로로 추가 | GPT-2와 디스패치/로딩 로직 중복, 구조 비대 |
| tiktoken 유지 | LLaMA의 tokenizer.json BPE 형식과 비호환 (ADR-0002 단점) |
| SentencePiece 등 자체 토크나이저 구현 | 복잡도 대비 이점 없음, AutoTokenizer가 동일 기능 제공 |
| complex interleaved RoPE 관례 사용 | transformers `rotate_half`와 불일치 → 로짓 불일치 (attention diff ~0.1) |
