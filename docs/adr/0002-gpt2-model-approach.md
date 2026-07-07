# ADR-0002: GPT-2 Model Approach

**Status:** Accepted

## Context

첫 번째 지원 모델을 선택하고, HuggingFace의 GPT-2 가중치를 로드하기 위한
구체적인 방식을 결정해야 합니다.

## Decision

### 첫 모델: GPT-2 Small (124M)

GPT-2를 첫 모델로 선택한 이유:
- **단순한 아키텍처**: Learned Positional Embedding, GELU, LayerNorm, Multi-Head Attention.
  RoPE, SwiGLU, GQA 등 현대 모델의 부가 개념 없이 핵심 트랜스포머에 집중 가능
- **가벼운 가중치**: 548MB로 다운로드 및 CPU 실행 부담이 적음
- **검증된 구현**: picoGPT, nanoGPT 등 참고할 교육용 구현체가 풍부
- **명확한 확장 경로**: GPT-2 → LLaMA 순서로 학습하면 기본기(Attention, FFN, Norm)와
  현대 기술(RoPE, SwiGLU, GQA)을 단계적으로 습득 가능

### 토크나이저: tiktoken

OpenAI의 `tiktoken`을 사용합니다:
- GPT-2의 BPE(Byte Pair Encoding)를 기본 지원
- Rust 기반으로 빠른 속도
- `transformers` 의존성 없이 독립적으로 사용 가능
- 향후 직접 BPE 구현으로 교체 가능

### 가중치 변환: Conv1D → nn.Linear

HuggingFace GPT-2는 Conv1D 레이어(가중치形状 `[in, out]`)를 사용하지만,
PyTorch 표준 `nn.Linear`(가중치形状 `[out, in]`)로 변환하여 로드합니다:

```python
# Conv1D: y = x @ W + b          (W shape: [in, out])
# nn.Linear: y = x @ W.T + b      (W shape: [out, in])
# 변환: W_linear = W_conv1d.T
```

### config.json 연동

하드코딩 대신 HuggingFace 저장소의 `config.json`을 직접 파싱하여
모델 설정을 자동으로 구성합니다. 이를 통해 GPT-2 Small뿐만 아니라
Medium/Large/XL도 `--model` 옵션만으로 실행 가능합니다.

## Consequences

### 장점
- GPT-2 Small/Medium/Large/XL을 동일한 코드로 실행 가능
- config.json 기반 자동 설정으로 모델 추가 용이
- tiktoken으로 빠르고 간단한 토크나이징
- Conv1D 변환으로 PyTorch 표준 API 사용

### 단점
- tiktoken은 GPT-2 계열 이외의 모델(LLaMA 등)에서는 직접 사용 불가
  (향후 SentencePiece 등 추가 필요)
- config.json 필드명이 모델 아키텍처마다 다를 수 있어 대응 필요

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| LLaMA 첫 모델 | 가중치 2.2GB로 CPU 부담, RoPE/SwiGLU/GQA 등 부가 개념이 학습을 방해함 |
| 직접 BPE 구현 | tiktoken으로 대체 가능, 구현 복잡도 대비 이점 없음 |
| nn.Linear 대신 Conv1D 그대로 사용 | PyTorch 비표준, 다른 모델(LLaMA 등)은 Conv1D를 사용하지 않음 |
