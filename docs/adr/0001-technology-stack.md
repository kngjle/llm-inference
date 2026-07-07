# ADR-0001: Technology Stack

**Status:** Accepted

## Context

LLM 추론 엔진을 개발하기 위해 기술 스택을 결정해야 합니다.
선택지는 크게 세 가지가 있습니다:
1. HuggingFace `transformers`를 그대로 사용
2. 순수 NumPy로 모든 것을 직접 구현 (picoGPT 스타일)
3. PyTorch를 텐서 백엔드로 사용하되 모델은 직접 구현

## Decision

### Python + PyTorch (텐서 백엔드)

PyTorch를 텐서 연산 라이브러리로 사용합니다.
`nn.Module`을 통해 모델 파라미터를 관리하고, `torch.Tensor`로 연산합니다.
`transformers`는 사용하지 않고 모델 아키텍처를 직접 구현합니다.

선택 이유:
- **교육적 목적**: 모델 내부 구조를 직접 구현하여 깊이 이해
- **경량성**: `transformers`는 300MB+의 무거운 의존성, 우리는 `torch`만 있으면 동작
- **자유도**: forward pass, caching, batching 등을 자유롭게 최적화 가능
- **PyTorch 생태계**: GPU(MPS/CUDA) 전환 용이, 풍부한 디버깅 도구

### HuggingFace Hub 연동

`huggingface_hub` 라이브러리를 통해 HuggingFace Hub에서 직접 모델을 다운로드합니다.
`config.json`을 파싱하여 모델 하이퍼파라미터를 자동으로 구성하고,
`safetensors` 포맷으로 가중치를 안전하게 로딩합니다.

이를 통해 `transformers` 없이도 HuggingFace에 공개된 모델을 직접 사용할 수 있습니다.

### uv 프로젝트 관리

`uv`를 패키지 매니저로 사용합니다:
- Python 버전 관리 및 가상환경 생성
- 의존성 설치 및 동기화 (`uv sync`)
- 스크립트 실행 (`uv run`)

### 하드웨어

현재는 CPU에서 동작합니다 (가중치 로딩 및 입력 텐서 모두 CPU).
추후 `torch.cuda.is_available()`, `torch.backends.mps.is_available()`으로
디바이스를 자동 선택할 예정입니다.

## Consequences

### 장점
- `transformers` 의존성 불필요 (설치 용량 300MB+ 절약)
- 전체 코드베이스 이해 및 수정 가능
- GPU 전환이 용이한 구조
- 모델 아키텍처에 대한 깊은 이해

### 단점
- 새로운 모델 아키텍처를 직접 구현해야 함 (개발 비용)
- PyTorch 설치 필요 (CPU only는 약 100MB)

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| HuggingFace `transformers` | Black box, 무거운 의존성, 교육적 가치 낮음 |
| 순수 NumPy (picoGPT) | 느린 속도, PyTorch 최적화(MKL/Accelerate) 활용 불가 |
| 순수 Python | 너무 느림, 실용적이지 않음 |
