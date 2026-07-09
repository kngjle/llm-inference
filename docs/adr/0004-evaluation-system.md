# ADR-0004: Evaluation System

**Status:** Accepted

## Context

추론 엔진을 점진적으로 개발할 때, 변경 후 회귀 감지와 개선 효과 측정이 필요합니다.

초기에는 평가 도구가 전혀 없어서 변경의 영향(정확성/성능/자원)을 정량적으로 확인할 수 없었습니다. 기존 LLM 평가 도구(infer-check, NVIDIA GenAI-Perf, GuideLLM 등)는 HTTP 서빙 환경을 전제로 하여, 현재의 from-scratch PyTorch 라이브러리 형태에는 적용할 수 없었습니다.

## Decision

### 자체 평가 도구 구현

`eval/` 디렉토리에 자체 평가 도구를 구현합니다. 각 평가는 System-level (E2E) 메트릭을 우선 측정하고, 필요 시 세부 분석으로 확장할 수 있는 Top-down 구조로 설계합니다.

### 세 가지 평가 기준

| 평가 | E2E 메트릭 | 측정 방식 |
|------|-----------|-----------|
| correctness | Output match rate | Golden 파일과 생성 결과 문자열 비교 |
| performance | tokens/sec | time.perf_counter 전체 시간 측정, 3회 평균 |
| efficiency | Peak memory (MB) | resource.getrusage (OS-level RSS) |

### Correctness: Golden Value 비교

- Greedy decoding (temperature=0)으로 결정론적 출력 보장
- 기준 출력(golden)은 `eval/golden/<model>.json`에 저장
- golden 갱신은 `--update-golden` 플래그로 명시적 수행
- golden도 git으로 관리되어, commit 간 회귀 추적 가능

### 구조

```
eval/
├── run.py              # 통합 실행기
├── correctness.py      # 정확성 평가
├── performance.py      # 성능 평가
├── efficiency.py       # 자원 효율성 평가
└── golden/
    └── gpt2.json       # 기준 출력
```

### 사용법

```bash
# 전체 평가
uv run python -m eval.run --model gpt2

# golden 갱신
uv run python -m eval.run --model gpt2 --update-golden
```

## Consequences

### 장점
- 외부 의존성 없음 (모두 Python 표준 라이브러리 + 엔진 자체)
- 엔진 내부 텐서(logits, hidden states)에 직접 접근 가능하여 레이어 단위 디버깅 가능
- CLI 한 줄로 실행 가능, CI 통합 용이
- golden이 git으로 관리되어 commit 간 비교로 회귀 즉시 감지

### 단점
- reference(HuggingFace Transformers)와의 직접 비교는 별도 옵션 필요
- golden 갱신을 잊으면 false positive 발생 (정확성 0%로 잘못 표시)
- HTTP 서빙 환경이 필요한 테스트(동시성, KV cache stress 등)는 불가

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| infer-check | HTTP 서빙 전제. 현재 라이브러리 형태에 부적합 |
| NVIDIA GenAI-Perf | CUDA GPU + HTTP 서빙 전제. CPU 환경에 부적합 |
| pytest-benchmark | 성능 측정은 가능하나 correctness golden 비교 불가 |
| lm-evaluation-harness | 모델 품질(accuracy) 평가 도구. 엔진 자체의 정확성/성능 평가에 부적합 |
