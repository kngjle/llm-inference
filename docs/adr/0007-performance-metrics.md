# ADR-0007: Performance Metrics

**Status:** Accepted

## Context

기존 performance 평가는 단일 `tokens/sec` 메트릭만 제공하여 TTFT, ITL, throughput 등 업계 표준 LLM 벤치마크 메트릭이 부재했음. KV cache 등 성능 최적화 전후 비교가 어려웠음.

## Decision

### 변경된 메트릭

| 메트릭 | 설명 | 단위 |
|--------|------|------|
| TTFT | Time-to-First-Token, 첫 토큰 생성까지 시간 | ms |
| ITL avg/P50/P90/P99 | Inter-Token Latency, 토큰 간 지연 분포 (첫 토큰 제외) | ms |
| output tokens/s | 생성 throughput | tok/s |
| total tokens/s | prompt + 생성 전체 throughput | tok/s |
| request latency | end-to-end 요청 시간 | ms |

### 측정 방식

- `LLM.generate_stream()` 활용 (추론 엔진 코드 수정 없음)
- 첫 yield까지 시간 = TTFT, yield 간 간격 = ITL
- yield 횟수 = 생성된 토큰 수 (재-tokenize 불필요)
- 단일 prompt (100 tokens 기본, `--prompt-tokens`으로 변경 가능)
- 3회 warmup + 5회 측정 (`--num-warmup`, `--num-runs`로 변경 가능)

### 출력 스키마

```json
{
  "ttft_ms": 53.4,
  "request_latency_ms": 2891.9,
  "itl_ms": { "avg": 57.9, "p50": 57.1, "p90": 67.5, "p99": 71.2 },
  "output_tokens_per_sec": 17.6,
  "total_tokens_per_sec": 51.9
}
```

## Consequences

### 장점
- GuideLLM 등 업계 표준 메트릭과 호환
- 추론 엔진 코드 수정 없이 `generate_stream()`만으로 계측
- KV cache 개선 효과를 ITL 분포로 명확히 검증 가능
- CLI로 prompt 길이, warmup, runs 등 세부 조정 가능

### 단점
- `generate_stream()`의 detokenization 오버헤드가 ITL에 포함됨
- 단일 요청만 측정, 동시 요청/부하 테스트 불가 (추후 별도 도구 필요)
- LLM quality(MMLU, GSM8K 등)는 측정 불가

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| profile hooks in llm.py | 추론 코드를 측정 목적으로 오염시킴 |
| monkey-patching model.forward | 관리 복잡성 대비 이점 미미 |
| pytest-benchmark | TTFT/ITL 분리 측정 불가 |
