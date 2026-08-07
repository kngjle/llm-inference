# ADR-0011: KV Cache (GPT-2, LLaMA)

**Status:** Accepted

## Context

autoregressive 생성 루프(`llm.py`)가 매 토큰마다 전체 시퀀스로 full forward를 반복하여
decode step이 O(N²)로 수행됨. LLaMA 3.2 1B 기준 baseline 성능은
ITL avg 100.9ms, output 10.1 tok/s에 그쳤음.

attention의 K/V는 이전 토큰들이 동일하므로 매 step 재계산할 필요가 없음.
이를 캐시하면 decode step의 연산량이 토큰 1개 forward로 축소되어 대략 O(N)이 됨.

## Decision

### KV cache 구현

- **호출별 캐시 객체**: 공통 생성 루프 `_iter_tokens`가 `model.new_cache(max_len)`으로
  레이어별 `(k_cache, v_cache)` 텐서 리스트를 생성해 `model.forward(input_ids, start_pos, cache)`에 전달.
  모델 내부 버퍼가 아니라 호출별 객체이므로 동시 요청 시 캐시 오염이 없음 (concurrency-safe).
- **동적 할당**: LLaMA 3.2는 `max_position_embeddings=131072`로 전체 preallocate 시 ~8.6GB(fp32).
  따라서 `min(max_seq_len, prompt_len + max_tokens + 1)`만큼만 할당.
- **prefill/decode 2단계**:
  - prefill: 전체 프롬프트 1회 forward(`start_pos=0`), causal mask 적용, K/V를 캐시에 저장.
  - decode: 새 토큰 1개만 forward(`start_pos=새 토큰 위치(시퀀스 길이-1)`), K/V를 캐시에 저장하고
    `k_cache[:cur_len]` 전체를 attention에 사용. `T=1`이므로 mask 불필요.
- **아키텍처별 위치 인코딩**:
  - GPT-2: 학습된 절대 위치 임베딩 `wpe`를 `start_pos`로 인덱싱. 캐시는 `n_head` 전체 저장
    (full attention, repeat_interleave 불필요). `start_pos + T <= n_positions`(1024) 가드.
  - LLaMA: RoPE `freqs_cis[start_pos:start_pos+T]`로 절대 위치 인덱싱. 캐시에는
    `n_kv_heads`만 저장(attention 시 repeat_interleave).
- **적용 범위**: GPT-2와 LLaMA 모두.
- **범위 밖 fallback**: `prompt_len + max_tokens >= max_seq_len`이면 기존(비캐시) 루프로 fallback
  (RoPE/wpe 인덱스·캐시 크기 초과 방지).

## Consequences

### 장점

- decode step이 1-token forward로 축소되어 ITL/throughput이 크게 개선됨.
- LLaMA 3.2 1B (MPS, prompt 100t, max_tokens 50) 측정 결과:
  - output tok/s 10.1 → 34.7 (+243.6%), total tok/s 30.0 → 98.5 (+228.3%)
  - latency 5034.7 → 1532.3 ms (-69.6%)
  - ITL avg 100.9 → 29.4 ms (-70.9%), p90 114.8 → 29.5 ms
  - TTFT는 prefill 구조 동일로 유지 (90.8 → 91.4 ms)
  - peak gpu 14465.7 → 6278.7 MB (-56.6%)
- GPT-2 (MPS, prompt 100t) 측정 결과:
  - output tok/s 39.6 → 68.3 (+72.5%), total tok/s 116.5 → 197.6 (+69.6%)
  - latency 1287.6 → 759.0 ms (-41.1%)
  - ITL avg 25.8 → 14.9 ms (-42.2%)
  - peak gpu 4216.5 → 1108.8 MB (-73.7%)
- correctness 유지: GPT-2/LLaMA 모두 greedy golden 5/5 (100%). prefill은 비트 단위 일치,
  decode는 matmul 형태 차이로 인한 부동소수점 미세 차이(~1e-5)만 존재하나 argmax 궤적은 불변.

### 단점

- 캐시 경로는 batch size 1을 가정 (`assert B == 1`). 배치 지원은 추후 과제.
- 캐시는 호출 단위로 새로 할당되어 연속 요청 간 재사용 없음 (서버 배치 처리 미지원).
- decode의 K/V 캐시로 인해 `max_seq_len`(GPT-2 `n_positions`, LLaMA RoPE 최대 길이) 초과
  입력은 fallback 경로 사용.

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| 모델 내부 버퍼로 캐시 소유 | 서버 동시 스트리밍 요청 시 캐시 오염 가능 (concurrency unsafe) |
| config 최대치(131072) 전체 preallocate | fp32 기준 ~8.6GB 메모리 낭비 |
| GPT-2에 캐시 미적용 | 동일한 공용 인터페이스(`new_cache`)로 자동 적용 가능하여 작업량 작음 (초기 ADR-0011에서는 LLaMA만 적용 후 확장) |
