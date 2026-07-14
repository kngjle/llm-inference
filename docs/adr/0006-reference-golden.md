# ADR-0006: Reference-Based Golden for Correctness Evaluation

**Status:** Accepted

## Context

기존 correctness 평가(ADR-0004)는 golden을 우리 엔진 자체 출력으로 생성했습니다.
`--update-golden` 플래그로 golden을 갱신하면 엔진의 현재 출력이 그대로 golden이 되므로,
코드를 변경해도 같은 출력이면 항상 100% match rate가 나오는 자기 참조(self-referential) 문제가 있었습니다.

즉, "코드 변경 전후 출력이 같은가"만 검증할 뿐,
**"우리 구현이 원본 모델과 같은 출력을 내는가"**는 검증하지 못했습니다.

## Decision

### Golden의 Source of Truth 변경

Golden을 HuggingFace `transformers`로 생성한 참조 출력으로 변경합니다.

### 동작 흐름

```
eval_correctness("gpt2")
  ─> golden/gpt2.json 존재?
      ├─ YES → 우리 엔진 생성 → golden(HF transformers 출력)과 비교 → match rate
      └─ NO  → 1) HF transformers 로 참조 모델 로드
               2) 참조 모델로 생성 → golden 저장
               3) 우리 엔진 생성 → golden(참조 출력)과 비교 → match rate
```

- 첫 실행 시 golden이 없으면 자동으로 참조 모델(HF transformers)로 생성한 후 비교
- `--update-golden` 플래그로 참조 모델 기준 golden 강제 재생성 가능
- golden 파일에 `reference_model: "transformers"` 필드 추가로 출처 명시

### 참조 생성 조건

- 동일 조건: `do_sample=False` (greedy), `max_new_tokens=50`
- 동일 프롬프트: `eval/correctness.py`의 `PROMPTS` 사용
- 의존성: golden 생성 시에만 `transformers` 필요

## Consequences

### 장점

- correctness가 **"원본 transformers와 같은가"**를 검증하는 의미 있는 테스트가 됨
- golden이 없어도 첫 실행 시 자동 생성 → 별도 `--update-golden` 실행 불필요
- git으로 golden을 관리하므로 commit 간 회귀 추적 가능 (유지)

### 단점

- golden 생성 시 `transformers` 패키지 의존성 필요 (dev dependency)
- 참조 모델 로드로 첫 실행 시간 및 메모리 사용량 증가
- `transformers` 버전이 바뀌면 golden 재생성 필요 가능성

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| HF transformers와 dynamic 비교 (eval 시 매번 로드) | eval 속도 2배, transformers 의존성이 항상 필요, 버전 변경 시 불안정 |
| lm-evaluation-harness 등 외부 benchmark | 모델 품질 평가 도구로, 엔진 구현 정확성 검증에 부적합 |
| 우리 엔진 출력을 golden으로 유지 (기존 방식) | 자기 참조 문제 해결 불가 |
