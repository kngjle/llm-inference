# ADR-0008: Evaluation Baseline Comparison

**Status:** Accepted

## Context

추론 엔진을 개선한 후 개선 효과를 정량적으로 비교할 방법이 필요했습니다.
기존 `eval/run.py`는 평가 결과를 JSON으로 stdout에 출력만 하고 저장/비교 기능이 없어서,
개선 전후 수치를 수동으로 기록하고 비교해야 했습니다.

## Decision

### 결과 저장: `--save` 플래그

`eval/run.py`에 `--save` 플래그를 추가합니다.

```bash
# 첫 평가 (baseline 저장)
uv run python -m eval.run --model gpt2 --save

# 개선 후 비교 (저장 없음)
uv run python -m eval.run --model gpt2
```

- `--save`를 주면 `eval/results/{model}.json`에 결과 저장 후 종료 (비교 없음)
- `--save` 없으면 이전 저장 결과와 자동 비교 (diff 출력), 저장 안 함
- 첫 실행은 반드시 `--save` 필요 (비교할 이전 결과가 없으므로)

### 저장 위치 및 git 관리

- 결과 파일: `eval/results/{model}.json` (단일 파일, 덮어쓰기)
- `eval/results/`는 `.gitignore`에 등록하여 git에서 추적하지 않음
- 이유: 평가 결과는 하드웨어, OS 부하 등 환경에 의존적이어서 git에 포함 시 다른 환경에서 의미 없는 diff 발생

### Diff 출력

비교 가능한 이전 결과가 있을 때 자동으로 diff를 출력합니다:

```
═══ Diff vs previous (gpt2) ═══════════════════════════════════
  correctness  match_rate  100% → 100%  (+0% pp)
  performance  out tok/s    17.1 → 20.0    (+2.9   +17.0%)
               total tok/s  50.3 → 58.9    (+8.6   +17.1%)
               latency      2547.3 → ... ms (...)
               TTFT         54.6 → 47.0 ms (-7.6 ms -13.9%)
               ITL avg      59.8 → 51.0 ms (-8.8 ms -14.7%)
               ITL p90      69.0 → 55.8 ms (-13.2 ms -19.1%)
               ITL p99      78.3 → 59.6 ms (-18.7 ms -23.9%)
  efficiency   peak mem     3145.0 → 3026.9 MB (-118.1 MB -3.8%)
```

각 메트릭은 절대 변화량과 백분율 변화를 함께 표시합니다.

### JSON 출력 제거

기존 stdout의 JSON 출력은 제거했습니다.
`--save`로 파일에 저장되는 JSON이 유일한 JSON 출력이며,
콘솔에서는 사람이 읽기 쉬운 포맷만 출력합니다.

## Consequences

### 장점
- `--save` 한 번으로 baseline 등록, 이후 실행마다 자동 비교
- 변화량과 %를 함께 보여줘서 개선 효과를 직관적으로 파악 가능
- git 미추적 → 환경 의존적 결과가 리포지토리를 오염시키지 않음
- JSON 출력 제거로 콘솔 가독성 향상

### 단점
- 환경이 달라지면 baseline이 무의미해짐 (같은 환경에서만 비교 유효)
- 타임스탬프 히스토리가 없어 이전 기준으로 롤백 비교 불가
- 분산 정보(표준편차 등)가 없어 변화가 노이즈인지 실제 개선인지 판단 어려움

## Alternatives

| 대안 | 기각 이유 |
|------|----------|
| git에 결과 포함 | 환경 의존성으로 다른 환경에서 노이즈 발생 |
| 타임스탬프 히스토리 유지 | 단순성 저하, 현재 필요성 없음 |
| 자동 저장 (무조건 덮어쓰기) | 의도치 않은 baseline 손실 위험 |
| 분산 정보 포함 | 측정 복잡도 증가 대비 현재 필요성 낮음 (추후 개선 가능) |
